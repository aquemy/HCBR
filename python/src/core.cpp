// The `hcbr._core` extension module: a thin layer over the C++ library.
//
// It converts NumPy arrays to and from the library's types and maps the library's errors to
// Python exceptions. Everything that needs judgement (validating user input, encoding features,
// the scikit-learn interface) lives in the Python package on top of it.

#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/model.hpp>
#include <hcbr/model_io.hpp>
#include <hcbr/parallel.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>
#include <hcbr/version.hpp>

#include <Python.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using hcbr::Basis;
using hcbr::DecisionRule;
using hcbr::ElementId;
using hcbr::Errc;
using hcbr::Error;
using hcbr::Explanation;
using hcbr::FeatureId;
using hcbr::FitOptions;
using hcbr::Label;
using hcbr::Model;
using hcbr::Partition;
using hcbr::Projector;
using hcbr::SupportPolicy;
using hcbr::VisitOrder;

// The views below hand NumPy the memory of the model's own arrays. That is only sound if an id
// is exactly its 32-bit value and a label exactly its byte.
static_assert(sizeof(FeatureId) == sizeof(std::uint32_t) && std::is_standard_layout_v<FeatureId>);
static_assert(sizeof(ElementId) == sizeof(std::uint32_t) && std::is_standard_layout_v<ElementId>);
static_assert(sizeof(hcbr::CaseId) == sizeof(std::uint32_t));
static_assert(sizeof(Label) == sizeof(std::uint8_t));

/// A one-dimensional array received from Python.
template <class T>
using In = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

/// A read-only view of memory the model owns.
template <class T>
using View = nb::ndarray<nb::numpy, const T, nb::ndim<1>>;

/// An array handed over to Python.
template <class T>
using Owned = nb::ndarray<nb::numpy, T, nb::ndim<1>>;
using OwnedPairs = nb::ndarray<nb::numpy, double, nb::shape<-1, 2>>;

/// Input that the library refuses is a `ValueError`; a file that cannot be read or written is an
/// `OSError`.
[[noreturn]] void raise(const Error& error) {
    const std::string message = error.describe();
    if (error.code == Errc::io) {
        PyErr_SetString(PyExc_OSError, message.c_str());
        throw nb::python_error();
    }
    throw nb::value_error(message.c_str());
}

/// A message about the decision rule, with each field under the name of the keyword argument that
/// sets it in Python.
std::string with_python_names(std::string message) {
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 5> names{{
        {"eta_bar[0]", "eta_bar_0"},
        {"eta_bar[1]", "eta_bar_1"},
        {"eta[0]", "eta_0"},
        {"eta[1]", "eta_1"},
        {"max_discretionary_share", "max_unknown_share"},
    }};
    for (const auto& [library, python] : names) {
        if (const auto at = message.find(library); at != std::string::npos) {
            message.replace(at, library.size(), python);
        }
    }
    return message;
}

template <class T>
std::span<const T> span_of(const In<T>& array) {
    return {array.data(), array.size()};
}

/// Values moved to the heap, with the capsule that frees them when Python drops the last array
/// that looks at them.
template <class T>
struct Kept {
    std::vector<T>* values;
    nb::capsule owner;
};

template <class T>
Kept<T> keep(std::vector<T> values) {
    auto storage = std::make_unique<std::vector<T>>(std::move(values));
    std::vector<T>* const raw = storage.get();
    nb::capsule owner(raw, [](void* p) noexcept {
        std::default_delete<std::vector<T>>{}(static_cast<std::vector<T>*>(p));
    });
    // The capsule owns the values from here on.
    static_cast<void>(storage.release());
    return {raw, std::move(owner)};
}

template <class T>
Owned<T> owned(std::vector<T> values) {
    const Kept<T> kept = keep(std::move(values));
    return Owned<T>(kept.values->data(), {kept.values->size()}, kept.owner);
}

/// A view of `count` values of type `T` laid out exactly like the `count` objects at `first`.
template <class T, class Stored>
View<T> view(const Stored* first, std::size_t count) {
    static_assert(sizeof(T) == sizeof(Stored));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): see the static_asserts above
    return View<T>(reinterpret_cast<const T*>(first), {count});
}

/// Cases given as the two arrays of a CSR matrix.
struct Rows {
    std::span<const std::int64_t> indptr;
    std::span<const std::uint32_t> indices;

    [[nodiscard]] std::size_t count() const noexcept {
        return indptr.size() - 1;
    }

    /// Fails unless `indptr` starts at 0, never decreases and ends at the number of indices.
    [[nodiscard]] hcbr::Result<void> check() const {
        if (indptr.empty() || indptr.front() != 0) {
            return hcbr::fail(Errc::invalid_csr, "indptr must start with 0");
        }
        for (std::size_t i = 1; i < indptr.size(); ++i) {
            if (indptr[i] < indptr[i - 1]) {
                return hcbr::fail(Errc::invalid_csr, "indptr must not decrease");
            }
        }
        if (std::cmp_not_equal(indptr.back(), indices.size())) {
            return hcbr::fail(Errc::invalid_csr, "indptr must end at the number of indices");
        }
        return {};
    }

    /// Copies row `i` into `out` and checks that its ids are strictly increasing.
    [[nodiscard]] hcbr::Result<void> row(std::size_t i, std::vector<FeatureId>& out) const {
        const auto first = static_cast<std::size_t>(indptr[i]);
        const auto last = static_cast<std::size_t>(indptr[i + 1]);
        out.clear();
        out.reserve(last - first);
        for (std::size_t k = first; k < last; ++k) {
            out.emplace_back(indices[k]);
        }
        if (!hcbr::is_canonical(out)) {
            return hcbr::fail(Errc::invalid_case, "the feature ids of row " + std::to_string(i) +
                                                      " are not strictly increasing");
        }
        return {};
    }
};

Rows rows_of(const In<std::int64_t>& indptr, const In<std::uint32_t>& indices) {
    const Rows rows{.indptr = span_of(indptr), .indices = span_of(indices)};
    if (const auto valid = rows.check(); !valid) {
        raise(valid.error());
    }
    return rows;
}

Model fit(const In<std::int64_t>& indptr, const In<std::uint32_t>& indices,
          const In<std::uint8_t>& labels, SupportPolicy support, std::size_t epochs,
          VisitOrder order, std::uint64_t seed, std::size_t threads) {
    const Rows rows = rows_of(indptr, indices);
    const auto given = span_of(labels);

    hcbr::Result<Model> model = hcbr::fail(Errc::invalid_argument, "not fitted");
    {
        const nb::gil_scoped_release release;
        model = [&] -> hcbr::Result<Model> {
            std::vector<Label> converted;
            converted.reserve(given.size());
            for (std::size_t i = 0; i < given.size(); ++i) {
                if (given[i] > 1) {
                    return hcbr::fail(Errc::invalid_label, "label " + std::to_string(given[i]) +
                                                               " of row " + std::to_string(i) +
                                                               " is not 0 or 1");
                }
                converted.push_back(given[i] == 1 ? Label::positive : Label::negative);
            }
            std::vector<std::size_t> offsets;
            offsets.reserve(rows.indptr.size());
            for (const std::int64_t offset : rows.indptr) {
                offsets.push_back(static_cast<std::size_t>(offset));
            }
            std::vector<FeatureId> features;
            features.reserve(rows.indices.size());
            for (const std::uint32_t feature : rows.indices) {
                features.emplace_back(feature);
            }
            auto csr = hcbr::Csr<FeatureId>::from_parts(std::move(offsets), std::move(features));
            if (!csr) {
                return std::unexpected<Error>{std::move(csr).error()};
            }
            auto cases = hcbr::CaseSet::from_parts(std::move(*csr), std::move(converted));
            if (!cases) {
                return std::unexpected<Error>{std::move(cases).error()};
            }
            return Model::fit(*cases,
                              FitOptions{.support = support,
                                         .training = {.epochs = epochs, .order = order},
                                         .seed = seed},
                              threads);
        }();
    }
    if (!model) {
        raise(model.error());
    }
    return std::move(*model);
}

using Predictions = std::tuple<Owned<std::uint8_t>, Owned<double>, OwnedPairs, Owned<std::uint64_t>,
                               Owned<std::uint8_t>>;

Predictions predict(const Model& model, const In<std::int64_t>& indptr,
                    const In<std::uint32_t>& indices, const DecisionRule& rule,
                    std::size_t threads) {
    const Rows rows = rows_of(indptr, indices);
    const std::size_t count = rows.count();
    std::vector<std::uint8_t> labels(count);
    std::vector<double> net(count);
    std::vector<double> toward(2 * count);
    std::vector<std::uint64_t> unknown(count);
    std::vector<std::uint8_t> basis(count);

    // The refused row with the smallest number, so that the error does not depend on the threads.
    std::optional<std::pair<std::size_t, Error>> failure;
    std::mutex failure_mutex;
    {
        const nb::gil_scoped_release release;

        // Scratch memory of one thread: a projector and the row being classified.
        struct Scratch {
            Projector projector;
            std::vector<FeatureId> x;
        };

        std::vector<Scratch> scratch(std::min(hcbr::thread_count(threads), count));
        hcbr::parallel_for(count, scratch.size(), Model::batch_block,
                           [&](std::size_t first, std::size_t last, std::size_t worker) {
                               auto& [projector, x] = scratch[worker];
                               for (std::size_t i = first; i < last; ++i) {
                                   if (auto valid = rows.row(i, x); !valid) {
                                       const std::scoped_lock lock{failure_mutex};
                                       if (!failure || i < failure->first) {
                                           failure.emplace(i, std::move(valid).error());
                                       }
                                       return;
                                   }
                                   const hcbr::Prediction prediction =
                                       model.predict(x, rule, projector);
                                   labels[i] = std::to_underlying(prediction.label);
                                   net[i] = prediction.support.net;
                                   toward[2 * i] = prediction.support.toward[0];
                                   toward[(2 * i) + 1] = prediction.support.toward[1];
                                   unknown[i] = prediction.support.discretionary;
                                   basis[i] = static_cast<std::uint8_t>(prediction.basis);
                               }
                           });
    }
    if (failure) {
        raise(failure->second);
    }
    const Kept<double> pairs = keep(std::move(toward));
    return {owned(std::move(labels)), owned(std::move(net)),
            OwnedPairs(pairs.values->data(), {count, 2}, pairs.owner), owned(std::move(unknown)),
            owned(std::move(basis))};
}

/// One case, given as an array of feature ids.
std::vector<FeatureId> case_of(const In<std::uint32_t>& features) {
    std::vector<FeatureId> x;
    x.reserve(features.size());
    for (const std::uint32_t feature : span_of(features)) {
        x.emplace_back(feature);
    }
    if (!hcbr::is_canonical(x)) {
        raise(Error{Errc::invalid_case, "the feature ids are not strictly increasing"});
    }
    return x;
}

template <class T, class Get>
Owned<T> column(const Explanation& explanation, Get get) {
    std::vector<T> values;
    values.reserve(explanation.contributions.size());
    for (const hcbr::Contribution& contribution : explanation.contributions) {
        values.push_back(get(contribution));
    }
    return owned(std::move(values));
}

nb::bytes to_bytes(const Model& model) {
    const std::vector<std::byte> bytes = hcbr::serialize(model);
    return nb::bytes(bytes.data(), bytes.size());
}

Model from_bytes(const nb::bytes& data) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): characters to bytes
    const auto* first = reinterpret_cast<const std::byte*>(data.c_str());
    auto model = hcbr::deserialize({first, data.size()});
    if (!model) {
        raise(model.error());
    }
    return std::move(*model);
}

} // namespace

// One statement per binding; the parameter is declared by nanobind's macro.
// NOLINTNEXTLINE(readability-function-size,performance-unnecessary-value-param)
NB_MODULE(_core, module) {
    module.doc() = "Hypergraph Case-Based Reasoning: the compiled core.";
    module.attr("version") = std::string{hcbr::library_version()};
    module.attr("NO_ELEMENT") = Partition::no_element;

    nb::enum_<SupportPolicy>(module, "SupportPolicy",
                             "The cases an element's intrinsic strength is summed over.")
        .value("all_cases", SupportPolicy::all_cases, "Every case that contains the element.")
        .value("same_class", SupportPolicy::same_class,
               "Only the cases of the class the strength is toward.");

    nb::enum_<VisitOrder>(module, "VisitOrder", "The order in which an epoch visits the cases.")
        .value("as_given", VisitOrder::as_given)
        .value("shuffled", VisitOrder::shuffled);

    nb::enum_<Basis>(module, "Basis", "What a prediction rests on.")
        .value("constraint_met", Basis::constraint_met,
               "The class the support leans to met its constraint.")
        .value("constraint_not_met", Basis::constraint_not_met,
               "It did not; the answer is the rule's fallback.")
        .value("prevalence_draw", Basis::prevalence_draw,
               "The model was not consulted; the answer was drawn with the prevalence.");

    nb::class_<DecisionRule>(module, "DecisionRule", "The hyper-parameters of the decision rule.")
        .def(
            "__init__",
            [](DecisionRule* rule, double eta_0, double eta_1, double eta_bar_0, double eta_bar_1,
               int otherwise_0, int otherwise_1, std::size_t min_known, double max_unknown_share) {
                if ((otherwise_0 != 0 && otherwise_0 != 1) ||
                    (otherwise_1 != 0 && otherwise_1 != 1)) {
                    throw nb::value_error("otherwise_0 and otherwise_1 must be 0 or 1");
                }
                DecisionRule made;
                made.eta = {eta_0, eta_1};
                made.eta_bar = {eta_bar_0, eta_bar_1};
                made.otherwise = {otherwise_0 == 1 ? Label::positive : Label::negative,
                                  otherwise_1 == 1 ? Label::positive : Label::negative};
                made.min_known = min_known;
                made.max_discretionary_share = max_unknown_share;
                if (const auto valid = hcbr::validate(made); !valid) {
                    throw nb::value_error(with_python_names(valid.error().message).c_str());
                }
                new (rule) DecisionRule(made);
            },
            nb::kw_only(), "eta_0"_a = 0.0, "eta_1"_a = 0.0, "eta_bar_0"_a = 0.0,
            "eta_bar_1"_a = 0.0, "otherwise_0"_a = 0, "otherwise_1"_a = 1, "min_known"_a = 1,
            "max_unknown_share"_a = 1.0);

    nb::class_<Explanation>(module, "Explanation",
                            "A prediction and the contribution of every element behind it. "
                            "The arrays have one entry per element, the largest contribution "
                            "first.")
        .def_prop_ro("label",
                     [](const Explanation& e) { return std::to_underlying(e.prediction.label); })
        .def_prop_ro("basis", [](const Explanation& e) { return e.prediction.basis; })
        .def_prop_ro("support", [](const Explanation& e) { return e.prediction.support.net; })
        .def_prop_ro("support_toward",
                     [](const Explanation& e) {
                         return std::tuple{e.prediction.support.toward[0],
                                           e.prediction.support.toward[1]};
                     })
        .def_prop_ro("n_features", [](const Explanation& e) { return e.prediction.support.size; })
        .def_prop_ro("n_unknown",
                     [](const Explanation& e) { return e.prediction.support.discretionary; })
        .def_prop_ro(
            "elements",
            [](const Explanation& e) {
                return column<std::uint32_t>(
                    e, [](const hcbr::Contribution& c) { return c.element.value(); });
            },
            nb::rv_policy::automatic)
        .def_prop_ro(
            "shared",
            [](const Explanation& e) {
                return column<std::uint32_t>(e,
                                             [](const hcbr::Contribution& c) { return c.shared; });
            },
            nb::rv_policy::automatic)
        .def_prop_ro(
            "weights",
            [](const Explanation& e) {
                return column<double>(e, [](const hcbr::Contribution& c) { return c.weight; });
            },
            nb::rv_policy::automatic)
        .def_prop_ro(
            "values",
            [](const Explanation& e) {
                return column<double>(e, [](const hcbr::Contribution& c) { return c.value; });
            },
            nb::rv_policy::automatic)
        .def(
            "mu",
            [](const Explanation& e, std::size_t label) {
                if (label > 1) {
                    throw nb::value_error("label must be 0 or 1");
                }
                return column<double>(e,
                                      [label](const hcbr::Contribution& c) { return c.mu[label]; });
            },
            "label"_a, "The strength of each element toward class `label`.")
        .def(
            "cases",
            [](const Explanation& e, std::size_t label) {
                if (label > 1) {
                    throw nb::value_error("label must be 0 or 1");
                }
                return column<std::uint64_t>(e, [label](const hcbr::Contribution& c) {
                    return std::uint64_t{c.cases[label]};
                });
            },
            "label"_a, "The training cases of class `label` that contain each element.");

    nb::class_<Model>(module, "Model", "A fitted model. Immutable.")
        .def_static("fit", &fit, "indptr"_a, "indices"_a, "labels"_a, nb::kw_only(),
                    "support"_a = SupportPolicy::all_cases, "epochs"_a = 1,
                    "order"_a = VisitOrder::as_given, "seed"_a = 0, "threads"_a = 1,
                    "Fits a model on cases given as the `indptr` and `indices` arrays of a CSR "
                    "matrix (ids strictly increasing in each row) and one 0/1 label per case. "
                    "The strengths are computed on up to `threads` threads (0: one per hardware "
                    "thread); the model does not depend on their number.")
        .def("predict", &predict, "indptr"_a, "indices"_a, "rule"_a, "threads"_a = 1,
             "Classifies each row, on up to `threads` threads (0: one per hardware thread). "
             "Returns `(labels, support, support_toward, n_unknown, basis)`, one entry per row; "
             "`support_toward` has one column per class. The answers do not depend on `threads`.")
        .def(
            "explain",
            [](const Model& model, const In<std::uint32_t>& features, const DecisionRule& rule) {
                const std::vector<FeatureId> x = case_of(features);
                Projector projector;
                return model.explain(x, rule, projector);
            },
            "features"_a, "rule"_a, "Explains the prediction for one case.")
        .def(
            "nearest_cases",
            [](const Model& model, const In<std::uint32_t>& features, std::size_t count) {
                const std::vector<FeatureId> x = case_of(features);
                Projector projector;
                const std::vector<hcbr::Neighbour> found = model.nearest_cases(x, count, projector);
                std::vector<std::uint32_t> ids;
                std::vector<std::uint8_t> labels;
                std::vector<double> shared;
                for (const hcbr::Neighbour& neighbour : found) {
                    ids.push_back(neighbour.id.value());
                    labels.push_back(std::to_underlying(neighbour.label));
                    shared.push_back(neighbour.shared);
                }
                return std::tuple{owned(std::move(ids)), owned(std::move(labels)),
                                  owned(std::move(shared))};
            },
            "features"_a, "count"_a,
            "The training cases that share the most with a case: `(cases, labels, shared)`.")
        .def_prop_ro("n_cases", [](const Model& m) { return m.partition().case_count(); })
        .def_prop_ro("n_elements", [](const Model& m) { return m.partition().size(); })
        .def_prop_ro(
            "n_features", [](const Model& m) { return m.partition().universe(); },
            "Number of distinct features in the training cases.")
        .def_prop_ro("prevalence", &Model::prevalence)
        .def_prop_ro("support_policy", [](const Model& m) { return m.options().support; })
        .def_prop_ro("visit_order", [](const Model& m) { return m.options().training.order; })
        .def_prop_ro("epochs", [](const Model& m) { return m.options().training.epochs; })
        .def_prop_ro("seed", [](const Model& m) { return m.options().seed; })
        // Views of the model's own memory. They keep the model alive and cannot be written to.
        .def_prop_ro(
            "mu_0",
            [](const Model& m) {
                const auto mu = m.mu(Label::negative);
                return View<double>(mu.data(), {mu.size()});
            },
            nb::rv_policy::reference_internal, "Strength of each element toward class 0.")
        .def_prop_ro(
            "mu_1",
            [](const Model& m) {
                const auto mu = m.mu(Label::positive);
                return View<double>(mu.data(), {mu.size()});
            },
            nb::rv_policy::reference_internal, "Strength of each element toward class 1.")
        .def_prop_ro(
            "labels",
            [](const Model& m) { return view<std::uint8_t>(m.labels().data(), m.labels().size()); },
            nb::rv_policy::reference_internal, "Label of each training case.")
        .def_prop_ro(
            "mistakes_per_epoch",
            [](const Model& m) {
                const auto mistakes = m.mistakes_per_epoch();
                return View<std::size_t>(mistakes.data(), {mistakes.size()});
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "feature_map",
            [](const Model& m) {
                const auto map = m.partition().feature_map();
                return View<std::uint32_t>(map.data(), {map.size()});
            },
            nb::rv_policy::reference_internal,
            "Element of each feature id, or NO_ELEMENT for a feature in no training case.")
        .def_prop_ro(
            "case_elements_indptr",
            [](const Model& m) {
                const auto offsets = m.partition().case_elements().offsets();
                return View<std::size_t>(offsets.data(), {offsets.size()});
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "case_elements_indices",
            [](const Model& m) {
                const auto values = m.partition().case_elements().values();
                return view<std::uint32_t>(values.data(), values.size());
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "element_features_indptr",
            [](const Model& m) {
                const auto offsets = m.partition().element_features().offsets();
                return View<std::size_t>(offsets.data(), {offsets.size()});
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "element_features_indices",
            [](const Model& m) {
                const auto values = m.partition().element_features().values();
                return view<std::uint32_t>(values.data(), values.size());
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "element_cases_indptr",
            [](const Model& m) {
                const auto offsets = m.partition().element_cases().offsets();
                return View<std::size_t>(offsets.data(), {offsets.size()});
            },
            nb::rv_policy::reference_internal)
        .def_prop_ro(
            "element_cases_indices",
            [](const Model& m) {
                const auto values = m.partition().element_cases().values();
                return view<std::uint32_t>(values.data(), values.size());
            },
            nb::rv_policy::reference_internal)
        .def("to_bytes", &to_bytes, "The model as the bytes of a model file.")
        .def_static("from_bytes", &from_bytes, "data"_a)
        .def(
            "save",
            [](const Model& model, const std::filesystem::path& path) {
                if (const auto saved = hcbr::save_model(model, path); !saved) {
                    raise(saved.error());
                }
            },
            "path"_a)
        .def_static(
            "load",
            [](const std::filesystem::path& path) {
                auto model = hcbr::load_model(path);
                if (!model) {
                    raise(model.error());
                }
                return std::move(*model);
            },
            "path"_a)
        .def("__getstate__", &to_bytes)
        .def("__setstate__",
             [](Model& model, const nb::bytes& state) { new (&model) Model(from_bytes(state)); });
}
