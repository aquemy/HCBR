// hcbr_bench: times each stage of the library, on a dataset or on generated cases.
//
//   hcbr_bench --cases adult_casebase.txt --labels adult_outcomes.txt
//   hcbr_bench --generate table --rows 1000000 --columns 14 --values 50
//   hcbr_bench --generate chain --rows 100000,200000,400000 --columns 20
//
// Every stage runs `--repeat` times; the best and the median time are reported, with the best
// time divided by the number of features in the cases, which is the size every stage is linear
// in. Build with the `release` preset: a debug build measures the checks, not the algorithms.

#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/detail/random.hpp>
#include <hcbr/error.hpp>
#include <hcbr/io.hpp>
#include <hcbr/model.hpp>
#include <hcbr/model_io.hpp>
#include <hcbr/parallel.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include <CLI/CLI.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <format>
#include <iostream>
#include <ratio>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using hcbr::CaseSet;
using hcbr::Csr;
using hcbr::FeatureId;
using hcbr::Label;
using hcbr::Model;

struct Options {
    std::string cases;
    std::string labels;
    std::string generate;
    std::vector<std::size_t> rows{100'000};
    std::size_t columns = 14;
    std::size_t values = 50;
    std::size_t repeat = 7;
    std::size_t epochs = 1;
    std::vector<std::size_t> threads{1, 0};
    std::uint64_t seed = 0;
    bool json = false;
};

struct Stage {
    std::string name;
    double best_ms = 0.0;
    double median_ms = 0.0;
};

/// What the stages are run on, and what they are linear in.
struct Subject {
    std::string name;
    CaseSet cases;
    std::string cases_text; ///< empty for generated cases
    std::string labels_text;
};

/// Keeps a result alive so that the work that produced it is not optimised away. Printed at the
/// end, which also makes two runs comparable: same input, same number.
std::uint64_t& checksum() {
    static std::uint64_t value = 0;
    return value;
}

template <class Work>
Stage measure(std::string name, std::size_t repeat, const Work& work) {
    std::vector<double> times;
    times.reserve(repeat);
    for (std::size_t i = 0; i < repeat; ++i) {
        const auto start = std::chrono::steady_clock::now();
        checksum() += work();
        const std::chrono::duration<double, std::milli> elapsed =
            std::chrono::steady_clock::now() - start;
        times.push_back(elapsed.count());
    }
    std::ranges::sort(times);
    return {
        .name = std::move(name), .best_ms = times.front(), .median_ms = times[times.size() / 2]};
}

[[noreturn]] void stop(const hcbr::Error& error) {
    std::cerr << "hcbr_bench: " << error.describe() << '\n';
    std::exit(1); // NOLINT(concurrency-mt-unsafe): no other thread is running
}

template <class T>
T value_of(hcbr::Result<T> result) {
    if (!result) {
        stop(result.error());
    }
    return std::move(*result);
}

/// A table of `columns` categorical columns with `values` values each, one feature per (column,
/// value). Values are skewed (the minimum of two draws), as real columns are, and the label
/// depends on the first three columns with noise.
CaseSet table(std::size_t rows, std::size_t columns, std::size_t values, std::uint64_t seed) {
    hcbr::detail::SplitMix64 rng{seed};
    Csr<FeatureId> cases;
    cases.reserve(rows, rows * columns);
    std::vector<Label> labels;
    labels.reserve(rows);
    std::vector<FeatureId> row(columns);
    for (std::size_t i = 0; i < rows; ++i) {
        std::uint64_t signal = 0;
        for (std::size_t j = 0; j < columns; ++j) {
            const std::uint64_t value = std::min(rng.below(values), rng.below(values));
            row[j] = FeatureId{static_cast<std::uint32_t>((j * values) + value)};
            if (j < 3) {
                signal += value;
            }
        }
        cases.push_row(row);
        const std::uint64_t noisy = signal + rng.below((values / 2) + 1);
        labels.push_back(noisy > values ? Label::positive : Label::negative);
    }
    return value_of(CaseSet::from_parts(std::move(cases), std::move(labels)));
}

/// Case `i` is `{i, ..., i + columns - 1}`: every feature ends up alone in its element, the
/// largest partition a set of cases of that size can induce.
CaseSet chain(std::size_t rows, std::size_t columns, std::uint64_t seed) {
    hcbr::detail::SplitMix64 rng{seed};
    Csr<FeatureId> cases;
    cases.reserve(rows, rows * columns);
    std::vector<Label> labels;
    labels.reserve(rows);
    std::vector<FeatureId> row(columns);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
            row[j] = FeatureId{static_cast<std::uint32_t>(i + j)};
        }
        cases.push_row(row);
        labels.push_back(rng.below(2) == 0 ? Label::negative : Label::positive);
    }
    return value_of(CaseSet::from_parts(std::move(cases), std::move(labels)));
}

std::vector<Stage> run(const Subject& subject, const Options& options) {
    const CaseSet& cases = subject.cases;
    const std::size_t repeat = options.repeat;
    std::vector<Stage> stages;

    if (!subject.cases_text.empty()) {
        stages.push_back(measure("parse", repeat, [&] {
            const auto parsed = value_of(hcbr::parse_cases(subject.cases_text));
            const auto labels = value_of(hcbr::parse_labels(subject.labels_text));
            return parsed.nnz() + labels.size();
        }));
    }

    stages.push_back(measure("partition", repeat,
                             [&] { return value_of(hcbr::Partition::build(cases)).size(); }));
    const hcbr::Partition partition = value_of(hcbr::Partition::build(cases));

    const hcbr::PerClass intrinsic = hcbr::normalized(
        hcbr::intrinsic_strength(partition, cases.labels(), hcbr::SupportPolicy::all_cases));

    hcbr::FitOptions fit_options;
    fit_options.training.epochs = options.epochs;
    fit_options.seed = options.seed;
    stages.push_back(measure(std::format("training, {} epoch(s)", options.epochs), repeat, [&] {
        hcbr::PerClass mu = intrinsic;
        const auto mistakes =
            hcbr::train(partition, cases.labels(), mu, fit_options.training, fit_options.seed);
        return mistakes.empty() ? std::size_t{0} : mistakes.back();
    }));

    for (const std::size_t requested : options.threads) {
        const std::size_t threads = hcbr::thread_count(requested);
        stages.push_back(measure(std::format("strengths, {} thread(s)", threads), repeat, [&] {
            const hcbr::PerClass mu = hcbr::normalized(hcbr::intrinsic_strength(
                partition, cases.labels(), hcbr::SupportPolicy::all_cases, threads));
            return mu[0].size();
        }));
    }
    for (const std::size_t requested : options.threads) {
        const std::size_t threads = hcbr::thread_count(requested);
        stages.push_back(measure(std::format("fit in all, {} thread(s)", threads), repeat, [&] {
            return value_of(Model::fit(cases, fit_options, threads)).partition().size();
        }));
    }
    const Model model = value_of(Model::fit(cases, fit_options));

    const hcbr::DecisionRule rule;
    for (const std::size_t requested : options.threads) {
        const std::size_t threads = hcbr::thread_count(requested);
        stages.push_back(measure(std::format("predict, {} thread(s)", threads), repeat, [&] {
            const auto predictions = model.predict_batch(cases.cases(), rule, threads);
            std::size_t positive = 0;
            for (const hcbr::Prediction& prediction : predictions) {
                positive += hcbr::index(prediction.label);
            }
            return positive;
        }));
    }

    const std::size_t explained = std::min<std::size_t>(cases.size(), 1000);
    stages.push_back(measure(std::format("explain, {} cases", explained), repeat, [&] {
        hcbr::Projector projector;
        std::size_t parts = 0;
        for (std::size_t i = 0; i < explained; ++i) {
            parts += model.explain(cases.cases().row(i), rule, projector).contributions.size();
        }
        return parts;
    }));
    stages.push_back(measure(std::format("nearest cases, {} cases", explained), repeat, [&] {
        hcbr::Projector projector;
        std::size_t found = 0;
        for (std::size_t i = 0; i < explained; ++i) {
            found += model.nearest_cases(cases.cases().row(i), 5, projector).size();
        }
        return found;
    }));

    stages.push_back(
        measure("model to bytes", repeat, [&] { return hcbr::serialize(model).size(); }));
    const std::vector<std::byte> bytes = hcbr::serialize(model);
    stages.push_back(measure("model from bytes", repeat, [&] {
        return value_of(hcbr::deserialize(bytes, "bench")).partition().size();
    }));
    return stages;
}

void report(const Subject& subject, const std::vector<Stage>& stages, bool json, bool first) {
    const CaseSet& cases = subject.cases;
    const std::size_t elements = value_of(hcbr::Partition::build(cases)).size();
    const auto per_feature = [&](const Stage& stage) {
        return cases.nnz() == 0 ? 0.0 : stage.best_ms * 1e6 / static_cast<double>(cases.nnz());
    };
    if (json) {
        std::cout << (first ? "" : ",\n")
                  << std::format(R"(  {{"subject": "{}", "cases": {}, "features": {}, )"
                                 R"("distinct_features": {}, "elements": {}, "stages": [)",
                                 subject.name, cases.size(), cases.nnz(), cases.feature_bound(),
                                 elements);
        for (std::size_t i = 0; i < stages.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ")
                      << std::format(R"({{"name": "{}", "best_ms": {:.4f}, "median_ms": {:.4f}, )"
                                     R"("ns_per_feature": {:.3f}}})",
                                     stages[i].name, stages[i].best_ms, stages[i].median_ms,
                                     per_feature(stages[i]));
        }
        std::cout << "]}";
        return;
    }
    std::cout << std::format(
                     "{}{}: {} cases, {} features in all, feature ids below {}, {} elements\n",
                     first ? "" : "\n", subject.name, cases.size(), cases.nnz(),
                     cases.feature_bound(), elements)
              << std::format("  {:<28}{:>12}{:>12}{:>16}\n", "stage", "best ms", "median ms",
                             "ns per feature");
    for (const Stage& stage : stages) {
        std::cout << std::format("  {:<28}{:>12.3f}{:>12.3f}{:>16.2f}\n", stage.name, stage.best_ms,
                                 stage.median_ms, per_feature(stage));
    }
}

int bench(const Options& options) {
    std::vector<Subject> subjects;
    if (!options.cases.empty()) {
        Subject subject;
        subject.name = options.cases;
        subject.cases_text = value_of(hcbr::read_file(options.cases));
        subject.labels_text = value_of(hcbr::read_file(options.labels));
        subject.cases = value_of(hcbr::load_case_set(options.cases, options.labels));
        subjects.push_back(std::move(subject));
    } else {
        for (const std::size_t rows : options.rows) {
            Subject subject;
            if (options.generate == "chain") {
                subject.name = std::format("chain, {} rows of {}", rows, options.columns);
                subject.cases = chain(rows, options.columns, options.seed);
            } else {
                subject.name = std::format("table, {} rows, {} columns of {} values", rows,
                                           options.columns, options.values);
                subject.cases = table(rows, options.columns, options.values, options.seed);
            }
            subjects.push_back(std::move(subject));
        }
    }

    if (options.json) {
        std::cout << "[\n";
    }
    for (std::size_t i = 0; i < subjects.size(); ++i) {
        report(subjects[i], run(subjects[i], options), options.json, i == 0);
    }
    if (options.json) {
        std::cout << "\n]\n";
    } else {
        std::cout << std::format("\nchecksum {}\n", checksum());
    }
    return 0;
}

int hcbr_bench(int argc, const char* const* argv) {
    Options options;
    CLI::App app{"Times each stage of the hcbr library, on a dataset or on generated cases"};
    auto* cases = app.add_option("-c,--cases", options.cases,
                                 "Cases, one per line: feature ids separated by blanks")
                      ->check(CLI::ExistingFile);
    app.add_option("-l,--labels", options.labels, "Labels, one per line: 0 or 1")
        ->check(CLI::ExistingFile)
        ->needs(cases);
    cases->needs("--labels");
    app.add_option("-g,--generate", options.generate,
                   "Generated cases: 'table' (categorical columns) or 'chain' (case i holds "
                   "features i to i + columns - 1, the largest partition there is)")
        ->check(CLI::IsMember({"table", "chain"}))
        ->excludes(cases);
    app.add_option("--rows", options.rows, "Generated cases; several values time several sizes")
        ->delimiter(',')
        ->capture_default_str();
    app.add_option("--columns", options.columns, "Features per generated case")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--values", options.values, "Values per column of a generated table")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("-r,--repeat", options.repeat, "Runs of each stage")
        ->check(CLI::PositiveNumber)
        ->capture_default_str();
    app.add_option("--epochs", options.epochs, "Training epochs")->capture_default_str();
    app.add_option("-j,--threads", options.threads,
                   "Thread counts to time with; 0 is one per hardware thread")
        ->delimiter(',')
        ->capture_default_str();
    app.add_option("--seed", options.seed, "Seed of the generated cases and of training")
        ->capture_default_str();
    app.add_flag("--json", options.json, "Write the timings as JSON");
    CLI11_PARSE(app, argc, argv);

    if (options.cases.empty() && options.generate.empty()) {
        std::cerr << "hcbr_bench: give --cases and --labels, or --generate\n";
        return 2;
    }
    return bench(options);
}

} // namespace

// NOLINTNEXTLINE(misc-const-correctness): the signature of main is not ours to choose
int main(int argc, char** argv) {
    try {
        return hcbr_bench(argc, argv);
    } catch (const std::exception& error) {
        // Reached only when memory runs out or a stream throws.
        std::cerr << "hcbr_bench: " << error.what() << '\n';
        return 1;
    }
}
