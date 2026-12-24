#include "cli.hpp"

#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/io.hpp>
#include <hcbr/metrics.hpp>
#include <hcbr/model.hpp>
#include <hcbr/model_io.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>
#include <hcbr/version.hpp>

#include <CLI/CLI.hpp>

#include <algorithm>
#include <cstddef>
#include <expected>
#include <format>
#include <map>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hcbr::cli {

namespace {

// ---- small helpers ---------------------------------------------------------------------------

int report(std::ostream& err, const Error& error) {
    err << "hcbr: " << error.describe() << '\n';
    return exit_failure;
}

constexpr char digit(Label label) noexcept {
    return label == Label::positive ? '1' : '0';
}

constexpr std::string_view name(Basis basis) noexcept {
    switch (basis) {
    case Basis::constraint_met:
        return "constraint_met";
    case Basis::constraint_not_met:
        return "constraint_not_met";
    case Basis::prevalence_draw:
        return "prevalence_draw";
    }
    return "";
}

constexpr std::string_view name(SupportPolicy policy) noexcept {
    return policy == SupportPolicy::all_cases ? "all-cases" : "same-class";
}

constexpr std::string_view name(VisitOrder order) noexcept {
    return order == VisitOrder::as_given ? "given" : "shuffled";
}

/// A number as short as it can be while still reading back as the same double.
std::string exact(double value) {
    return std::format("{}", value);
}

template <class Values, class Format>
std::string joined(const Values& values, std::string_view separator, const Format& format) {
    std::string text;
    for (const auto& value : values) {
        if (!text.empty()) {
            text += separator;
        }
        text += format(value);
    }
    return text;
}

// ---- options shared by several commands ------------------------------------------------------

/// Where the cases to classify come from.
struct Input {
    std::string model;
    std::string cases;
    bool repair = false;
    DecisionRule rule;
    int otherwise_negative = 0;
    int otherwise_positive = 1;
    std::size_t threads = 1;

    /// For the commands that classify many cases.
    void add_threads_to(CLI::App& command) {
        command
            .add_option("-j,--threads", threads,
                        "Threads to classify with; 0 uses every hardware thread. The answers do "
                        "not depend on it")
            ->capture_default_str();
    }

    void add_to(CLI::App& command) {
        command.add_option("-m,--model", model, "Model file written by 'hcbr fit'")
            ->required()
            ->check(CLI::ExistingFile);
        command
            .add_option("-c,--cases", cases, "Cases, one per line: feature ids separated by blanks")
            ->required()
            ->check(CLI::ExistingFile);
        command.add_flag(
            "--repair", repair,
            "Sort the feature ids of a case and drop repeats instead of refusing them");

        const std::string group = "Decision rule";
        command
            .add_option("--eta-negative", rule.eta[0],
                        "Least support toward the negative class for its constraint to hold")
            ->group(group)
            ->capture_default_str();
        command
            .add_option("--eta-positive", rule.eta[1],
                        "Least support toward the positive class for its constraint to hold")
            ->group(group)
            ->capture_default_str();
        command
            .add_option("--eta-bar-negative", rule.eta_bar[0],
                        "Share of the total support the negative class needs, in [0, 1]")
            ->group(group)
            ->capture_default_str();
        command
            .add_option("--eta-bar-positive", rule.eta_bar[1],
                        "Share of the total support the positive class needs, in [0, 1]")
            ->group(group)
            ->capture_default_str();
        command
            .add_option("--otherwise-negative", otherwise_negative,
                        "Answer (0 or 1) when the support leans negative but the constraint fails")
            ->group(group)
            ->check(CLI::IsMember({0, 1}))
            ->capture_default_str();
        command
            .add_option("--otherwise-positive", otherwise_positive,
                        "Answer (0 or 1) when the support leans positive but the constraint fails")
            ->group(group)
            ->check(CLI::IsMember({0, 1}))
            ->capture_default_str();
        command
            .add_option("--min-known", rule.min_known,
                        "Known features a case needs for the model to be consulted")
            ->group(group)
            ->capture_default_str();
        command
            .add_option(
                "--max-discretionary-share", rule.max_discretionary_share,
                "Largest share of unknown features for the model to be consulted, in [0, 1]")
            ->group(group)
            ->capture_default_str();
    }

    /// The rule as given on the command line, once the two answers are turned into labels.
    [[nodiscard]] Result<DecisionRule> decision_rule() const {
        DecisionRule result = rule;
        result.otherwise[0] = otherwise_negative == 1 ? Label::positive : Label::negative;
        result.otherwise[1] = otherwise_positive == 1 ? Label::positive : Label::negative;
        if (auto valid = validate(result); !valid) {
            return std::unexpected<Error>{std::move(valid).error()};
        }
        return result;
    }
};

/// A model, the cases to run it on and the rule to apply: what three commands start from.
struct Loaded {
    Model model;
    Csr<FeatureId> cases;
    DecisionRule rule;
};

Result<Loaded> load(const Input& input) {
    auto rule = input.decision_rule();
    if (!rule) {
        return std::unexpected<Error>{std::move(rule).error()};
    }
    auto model = load_model(input.model);
    if (!model) {
        return std::unexpected<Error>{std::move(model).error()};
    }
    auto text = read_file(input.cases);
    if (!text) {
        return std::unexpected<Error>{std::move(text).error()};
    }
    auto cases =
        parse_cases(*text, input.repair ? CasePolicy::repair : CasePolicy::strict, input.cases);
    if (!cases) {
        return std::unexpected<Error>{std::move(cases).error()};
    }
    return Loaded{.model = std::move(*model), .cases = std::move(*cases), .rule = *rule};
}

// ---- fit ---------------------------------------------------------------------------------------

struct FitArguments {
    std::string cases;
    std::string labels;
    std::string model;
    bool repair = false;
    FitOptions options;
    std::size_t threads = 1;
};

int fit(const FitArguments& arguments, std::ostream& out, std::ostream& err) {
    const auto cases = load_case_set(arguments.cases, arguments.labels,
                                     arguments.repair ? CasePolicy::repair : CasePolicy::strict);
    if (!cases) {
        return report(err, cases.error());
    }
    const auto model = Model::fit(*cases, arguments.options, arguments.threads);
    if (!model) {
        return report(err, model.error());
    }
    if (const auto saved = save_model(*model, arguments.model); !saved) {
        return report(err, saved.error());
    }
    const auto mistakes = model->mistakes_per_epoch();
    out << std::format("cases      {} ({} positive, {} negative)\n", cases->size(),
                       cases->count(Label::positive), cases->count(Label::negative));
    out << std::format("features   {}\n", model->partition().universe());
    out << std::format("elements   {}\n", model->partition().size());
    out << std::format("epochs     {} run of {} requested\n", mistakes.size(),
                       arguments.options.training.epochs);
    out << std::format("mistakes   {}\n", joined(mistakes, " ", [](std::size_t count) {
                           return std::to_string(count);
                       }));
    out << std::format("model      {}\n", arguments.model);
    return exit_ok;
}

// ---- predict -----------------------------------------------------------------------------------

int predict(const Input& input, bool scores, std::ostream& out, std::ostream& err) {
    const auto loaded = load(input);
    if (!loaded) {
        return report(err, loaded.error());
    }
    const std::vector<Prediction> predictions =
        loaded->model.predict_batch(loaded->cases, loaded->rule, input.threads);
    for (const Prediction& prediction : predictions) {
        out << digit(prediction.label);
        if (scores) {
            out << '\t' << exact(prediction.support.net) << '\t'
                << exact(prediction.support.toward[index(Label::negative)]) << '\t'
                << exact(prediction.support.toward[index(Label::positive)]) << '\t'
                << prediction.support.discretionary << '\t' << name(prediction.basis);
        }
        out << '\n';
    }
    return exit_ok;
}

// ---- evaluate ----------------------------------------------------------------------------------

int evaluate(const Input& input, const std::string& labels_path, bool json, std::ostream& out,
             std::ostream& err) {
    const auto loaded = load(input);
    if (!loaded) {
        return report(err, loaded.error());
    }
    const auto labels_text = read_file(labels_path);
    if (!labels_text) {
        return report(err, labels_text.error());
    }
    const auto labels = parse_labels(*labels_text, labels_path);
    if (!labels) {
        return report(err, labels.error());
    }
    if (labels->size() != loaded->cases.rows()) {
        return report(
            err, Error{Errc::size_mismatch, std::format("{} cases but {} labels",
                                                        loaded->cases.rows(), labels->size())});
    }

    ConfusionMatrix matrix;
    std::size_t drawn = 0;
    const std::vector<Prediction> predictions =
        loaded->model.predict_batch(loaded->cases, loaded->rule, input.threads);
    for (std::size_t c = 0; c < predictions.size(); ++c) {
        const Prediction& prediction = predictions[c];
        matrix.add((*labels)[c], prediction.label);
        if (prediction.basis == Basis::prevalence_draw) {
            ++drawn;
        }
    }

    const std::vector<std::pair<std::string_view, double>> metrics{
        {"accuracy", accuracy(matrix)},
        {"precision", precision(matrix)},
        {"recall", recall(matrix)},
        {"specificity", specificity(matrix)},
        {"f1", f1(matrix)},
        {"matthews", matthews(matrix)},
    };
    if (json) {
        out << std::format(R"({{"cases": {}, "true_positive": {}, "false_positive": {}, )"
                           R"("true_negative": {}, "false_negative": {}, "decided_by_draw": {})",
                           matrix.total(), matrix.true_positive, matrix.false_positive,
                           matrix.true_negative, matrix.false_negative, drawn);
        for (const auto& [key, value] : metrics) {
            out << std::format(R"(, "{}": {})", key, exact(value));
        }
        out << "}\n";
        return exit_ok;
    }
    out << std::format("cases            {}\n", matrix.total());
    out << std::format("true positive    {}\n", matrix.true_positive);
    out << std::format("false positive   {}\n", matrix.false_positive);
    out << std::format("true negative    {}\n", matrix.true_negative);
    out << std::format("false negative   {}\n", matrix.false_negative);
    out << std::format("decided by draw  {}\n", drawn);
    for (const auto& [key, value] : metrics) {
        out << std::format("{:<16} {:.6f}\n", key, value);
    }
    return exit_ok;
}

// ---- explain -----------------------------------------------------------------------------------

struct ExplainArguments {
    std::size_t index = 0;
    std::size_t top = 10;
    std::size_t neighbours = 5;
    bool json = false;
};

int explain(const Input& input, const ExplainArguments& arguments, std::ostream& out,
            std::ostream& err) {
    const auto loaded = load(input);
    if (!loaded) {
        return report(err, loaded.error());
    }
    if (arguments.index >= loaded->cases.rows()) {
        return report(err, Error{Errc::invalid_argument,
                                 std::format("--case {} but the file has {} case(s), numbered "
                                             "from 0",
                                             arguments.index, loaded->cases.rows())});
    }
    const Model& model = loaded->model;
    const auto x = loaded->cases.row(arguments.index);
    Projector projector;
    const Explanation explanation = model.explain(x, loaded->rule, projector);
    const auto nearest = model.nearest_cases(x, arguments.neighbours, projector);
    const Prediction& prediction = explanation.prediction;
    const std::size_t shown = std::min(arguments.top, explanation.contributions.size());
    const std::span<const Contribution> top{explanation.contributions.data(), shown};
    const auto features_of = [&model](ElementId e) {
        return joined(model.partition().features(e), " ",
                      [](FeatureId f) { return std::to_string(f.value()); });
    };

    if (arguments.json) {
        out << std::format(R"({{"case": {}, "label": {}, "basis": "{}", "support": {}, )"
                           R"("support_negative": {}, "support_positive": {}, "features": {}, )"
                           R"("unknown_features": {}, "elements": {}, "contributions": [)",
                           arguments.index, digit(prediction.label), name(prediction.basis),
                           exact(prediction.support.net), exact(prediction.support.toward[0]),
                           exact(prediction.support.toward[1]), prediction.support.size,
                           prediction.support.discretionary, explanation.contributions.size());
        out << joined(top, ", ", [&](const Contribution& c) {
            return std::format(R"({{"element": {}, "features": [{}], "shared": {}, )"
                               R"("weight": {}, "mu_negative": {}, "mu_positive": {}, )"
                               R"("value": {}, "cases_negative": {}, "cases_positive": {}}})",
                               c.element.value(),
                               joined(model.partition().features(c.element), ", ",
                                      [](FeatureId f) { return std::to_string(f.value()); }),
                               c.shared, exact(c.weight), exact(c.mu[0]), exact(c.mu[1]),
                               exact(c.value), c.cases[0], c.cases[1]);
        });
        out << R"(], "nearest_cases": [)";
        out << joined(nearest, ", ", [](const Neighbour& n) {
            return std::format(R"({{"case": {}, "label": {}, "shared": {}}})", n.id.value(),
                               digit(n.label), exact(n.shared));
        });
        out << "]}\n";
        return exit_ok;
    }

    out << std::format("case {}: predicted {} ({})\n", arguments.index, digit(prediction.label),
                       name(prediction.basis));
    out << std::format("support {:+.6g}  (toward 1: {:.6g}, toward 0: {:.6g})\n",
                       prediction.support.net, prediction.support.toward[1],
                       prediction.support.toward[0]);
    out << std::format("{} features, {} unknown to the model, {} elements met\n",
                       prediction.support.size, prediction.support.discretionary,
                       explanation.contributions.size());
    if (!top.empty()) {
        out << std::format("\n{:>12}  {:>7}  {:>9}  {:>9}  features\n", "contribution", "weight",
                           "cases 1", "cases 0");
        for (const Contribution& c : top) {
            out << std::format("{:>+12.6g}  {:>7.4f}  {:>9}  {:>9}  {}\n", c.value, c.weight,
                               c.cases[1], c.cases[0], features_of(c.element));
        }
        if (shown < explanation.contributions.size()) {
            out << std::format("... and {} smaller contribution(s)\n",
                               explanation.contributions.size() - shown);
        }
    }
    if (!nearest.empty()) {
        out << "\nnearest training cases (share of this case they have in common)\n";
        for (const Neighbour& n : nearest) {
            out << std::format("  case {:<8} label {}  {:.4f}\n", n.id.value(), digit(n.label),
                               n.shared);
        }
    }
    return exit_ok;
}

// ---- info --------------------------------------------------------------------------------------

int info(const std::string& path, bool json, std::ostream& out, std::ostream& err) {
    const auto model = load_model(path);
    if (!model) {
        return report(err, model.error());
    }
    const Partition& partition = model->partition();
    const FitOptions& options = model->options();
    const auto positive =
        static_cast<std::size_t>(std::ranges::count(model->labels(), Label::positive));
    const std::string mistakes = joined(model->mistakes_per_epoch(), json ? ", " : " ",
                                        [](std::size_t count) { return std::to_string(count); });
    if (json) {
        out << std::format(R"({{"format_version": {}, "cases": {}, "positive_cases": {}, )"
                           R"("features": {}, "elements": {}, "incidences": {}, )"
                           R"("support_policy": "{}", "visit_order": "{}", )"
                           R"("epochs_requested": {}, "seed": {}, "prevalence": {}, )"
                           R"("mistakes_per_epoch": [{}]}})"
                           "\n",
                           model_format_version, partition.case_count(), positive,
                           partition.universe(), partition.size(), partition.case_elements().nnz(),
                           name(options.support), name(options.training.order),
                           options.training.epochs, options.seed, exact(model->prevalence()),
                           mistakes);
        return exit_ok;
    }
    out << std::format("format version   {}\n", model_format_version);
    out << std::format("cases            {} ({} positive, {} negative)\n", partition.case_count(),
                       positive, partition.case_count() - positive);
    out << std::format("features         {}\n", partition.universe());
    out << std::format("elements         {}\n", partition.size());
    out << std::format("incidences       {}\n", partition.case_elements().nnz());
    out << std::format("support policy   {}\n", name(options.support));
    out << std::format("visit order      {}\n", name(options.training.order));
    out << std::format("epochs           {} run of {} requested\n",
                       model->mistakes_per_epoch().size(), options.training.epochs);
    out << std::format("mistakes         {}\n", mistakes);
    out << std::format("seed             {}\n", options.seed);
    out << std::format("prevalence       {:.6f}\n", model->prevalence());
    return exit_ok;
}

} // namespace

int run(std::span<const std::string> arguments, std::ostream& out, std::ostream& err) {
    CLI::App app{"Hypergraph Case-Based Reasoning: a binary classifier for unstructured features"};
    app.name("hcbr");
    app.set_version_flag("--version", std::string{version_string});
    app.require_subcommand(1);

    FitArguments fit_arguments;
    auto* fit_command = app.add_subcommand("fit", "Fit a model on labelled cases");
    fit_command
        ->add_option("-c,--cases", fit_arguments.cases,
                     "Cases, one per line: feature ids separated by blanks")
        ->required()
        ->check(CLI::ExistingFile);
    fit_command
        ->add_option("-l,--labels", fit_arguments.labels, "Labels, one per line: 0/1 or -1/+1")
        ->required()
        ->check(CLI::ExistingFile);
    fit_command->add_option("-o,--model", fit_arguments.model, "Where to write the model")
        ->required();
    fit_command->add_flag(
        "--repair", fit_arguments.repair,
        "Sort the feature ids of a case and drop repeats instead of refusing them");
    fit_command
        ->add_option("--policy", fit_arguments.options.support,
                     "Cases an element's strength is summed over")
        ->transform(CLI::CheckedTransformer(std::map<std::string, SupportPolicy>{
            {"all-cases", SupportPolicy::all_cases}, {"same-class", SupportPolicy::same_class}}))
        ->default_str("all-cases");
    fit_command
        ->add_option("--epochs", fit_arguments.options.training.epochs,
                     "Passes over the training set; stops earlier after a pass without a mistake")
        ->capture_default_str();
    fit_command
        ->add_option("--order", fit_arguments.options.training.order,
                     "Order in which an epoch visits the cases")
        ->transform(CLI::CheckedTransformer(std::map<std::string, VisitOrder>{
            {"given", VisitOrder::as_given}, {"shuffled", VisitOrder::shuffled}}))
        ->default_str("given");
    fit_command
        ->add_option("--seed", fit_arguments.options.seed,
                     "Seed of every random choice: shuffled order, draws of the decision rule")
        ->capture_default_str();
    fit_command
        ->add_option("-j,--threads", fit_arguments.threads,
                     "Threads to compute the strengths with; 0 uses every hardware thread. The "
                     "model does not depend on it")
        ->capture_default_str();

    Input predict_input;
    bool scores = false;
    auto* predict_command = app.add_subcommand("predict", "Classify cases, one answer per line");
    predict_input.add_to(*predict_command);
    predict_input.add_threads_to(*predict_command);
    predict_command->add_flag(
        "--scores", scores,
        "Add columns: support, support toward 0, toward 1, unknown features, basis");

    Input evaluate_input;
    std::string evaluate_labels;
    bool evaluate_json = false;
    auto* evaluate_command =
        app.add_subcommand("evaluate", "Classify labelled cases and report the metrics");
    evaluate_input.add_to(*evaluate_command);
    evaluate_input.add_threads_to(*evaluate_command);
    evaluate_command
        ->add_option("-l,--labels", evaluate_labels, "True labels, one per line: 0/1 or -1/+1")
        ->required()
        ->check(CLI::ExistingFile);
    evaluate_command->add_flag("--json", evaluate_json, "Write one JSON object");

    Input explain_input;
    ExplainArguments explain_arguments;
    auto* explain_command = app.add_subcommand("explain", "Show what a prediction is made of");
    explain_input.add_to(*explain_command);
    explain_command
        ->add_option("--case", explain_arguments.index, "Which case of the file, counted from 0")
        ->capture_default_str();
    explain_command->add_option("--top", explain_arguments.top, "Largest contributions to show")
        ->capture_default_str();
    explain_command
        ->add_option("--neighbours", explain_arguments.neighbours, "Nearest training cases to show")
        ->capture_default_str();
    explain_command->add_flag("--json", explain_arguments.json, "Write one JSON object");

    std::string info_model;
    bool info_json = false;
    auto* info_command = app.add_subcommand("info", "Describe a model file");
    info_command->add_option("-m,--model", info_model, "Model file written by 'hcbr fit'")
        ->required()
        ->check(CLI::ExistingFile);
    info_command->add_flag("--json", info_json, "Write one JSON object");

    try {
        // CLI11 takes the arguments last first.
        std::vector<std::string> reversed(arguments.rbegin(), arguments.rend());
        app.parse(reversed);
    } catch (const CLI::ParseError& error) {
        // Help and version requests arrive here too, with exit code 0.
        return app.exit(error, out, err) == 0 ? exit_ok : exit_usage;
    }

    if (*fit_command) {
        return fit(fit_arguments, out, err);
    }
    if (*predict_command) {
        return predict(predict_input, scores, out, err);
    }
    if (*evaluate_command) {
        return evaluate(evaluate_input, evaluate_labels, evaluate_json, out, err);
    }
    if (*explain_command) {
        return explain(explain_input, explain_arguments, out, err);
    }
    return info(info_model, info_json, out, err);
}

} // namespace hcbr::cli
