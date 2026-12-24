#include <hcbr/io.hpp>

#include "temp_dir.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cli.hpp>

#include <filesystem>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using hcbr::test::TempDir;

namespace {

struct Outcome {
    int code = 0;
    std::string out;
    std::string err;
};

Outcome hcbr_command(std::initializer_list<std::string> arguments) {
    const std::vector<std::string> list{arguments};
    std::ostringstream out;
    std::ostringstream err;
    Outcome outcome;
    outcome.code = hcbr::cli::run(list, out, err);
    outcome.out = out.str();
    outcome.err = err.str();
    return outcome;
}

/// The worked example of the paper as files, and a model fitted on it.
struct Example {
    TempDir dir;
    std::string cases = dir.write("cases.txt", "0 1 2 3 4 9 10\n"
                                               "3 4 8 9 10 11 12 13\n"
                                               "2 3 4 5 6 7 8\n")
                            .string();
    std::string labels = dir.write("labels.txt", "1\n-1\n1\n").string();
    std::string model = (dir.path() / "model.hcbr").string();

    Example() {
        const auto fitted = hcbr_command({"fit", "-c", cases, "-l", labels, "-o", model});
        REQUIRE(fitted.code == 0);
    }
};

} // namespace

TEST_CASE("hcbr fit writes a model and summarises it", "[cli]") {
    const TempDir dir;
    const auto cases = dir.write("cases.txt", "0 1\n1 2\n").string();
    const auto labels = dir.write("labels.txt", "1\n0\n").string();
    const auto model = (dir.path() / "m.hcbr").string();

    const auto outcome =
        hcbr_command({"fit", "--cases", cases, "--labels", labels, "--model", model, "--epochs",
                      "3", "--policy", "same-class", "--order", "shuffled", "--seed", "11"});
    CHECK(outcome.code == 0);
    CHECK(outcome.err.empty());
    CHECK_THAT(outcome.out, ContainsSubstring("cases      2 (1 positive, 1 negative)"));
    CHECK_THAT(outcome.out, ContainsSubstring("elements   3"));
    CHECK(std::filesystem::exists(model));

    const auto info = hcbr_command({"info", "-m", model});
    CHECK(info.code == 0);
    CHECK_THAT(info.out, ContainsSubstring("support policy   same-class"));
    CHECK_THAT(info.out, ContainsSubstring("visit order      shuffled"));
    CHECK_THAT(info.out, ContainsSubstring("seed             11"));
    CHECK_THAT(info.out, ContainsSubstring("prevalence       0.500000"));

    SECTION("the same model on any number of threads") {
        const auto threaded = (dir.path() / "threaded.hcbr").string();
        const auto again = hcbr_command({"fit", "--cases", cases, "--labels", labels, "--model",
                                         threaded, "--epochs", "3", "--policy", "same-class",
                                         "--order", "shuffled", "--seed", "11", "--threads", "4"});
        CHECK(again.code == 0);
        CHECK(hcbr::read_file(threaded).value() == hcbr::read_file(model).value());
    }
}

TEST_CASE("hcbr predict writes one answer per case", "[cli]") {
    const Example example;

    const auto plain = hcbr_command({"predict", "-m", example.model, "-c", example.cases});
    CHECK(plain.code == 0);
    CHECK(plain.out == "1\n0\n1\n");

    SECTION("on any number of threads") {
        for (const std::string threads : {"1", "4", "0"}) {
            const auto threaded = hcbr_command(
                {"predict", "-m", example.model, "-c", example.cases, "--threads", threads});
            CHECK(threaded.code == 0);
            CHECK(threaded.out == plain.out);
        }
        const auto evaluated = hcbr_command({"evaluate", "-m", example.model, "-c", example.cases,
                                             "-l", example.labels, "-j", "4"});
        CHECK(evaluated.code == 0);
        CHECK(evaluated.out == hcbr_command({"evaluate", "-m", example.model, "-c", example.cases,
                                             "-l", example.labels})
                                   .out);
    }
    SECTION("with the support behind each answer") {
        const auto scored =
            hcbr_command({"predict", "-m", example.model, "-c", example.cases, "--scores"});
        CHECK(scored.code == 0);
        // s(x1) = 425/49203, the 0.0086 of the paper, written so that it reads back exactly.
        CHECK_THAT(scored.out, ContainsSubstring("1\t0.00863768469402"));
        CHECK_THAT(scored.out, ContainsSubstring("\t0\tconstraint_met\n"));
    }
    SECTION("a case the model knows nothing about is decided by a draw") {
        const auto unknown = example.dir.write("unknown.txt", "500 501\n").string();
        const auto scored =
            hcbr_command({"predict", "-m", example.model, "-c", unknown, "--scores"});
        CHECK(scored.code == 0);
        CHECK_THAT(scored.out, ContainsSubstring("\t2\tprevalence_draw\n"));
    }
    SECTION("the decision rule can be set") {
        // No amount of support is enough for the positive class: everything is answered 0.
        const auto strict = hcbr_command({"predict", "-m", example.model, "-c", example.cases,
                                          "--eta-bar-positive", "1", "--otherwise-positive", "0"});
        CHECK(strict.code == 0);
        CHECK(strict.out == "0\n0\n0\n");
    }
    SECTION("ids out of order are refused unless --repair is given") {
        const auto unsorted = example.dir.write("unsorted.txt", "10 9 4 3 2 1 0\n").string();
        const auto refused = hcbr_command({"predict", "-m", example.model, "-c", unsorted});
        CHECK(refused.code == 1);
        CHECK_THAT(refused.err, ContainsSubstring("unsorted.txt:1: invalid_case"));
        const auto repaired =
            hcbr_command({"predict", "-m", example.model, "-c", unsorted, "--repair"});
        CHECK(repaired.code == 0);
        CHECK(repaired.out == "1\n");
    }
}

TEST_CASE("hcbr evaluate reports the confusion matrix and the metrics", "[cli]") {
    const Example example;

    const auto text =
        hcbr_command({"evaluate", "-m", example.model, "-c", example.cases, "-l", example.labels});
    CHECK(text.code == 0);
    CHECK_THAT(text.out, ContainsSubstring("true positive    2"));
    CHECK_THAT(text.out, ContainsSubstring("true negative    1"));
    CHECK_THAT(text.out, ContainsSubstring("accuracy         1.000000"));
    CHECK_THAT(text.out, ContainsSubstring("matthews         1.000000"));

    SECTION("as JSON") {
        const auto json = hcbr_command(
            {"evaluate", "-m", example.model, "-c", example.cases, "-l", example.labels, "--json"});
        CHECK(json.code == 0);
        CHECK(json.out == R"({"cases": 3, "true_positive": 2, "false_positive": 0, )"
                          R"("true_negative": 1, "false_negative": 0, "decided_by_draw": 0, )"
                          R"("accuracy": 1, "precision": 1, "recall": 1, "specificity": 1, )"
                          R"("f1": 1, "matthews": 1})"
                          "\n");
    }
    SECTION("labels and cases of different lengths are an error") {
        const auto short_labels = example.dir.write("short.txt", "1\n").string();
        const auto outcome = hcbr_command(
            {"evaluate", "-m", example.model, "-c", example.cases, "-l", short_labels});
        CHECK(outcome.code == 1);
        CHECK_THAT(outcome.err, ContainsSubstring("size_mismatch: 3 cases but 1 labels"));
    }
}

TEST_CASE("hcbr explain shows what a prediction is made of", "[cli]") {
    const Example example;

    const auto text = hcbr_command(
        {"explain", "-m", example.model, "-c", example.cases, "--case", "1", "--top", "2"});
    CHECK(text.code == 0);
    CHECK_THAT(text.out, ContainsSubstring("case 1: predicted 0 (constraint_met)"));
    CHECK_THAT(text.out, ContainsSubstring("8 features, 0 unknown to the model, 4 elements met"));
    // The largest contribution to x2 is e7 = {11, 12, 13}: 3/8 of the case, in no positive case.
    CHECK_THAT(text.out, ContainsSubstring("0.3750          0          1  11 12 13"));
    CHECK_THAT(text.out, ContainsSubstring("... and 2 smaller contribution(s)"));
    CHECK_THAT(text.out, ContainsSubstring("case 1        label 0  1.0000"));

    SECTION("as JSON") {
        const auto json =
            hcbr_command({"explain", "-m", example.model, "-c", example.cases, "--case", "1",
                          "--top", "1", "--neighbours", "1", "--json"});
        CHECK(json.code == 0);
        CHECK_THAT(json.out,
                   ContainsSubstring(R"({"case": 1, "label": 0, "basis": "constraint_met")"));
        CHECK_THAT(json.out,
                   ContainsSubstring(R"("features": [11, 12, 13], "shared": 3, "weight": 0.375)"));
        CHECK_THAT(json.out, ContainsSubstring(
                                 R"("nearest_cases": [{"case": 1, "label": 0, "shared": 1}]})"));
    }
    SECTION("a case number beyond the file is an error") {
        const auto outcome =
            hcbr_command({"explain", "-m", example.model, "-c", example.cases, "--case", "3"});
        CHECK(outcome.code == 1);
        CHECK_THAT(outcome.err, ContainsSubstring("--case 3 but the file has 3 case(s)"));
    }
}

TEST_CASE("hcbr info describes a model, as text or JSON", "[cli]") {
    const Example example;
    const auto json = hcbr_command({"info", "-m", example.model, "--json"});
    CHECK(json.code == 0);
    CHECK(json.out == R"({"format_version": 1, "cases": 3, "positive_cases": 2, )"
                      R"("features": 14, "elements": 7, "incidences": 12, )"
                      R"("support_policy": "all-cases", "visit_order": "given", )"
                      R"("epochs_requested": 1, "seed": 0, )"
                      R"("prevalence": 0.6666666666666666, "mistakes_per_epoch": [0]})"
                      "\n");
}

TEST_CASE("hcbr tells usage errors from failures", "[cli]") {
    const Example example;

    SECTION("help and version succeed") {
        const auto help = hcbr_command({"--help"});
        CHECK(help.code == 0);
        CHECK_THAT(help.out, ContainsSubstring("fit"));
        CHECK_THAT(help.out, ContainsSubstring("explain"));
        const auto version = hcbr_command({"--version"});
        CHECK(version.code == 0);
        CHECK_THAT(version.out, ContainsSubstring("0."));
        CHECK(hcbr_command({"predict", "--help"}).code == 0);
    }
    SECTION("a wrong command line exits with 2") {
        CHECK(hcbr_command({}).code == 2);
        CHECK(hcbr_command({"frobnicate"}).code == 2);
        CHECK(hcbr_command({"fit", "-c", example.cases}).code == 2); // no labels, no model
        CHECK(hcbr_command({"predict", "-m", example.model, "-c", "no-such-file"}).code == 2);
        CHECK(hcbr_command({"fit", "-c", example.cases, "-l", example.labels, "-o", example.model,
                            "--policy", "sometimes"})
                  .code == 2);
        CHECK(hcbr_command({"predict", "-m", example.model, "-c", example.cases,
                            "--otherwise-positive", "2"})
                  .code == 2);
    }
    SECTION("a command that cannot be carried out exits with 1 and says why") {
        // A hyper-parameter outside its range.
        const auto range = hcbr_command(
            {"predict", "-m", example.model, "-c", example.cases, "--eta-negative", "-1"});
        CHECK(range.code == 1);
        CHECK_THAT(range.err, ContainsSubstring("invalid_argument: eta[0] must be at least 0"));
        CHECK(range.out.empty());

        // A model file that is not one.
        const auto not_a_model = hcbr_command({"info", "-m", example.cases});
        CHECK(not_a_model.code == 1);
        CHECK_THAT(not_a_model.err, ContainsSubstring("invalid_model"));

        // Malformed training data, with the file and the line.
        const auto bad = example.dir.write("bad.txt", "1 2\nx\n1\n").string();
        const auto fit =
            hcbr_command({"fit", "-c", bad, "-l", example.labels, "-o", example.model});
        CHECK(fit.code == 1);
        CHECK_THAT(fit.err, ContainsSubstring("bad.txt:2: parse"));

        // Nothing to learn from.
        const auto empty = example.dir.write("empty.txt", "").string();
        const auto no_case = hcbr_command({"fit", "-c", empty, "-l", empty, "-o", example.model});
        CHECK(no_case.code == 1);
        CHECK_THAT(no_case.err, ContainsSubstring("invalid_argument"));
    }
}
