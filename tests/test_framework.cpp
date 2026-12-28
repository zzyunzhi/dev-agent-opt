#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>

#include "agentopt/runner.hpp"
#include "agentopt/specialist.hpp"
#include "agentopt/task.hpp"

using namespace agentopt;

namespace {

struct ToyState {
    int x = 0;
    int regime = 0;
};

class ConstSpecialist final : public Specialist<ToyState, int> {
public:
    ConstSpecialist(std::string n, int action, size_t bytes, uint32_t bucket)
        : name_(std::move(n)), action_(action), bytes_(bytes), bucket_(bucket) {}
    std::string_view name() const override { return name_; }
    size_t storage_bytes() const override { return bytes_; }
    void reset() override {}
    void observe(const ToyState&) override {}
    void propose(const ToyState& s, std::vector<Proposal<int>>& out) const override {
        if (s.regime == 0 || action_ > 0) {
            out.push_back({action_, 0, bucket_, 1.0});
        }
    }

private:
    std::string name_;
    int action_;
    size_t bytes_;
    uint32_t bucket_;
};

class SyntheticTask final : public TaskPlugin {
public:
    std::string name() const override { return "synthetic_test"; }
    bool higher_is_better() const override { return true; }
    AggregationMode aggregation_mode() const override { return AggregationMode::GeometricMean; }

    std::vector<Example> load_manifest(const std::string&) const override {
        return {
            {"ex1", "famA", Split::TrainMine, "", {}},
            {"ex2", "famB", Split::TrainMine, "", {}},
            {"ex3", "famA", Split::TrainGate, "", {}},
            {"ex4", "famB", Split::TrainGate, "", {}},
        };
    }

    std::vector<ConstraintCheck> check_constraints(const CandidateSpec& cand) const override {
        const double bytes = cand.params.count("bytes") ? std::stod(cand.params.at("bytes")) : 0.0;
        return {{bytes <= 1024.0, "budget", bytes, 1024.0, "ok"}};
    }

    ExampleEvalResult evaluate_example(
        const CandidateSpec& cand,
        const Example& ex,
        const EvalConfig&,
        std::vector<ResidualEvent>* out_residuals) const override {
        ExampleEvalResult r;
        r.example_id = ex.id;
        r.family = ex.family;
        r.ok = true;
        const double mult = cand.params.count("mult") ? std::stod(cand.params.at("mult")) : 1.0;
        r.primary_score = (ex.family == "famA" ? 1.0 : 4.0) * mult;
        r.metrics["aux"] = r.primary_score * 0.5;
        if (out_residuals) {
            out_residuals->push_back({ex.id, ex.family, "cat_miss", 10.0, "missed", "noop", "delta=+2", {{"k", "v"}}});
            out_residuals->push_back({ex.id, ex.family, "cat_late", 3.0, "late", "deg=1", "deg=3", {}});
        }
        return r;
    }
};

void test_specialist_ensemble() {
    SpecialistEnsemble<ToyState, int> ens(100);
    assert(ens.add(std::make_unique<ConstSpecialist>("s0", 10, 40, 1)));
    assert(ens.add(std::make_unique<ConstSpecialist>("s1", 20, 50, 2)));
    // Exceeds 100-byte budget -> rejected!
    assert(!ens.add(std::make_unique<ConstSpecialist>("s2", 30, 20, 3)));
    assert(ens.total_storage_bytes() == 90);

    // Gradient-free Jeffreys calibration favors specialist 1 after hits.
    for (int i = 0; i < 10; ++i) {
        ens.record_feedback(0, 1, false, -0.5);
        ens.record_feedback(1, 2, true, 1.0);
    }
    auto ranked = ens.rank_proposals({5, 0});
    assert(ranked.size() == 2);
    assert(ranked[0].proposal.action == 20);
    assert(ranked[0].score > ranked[1].score);

    // Leave-one-out bitmask ablation disables specialist 1 without recompile.
    ens.set_active_mask(1ULL << 0);
    assert(ens.total_storage_bytes() == 40);
    auto ablated = ens.rank_proposals({5, 0});
    assert(ablated.size() == 1 && ablated[0].proposal.action == 10);
}

void test_runner_and_minibatches() {
    SyntheticTask task;
    auto examples = task.load_manifest("");
    CandidateSpec cand{"cand_0", "synthetic_test", "main", "abc123", "", "unit test", {{"bytes", "512"}, {"mult", "2.0"}}};
    EvalConfig cfg;
    cfg.split = Split::TrainMine;
    cfg.threads = 2;
    cfg.collect_residuals = true;

    EvalRunner runner;
    std::vector<ResidualEvent> residuals;
    auto summary = runner.evaluate_split(task, cand, examples, cfg, &residuals);
    assert(summary.all_constraints_passed());
    assert(summary.num_ok == 2);
    // Geomean of 2.0 and 8.0 = 4.0
    assert(std::abs(summary.aggregate_score - 4.0) < 1e-6);
    assert(residuals.size() == 4);

    auto batches = EvalRunner::build_minibatches(residuals, 2, 4);
    assert(batches.size() == 2);
    assert(batches[0].distinct_families == 2);

    const std::string tmp_dir = "/tmp/agentopt_unit_test";
    std::filesystem::remove_all(tmp_dir);
    EvalRunner::export_minibatches(batches, tmp_dir + "/mb");
    assert(std::filesystem::exists(tmp_dir + "/mb/index.json"));
    EvalRunner::append_ledger_and_scoreboard(
        tmp_dir + "/ledger.jsonl", tmp_dir + "/SCOREBOARD.md", summary, "ACCEPT", 2.0);
    assert(std::filesystem::exists(tmp_dir + "/ledger.jsonl"));
    assert(std::filesystem::exists(tmp_dir + "/SCOREBOARD.md"));
    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
    test_specialist_ensemble();
    test_runner_and_minibatches();
    std::cout << "All agentopt framework tests passed!\n";
    return 0;
}
