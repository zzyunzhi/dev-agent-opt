#pragma once

#include <optional>
#include <string>
#include <vector>

#include "agentopt/task.hpp"
#include "agentopt/types.hpp"

namespace agentopt {

// Multi-threaded, task-agnostic evaluation runner, residual minibatch exporter,
// and append-only consistent eval scoreboard tracker.
class EvalRunner {
public:
    SplitSummary evaluate_split(
        const TaskPlugin& task,
        const CandidateSpec& cand,
        const std::vector<Example>& all_examples,
        const EvalConfig& cfg,
        std::vector<ResidualEvent>* out_residuals = nullptr) const;

    // Group residual events into balanced, high-impact minibatches for parallel
    // cheap-model swarm inspection, ensuring cross-family diversity.
    static std::vector<MinibatchCluster> build_minibatches(
        const std::vector<ResidualEvent>& residuals,
        size_t num_minibatches,
        size_t max_events_per_batch);

    static void export_minibatches(
        const std::vector<MinibatchCluster>& batches,
        const std::string& out_dir);

    static void append_ledger_and_scoreboard(
        const std::string& ledger_jsonl_path,
        const std::string& scoreboard_md_path,
        const SplitSummary& summary,
        const std::string& decision,
        std::optional<double> baseline_score = std::nullopt);

    static std::string summary_to_json(
        const SplitSummary& summary,
        const std::string& decision,
        std::optional<double> baseline_score = std::nullopt);
};

}  // namespace agentopt
