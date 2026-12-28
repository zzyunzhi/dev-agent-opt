#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace agentopt {

enum class Split {
    TrainFit,
    TrainMine,
    TrainGate,
    HeldOutTest,
    TrainGateV2,
    HeldOutTestV2,
};

inline std::string to_string(Split s) {
    switch (s) {
        case Split::TrainFit:      return "train_fit";
        case Split::TrainMine:     return "train_mine";
        case Split::TrainGate:     return "train_gate";
        case Split::HeldOutTest:   return "held_out_test";
        case Split::TrainGateV2:   return "train_gate_v2";
        case Split::HeldOutTestV2: return "held_out_test_v2";
    }
    return "unknown";
}

inline Split parse_split(const std::string& s) {
    if (s == "train_fit") return Split::TrainFit;
    if (s == "train_mine") return Split::TrainMine;
    if (s == "train_gate") return Split::TrainGate;
    if (s == "held_out_test") return Split::HeldOutTest;
    if (s == "train_gate_v2") return Split::TrainGateV2;
    if (s == "held_out_test_v2") return Split::HeldOutTestV2;
    throw std::invalid_argument("Unknown split name: " + s);
}

enum class AggregationMode {
    ArithmeticMean,
    GeometricMean,
};

struct Example {
    std::string id;
    std::string family;
    Split split = Split::TrainMine;
    std::string uri;
    std::map<std::string, std::string> meta;
};

struct ConstraintCheck {
    bool passed = true;
    std::string name;
    double actual = 0.0;
    double limit = 0.0;
    std::string detail;
};

struct CandidateSpec {
    std::string id;
    std::string task_name;
    std::string git_branch;
    std::string git_commit;
    std::string artifact_path;  // binary, plugin path, or config path
    std::string notes;
    std::map<std::string, std::string> params;
};

struct EvalConfig {
    Split split = Split::TrainGate;
    int threads = 4;
    bool collect_residuals = false;
    size_t max_residuals_per_example = 32;
    std::map<std::string, std::string> task_options;
};

struct ResidualEvent {
    std::string example_id;
    std::string family;
    std::string category;
    double impact_score = 0.0;
    std::string summary;
    std::string current_behavior;
    std::string oracle_signal;
    std::map<std::string, std::string> features;
};

struct ExampleEvalResult {
    std::string example_id;
    std::string family;
    bool ok = false;
    double primary_score = 0.0;
    double runtime_sec = 0.0;
    std::map<std::string, double> metrics;
    std::string error_message;
};

struct SplitSummary {
    CandidateSpec candidate;
    Split split = Split::TrainGate;
    std::string timestamp_utc;
    bool higher_is_better = true;
    AggregationMode aggregation = AggregationMode::ArithmeticMean;
    double aggregate_score = 0.0;
    double total_runtime_sec = 0.0;
    size_t num_examples = 0;
    size_t num_ok = 0;
    std::vector<ConstraintCheck> constraints;
    std::map<std::string, double> mean_metrics;
    std::map<std::string, double> family_scores;
    std::vector<ExampleEvalResult> per_example;

    bool all_constraints_passed() const {
        for (const auto& c : constraints) {
            if (!c.passed) return false;
        }
        return num_ok == num_examples && num_examples > 0;
    }
};

struct MinibatchCluster {
    std::string cluster_id;
    std::string category;
    size_t total_events = 0;
    size_t distinct_families = 0;
    double total_impact = 0.0;
    std::vector<ResidualEvent> events;
};

}  // namespace agentopt
