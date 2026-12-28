#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "agentopt/types.hpp"

namespace agentopt {

// Generic TaskPlugin interface: plug ANY domain (ChampSim DPC-4, Postgres query opt,
// compression, theorem proving, robotics, etc.) into the minibatch optimization loop.
class TaskPlugin {
public:
    virtual ~TaskPlugin() = default;

    virtual std::string name() const = 0;
    virtual bool higher_is_better() const = 0;
    virtual AggregationMode aggregation_mode() const = 0;

    virtual std::vector<Example> load_manifest(const std::string& manifest_path) const = 0;

    virtual std::vector<ConstraintCheck> check_constraints(
        const CandidateSpec& cand) const = 0;

    virtual ExampleEvalResult evaluate_example(
        const CandidateSpec& cand,
        const Example& example,
        const EvalConfig& cfg,
        std::vector<ResidualEvent>* out_residuals) const = 0;
};

class TaskRegistry {
public:
    using Factory = std::function<std::unique_ptr<TaskPlugin>()>;

    static TaskRegistry& instance();

    void register_task(const std::string& name, Factory factory);
    std::unique_ptr<TaskPlugin> create(const std::string& name) const;
    std::vector<std::string> list_tasks() const;

private:
    std::map<std::string, Factory> factories_;
};

void register_dpc4_task();

}  // namespace agentopt
