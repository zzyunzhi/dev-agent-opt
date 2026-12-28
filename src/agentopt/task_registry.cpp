#include "agentopt/task.hpp"

#include <stdexcept>

namespace agentopt {

TaskRegistry& TaskRegistry::instance() {
    static TaskRegistry reg;
    return reg;
}

void TaskRegistry::register_task(const std::string& name, Factory factory) {
    factories_[name] = std::move(factory);
}

std::unique_ptr<TaskPlugin> TaskRegistry::create(const std::string& name) const {
    auto it = factories_.find(name);
    if (it == factories_.end()) {
        throw std::runtime_error("Unknown task plugin: " + name);
    }
    return it->second();
}

std::vector<std::string> TaskRegistry::list_tasks() const {
    std::vector<std::string> names;
    names.reserve(factories_.size());
    for (const auto& [k, _] : factories_) names.push_back(k);
    return names;
}

}  // namespace agentopt
