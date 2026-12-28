#include "agentopt/runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>

#include "agentopt/json.hpp"

namespace agentopt {
namespace {

std::string utc_now_iso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
    gmtime_r(&tt, &tm_utc);
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

double aggregate_values(const std::vector<double>& vals, AggregationMode mode) {
    if (vals.empty()) return 0.0;
    if (mode == AggregationMode::GeometricMean) {
        double log_sum = 0.0;
        size_t n = 0;
        for (double v : vals) {
            if (v > 0.0 && std::isfinite(v)) {
                log_sum += std::log(v);
                ++n;
            }
        }
        return n > 0 ? std::exp(log_sum / static_cast<double>(n)) : 0.0;
    }
    double sum = 0.0;
    for (double v : vals) sum += v;
    return sum / static_cast<double>(vals.size());
}

}  // namespace

SplitSummary EvalRunner::evaluate_split(
    const TaskPlugin& task,
    const CandidateSpec& cand,
    const std::vector<Example>& all_examples,
    const EvalConfig& cfg,
    std::vector<ResidualEvent>* out_residuals) const {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<Example> selected;
    for (const auto& ex : all_examples) {
        if (ex.split == cfg.split) selected.push_back(ex);
    }

    SplitSummary summary;
    summary.candidate = cand;
    summary.split = cfg.split;
    summary.timestamp_utc = utc_now_iso();
    summary.higher_is_better = task.higher_is_better();
    summary.aggregation = task.aggregation_mode();
    summary.num_examples = selected.size();
    summary.constraints = task.check_constraints(cand);
    summary.per_example.resize(selected.size());

    std::vector<std::vector<ResidualEvent>> per_ex_residuals;
    if (out_residuals != nullptr && cfg.collect_residuals) {
        per_ex_residuals.resize(selected.size());
    }

    const int n_threads = std::max(1, std::min<int>(cfg.threads, static_cast<int>(selected.size())));
    std::atomic<size_t> next_idx{0};

    auto worker = [&]() {
        while (true) {
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= selected.size()) break;
            std::vector<ResidualEvent>* res_ptr =
                (out_residuals != nullptr && cfg.collect_residuals) ? &per_ex_residuals[idx] : nullptr;
            summary.per_example[idx] = task.evaluate_example(cand, selected[idx], cfg, res_ptr);
        }
    };

    if (n_threads <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads));
        for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    std::vector<double> ok_scores;
    std::map<std::string, std::vector<double>> family_vals;
    std::map<std::string, std::vector<double>> metric_vals;

    for (size_t i = 0; i < summary.per_example.size(); ++i) {
        const auto& r = summary.per_example[i];
        if (r.ok) {
            ++summary.num_ok;
            ok_scores.push_back(r.primary_score);
            family_vals[r.family].push_back(r.primary_score);
            for (const auto& [k, v] : r.metrics) {
                metric_vals[k].push_back(v);
            }
        }
        if (out_residuals != nullptr && cfg.collect_residuals) {
            for (auto& ev : per_ex_residuals[i]) {
                out_residuals->push_back(std::move(ev));
            }
        }
    }

    summary.aggregate_score = aggregate_values(ok_scores, summary.aggregation);
    for (const auto& [fam, vals] : family_vals) {
        summary.family_scores[fam] = aggregate_values(vals, summary.aggregation);
    }
    for (const auto& [k, vals] : metric_vals) {
        summary.mean_metrics[k] = aggregate_values(vals, AggregationMode::ArithmeticMean);
    }

    const auto t1 = std::chrono::steady_clock::now();
    summary.total_runtime_sec = std::chrono::duration<double>(t1 - t0).count();
    return summary;
}

std::vector<MinibatchCluster> EvalRunner::build_minibatches(
    const std::vector<ResidualEvent>& residuals,
    size_t num_minibatches,
    size_t max_events_per_batch) {
    if (residuals.empty() || num_minibatches == 0 || max_events_per_batch == 0) return {};

    // Sort all residuals descending by impact_score so highest-value signals come first.
    std::vector<ResidualEvent> sorted = residuals;
    std::stable_sort(sorted.begin(), sorted.end(), [](const ResidualEvent& a, const ResidualEvent& b) {
        if (a.impact_score != b.impact_score) return a.impact_score > b.impact_score;
        return a.example_id < b.example_id;
    });

    // Group by category first; if fewer categories than num_minibatches, shard large
    // categories round-robin so every minibatch gets diverse cross-family high-impact events.
    std::map<std::string, std::vector<ResidualEvent>> by_cat;
    for (const auto& ev : sorted) {
        by_cat[ev.category].push_back(ev);
    }

    std::vector<MinibatchCluster> out;
    size_t batch_counter = 0;

    // Allocate batches across categories proportional to total impact, minimum 1 per category.
    std::vector<std::pair<double, std::string>> cat_order;
    double grand_impact = 0.0;
    for (const auto& [cat, evs] : by_cat) {
        double imp = 0.0;
        for (const auto& e : evs) imp += e.impact_score;
        cat_order.push_back({imp, cat});
        grand_impact += imp;
    }
    std::sort(cat_order.begin(), cat_order.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    for (const auto& [cat_imp, cat] : cat_order) {
        const auto& evs = by_cat[cat];
        size_t alloc = 1;
        if (grand_impact > 0.0 && num_minibatches > cat_order.size()) {
            const double share = (cat_imp / grand_impact) * static_cast<double>(num_minibatches);
            alloc = std::max<size_t>(1, static_cast<size_t>(std::llround(share)));
        }
        alloc = std::min<size_t>(alloc, std::max<size_t>(1, (evs.size() + max_events_per_batch - 1) / max_events_per_batch));

        std::vector<MinibatchCluster> shards(alloc);
        for (size_t s = 0; s < alloc; ++s) {
            std::ostringstream id_ss;
            id_ss << "mb_" << std::setw(2) << std::setfill('0') << batch_counter++;
            shards[s].cluster_id = id_ss.str();
            shards[s].category = cat;
        }
        // Round-robin assignment preserves cross-family diversity in each shard.
        for (size_t i = 0; i < evs.size(); ++i) {
            auto& sh = shards[i % alloc];
            if (sh.events.size() < max_events_per_batch) {
                sh.events.push_back(evs[i]);
                sh.total_impact += evs[i].impact_score;
            }
        }
        for (auto& sh : shards) {
            if (sh.events.empty()) continue;
            std::set<std::string> fams;
            for (const auto& e : sh.events) fams.insert(e.family);
            sh.total_events = sh.events.size();
            sh.distinct_families = fams.size();
            out.push_back(std::move(sh));
        }
    }

    if (out.size() > num_minibatches) {
        std::sort(out.begin(), out.end(), [](const MinibatchCluster& a, const MinibatchCluster& b) {
            return a.total_impact > b.total_impact;
        });
        out.resize(num_minibatches);
    }
    return out;
}

void EvalRunner::export_minibatches(
    const std::vector<MinibatchCluster>& batches,
    const std::string& out_dir) {
    std::filesystem::create_directories(out_dir);

    std::ofstream idx(std::filesystem::path(out_dir) / "index.json");
    idx << "{\n  \"num_minibatches\": " << batches.size() << ",\n  \"minibatches\": [\n";

    for (size_t b = 0; b < batches.size(); ++b) {
        const auto& mb = batches[b];
        const std::string fname = mb.cluster_id + ".json";
        const auto fpath = std::filesystem::path(out_dir) / fname;

        idx << "    {\"id\": " << json::quote(mb.cluster_id)
            << ", \"file\": " << json::quote(fname)
            << ", \"category\": " << json::quote(mb.category)
            << ", \"events\": " << mb.total_events
            << ", \"distinct_families\": " << mb.distinct_families
            << ", \"total_impact\": " << json::number(mb.total_impact, 4) << "}"
            << (b + 1 < batches.size() ? "," : "") << "\n";

        std::ofstream mf(fpath);
        mf << "{\n"
           << "  \"cluster_id\": " << json::quote(mb.cluster_id) << ",\n"
           << "  \"category\": " << json::quote(mb.category) << ",\n"
           << "  \"total_events\": " << mb.total_events << ",\n"
           << "  \"distinct_families\": " << mb.distinct_families << ",\n"
           << "  \"total_impact\": " << json::number(mb.total_impact, 4) << ",\n"
           << "  \"events\": [\n";
        for (size_t i = 0; i < mb.events.size(); ++i) {
            const auto& ev = mb.events[i];
            mf << "    {\n"
               << "      \"example_id\": " << json::quote(ev.example_id) << ",\n"
               << "      \"family\": " << json::quote(ev.family) << ",\n"
               << "      \"category\": " << json::quote(ev.category) << ",\n"
               << "      \"impact_score\": " << json::number(ev.impact_score, 4) << ",\n"
               << "      \"summary\": " << json::quote(ev.summary) << ",\n"
               << "      \"current_behavior\": " << json::quote(ev.current_behavior) << ",\n"
               << "      \"oracle_signal\": " << json::quote(ev.oracle_signal) << ",\n"
               << "      \"features\": " << json::map_string(ev.features) << "\n"
               << "    }" << (i + 1 < mb.events.size() ? "," : "") << "\n";
        }
        mf << "  ]\n}\n";
    }
    idx << "  ]\n}\n";
}

std::string EvalRunner::summary_to_json(
    const SplitSummary& summary,
    const std::string& decision,
    std::optional<double> baseline_score) {
    std::ostringstream oss;
    oss << "{"
        << "\"timestamp_utc\":" << json::quote(summary.timestamp_utc)
        << ",\"candidate_id\":" << json::quote(summary.candidate.id)
        << ",\"task\":" << json::quote(summary.candidate.task_name)
        << ",\"git_branch\":" << json::quote(summary.candidate.git_branch)
        << ",\"git_commit\":" << json::quote(summary.candidate.git_commit)
        << ",\"split\":" << json::quote(to_string(summary.split))
        << ",\"aggregate_score\":" << json::number(summary.aggregate_score, 6)
        << ",\"higher_is_better\":" << (summary.higher_is_better ? "true" : "false")
        << ",\"aggregation\":" << json::quote(summary.aggregation == AggregationMode::GeometricMean ? "geomean" : "mean")
        << ",\"num_ok\":" << summary.num_ok
        << ",\"num_examples\":" << summary.num_examples
        << ",\"constraints_ok\":" << (summary.all_constraints_passed() ? "true" : "false")
        << ",\"runtime_sec\":" << json::number(summary.total_runtime_sec, 2)
        << ",\"decision\":" << json::quote(decision);
    if (baseline_score.has_value() && *baseline_score > 0.0) {
        const double ratio = summary.aggregate_score / *baseline_score;
        oss << ",\"baseline_score\":" << json::number(*baseline_score, 6)
            << ",\"ratio_vs_baseline\":" << json::number(ratio, 6);
    }
    oss << ",\"notes\":" << json::quote(summary.candidate.notes)
        << ",\"family_scores\":" << json::map_double(summary.family_scores)
        << ",\"mean_metrics\":" << json::map_double(summary.mean_metrics)
        << ",\"constraints\":[";
    for (size_t i = 0; i < summary.constraints.size(); ++i) {
        const auto& c = summary.constraints[i];
        if (i > 0) oss << ",";
        oss << "{\"name\":" << json::quote(c.name)
            << ",\"passed\":" << (c.passed ? "true" : "false")
            << ",\"actual\":" << json::number(c.actual, 2)
            << ",\"limit\":" << json::number(c.limit, 2)
            << ",\"detail\":" << json::quote(c.detail) << "}";
    }
    oss << "],\"per_example\":[";
    for (size_t i = 0; i < summary.per_example.size(); ++i) {
        const auto& r = summary.per_example[i];
        if (i > 0) oss << ",";
        oss << "{\"id\":" << json::quote(r.example_id)
            << ",\"family\":" << json::quote(r.family)
            << ",\"ok\":" << (r.ok ? "true" : "false")
            << ",\"score\":" << json::number(r.primary_score, 6)
            << ",\"runtime_sec\":" << json::number(r.runtime_sec, 2)
            << ",\"metrics\":" << json::map_double(r.metrics) << "}";
    }
    oss << "]}";
    return oss.str();
}

void EvalRunner::append_ledger_and_scoreboard(
    const std::string& ledger_jsonl_path,
    const std::string& scoreboard_md_path,
    const SplitSummary& summary,
    const std::string& decision,
    std::optional<double> baseline_score) {
    std::filesystem::path lp(ledger_jsonl_path);
    if (lp.has_parent_path()) std::filesystem::create_directories(lp.parent_path());

    {
        std::ofstream lf(ledger_jsonl_path, std::ios::app);
        lf << summary_to_json(summary, decision, baseline_score) << "\n";
    }

    // Append row to markdown scoreboard (create header if file does not exist).
    std::filesystem::path sp(scoreboard_md_path);
    if (sp.has_parent_path()) std::filesystem::create_directories(sp.parent_path());
    const bool exists = std::filesystem::exists(sp) && std::filesystem::file_size(sp) > 0;
    std::ofstream sf(scoreboard_md_path, std::ios::app);
    if (!exists) {
        sf << "# Consistent Evaluation Scoreboard\n\n"
           << "| Timestamp (UTC) | Candidate | Branch | Split | Score | vs Baseline | Ok | Constraints | Runtime(s) | Decision | Notes |\n"
           << "|---|---|---|---|---:|---:|---:|---|---:|---|---|\n";
    }
    std::ostringstream ratio_ss;
    if (baseline_score.has_value() && *baseline_score > 0.0) {
        const double pct = (summary.aggregate_score / *baseline_score - 1.0) * 100.0;
        ratio_ss << std::fixed << std::setprecision(3) << (summary.aggregate_score / *baseline_score)
                 << "x (" << (pct >= 0.0 ? "+" : "") << std::setprecision(2) << pct << "%)";
    } else {
        ratio_ss << "-";
    }
    sf << "| " << summary.timestamp_utc
       << " | `" << summary.candidate.id << "`"
       << " | `" << summary.candidate.git_branch << "`"
       << " | `" << to_string(summary.split) << "`"
       << " | " << std::fixed << std::setprecision(5) << summary.aggregate_score
       << " | " << ratio_ss.str()
       << " | " << summary.num_ok << "/" << summary.num_examples
       << " | " << (summary.all_constraints_passed() ? "PASS" : "FAIL")
       << " | " << std::fixed << std::setprecision(1) << summary.total_runtime_sec
       << " | **" << decision << "**"
       << " | " << summary.candidate.notes << " |\n";
}

}  // namespace agentopt
