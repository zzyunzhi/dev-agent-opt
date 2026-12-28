#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <regex>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <vector>

extern char** environ;

#include "agentopt/task.hpp"
#include "agentopt/types.hpp"

namespace agentopt {
namespace {

std::vector<std::string> split_tab(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, '\t')) out.push_back(tok);
    return out;
}

std::string slurp_file(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Lightweight targeted JSON number extractor for ChampSim ROI JSON output.
bool extract_after_key(const std::string& text, const std::string& anchor,
                       const std::string& key, double& out_val) {
    const size_t pos_anchor = anchor.empty() ? 0 : text.find(anchor);
    if (pos_anchor == std::string::npos) return false;
    const std::string needle = "\"" + key + "\"";
    const size_t pos_key = text.find(needle, pos_anchor);
    if (pos_key == std::string::npos) return false;
    const size_t pos_colon = text.find(':', pos_key + needle.size());
    if (pos_colon == std::string::npos) return false;
    size_t p = pos_colon + 1;
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '[')) ++p;
    char* endp = nullptr;
    const double v = std::strtod(text.c_str() + p, &endp);
    if (endp == text.c_str() + p) return false;
    out_val = v;
    return true;
}

bool extract_json_string_field(const std::string& line, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\":\"";
    const size_t p = line.find(needle);
    if (p == std::string::npos) return false;
    size_t i = p + needle.size();
    std::string res;
    while (i < line.size()) {
        if (line[i] == '\\' && i + 1 < line.size()) {
            const char n = line[i + 1];
            if (n == 'n') res.push_back('\n');
            else if (n == 't') res.push_back('\t');
            else res.push_back(n);
            i += 2;
        } else if (line[i] == '"') {
            out = std::move(res);
            return true;
        } else {
            res.push_back(line[i++]);
        }
    }
    return false;
}

bool extract_json_double_field(const std::string& line, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\":";
    const size_t p = line.find(needle);
    if (p == std::string::npos) return false;
    char* endp = nullptr;
    const double v = std::strtod(line.c_str() + p + needle.size(), &endp);
    if (endp == line.c_str() + p + needle.size()) return false;
    out = v;
    return true;
}

struct SingleRunMetrics {
    bool ok = false;
    double ipc = 0.0;
    double instructions = 0.0;
    double cycles = 0.0;
    double l1d_issued = 0.0, l1d_useful = 0.0, l1d_useless = 0.0, l1d_late = 0.0;
    double l2c_issued = 0.0, l2c_useful = 0.0, l2c_useless = 0.0, l2c_late = 0.0, l2c_load_miss = 0.0;
    double llc_load_miss = 0.0;
    std::string err;
};

// Lock-free parallel shell execution (avoids macOS libsystem_c's global mutex inside std::system()).
int spawn_shell_command(const std::string& cmd_str) {
    pid_t pid = -1;
    std::string sh = "/bin/sh";
    std::string flag = "-c";
    std::string cmd = cmd_str;
    char* argv[] = {sh.data(), flag.data(), cmd.data(), nullptr};
    const int spawn_rc = posix_spawn(&pid, "/bin/sh", nullptr, nullptr, argv, environ);
    if (spawn_rc != 0) return -1;
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

SingleRunMetrics run_champsim_once(const std::string& binary,
                                   const std::string& trace_path,
                                   const std::string& warmup,
                                   const std::string& sim_insts,
                                   const std::string& tmp_prefix,
                                   const std::string& residual_out_path,
                                   const std::string& env_prefix) {
    SingleRunMetrics m;
    const std::string json_path = tmp_prefix + ".json";
    const std::string log_path = tmp_prefix + ".log";
    std::error_code ec;
    std::filesystem::remove(json_path, ec);
    if (!residual_out_path.empty()) std::filesystem::remove(residual_out_path, ec);

    std::ostringstream cmd;
    cmd << "AGENTOPT_WARMUP_HINT=" << warmup << " ";
    if (!env_prefix.empty()) cmd << env_prefix << " ";
    if (!residual_out_path.empty()) {
        cmd << "AGENTOPT_RESIDUAL_OUT=" << residual_out_path << " ";
    }
    cmd << binary
        << " --warmup-instructions " << warmup
        << " --simulation-instructions " << sim_insts
        << " --json " << json_path
        << " " << trace_path
        << " > " << log_path << " 2>&1";

    const int rc = spawn_shell_command(cmd.str());
    if (rc != 0 || !std::filesystem::exists(json_path)) {
        m.err = "ChampSim exited with code " + std::to_string(rc) + " (see " + log_path + ")";
        return m;
    }

    const std::string j = slurp_file(json_path);
    const size_t roi_pos = j.find("\"roi\"");
    if (roi_pos == std::string::npos) {
        m.err = "Missing roi block in " + json_path;
        return m;
    }
    const std::string roi = j.substr(roi_pos);

    const bool ok_cyc = extract_after_key(roi, "\"cores\"", "cycles", m.cycles);
    const bool ok_ins = extract_after_key(roi, "\"cores\"", "instructions", m.instructions);
    if (!ok_cyc || !ok_ins || m.cycles <= 0.0) {
        m.err = "Failed to parse cycles/instructions from " + json_path;
        return m;
    }
    m.ipc = m.instructions / m.cycles;

    extract_after_key(roi, "\"cpu0_L1D\"", "prefetch issued", m.l1d_issued);
    extract_after_key(roi, "\"cpu0_L1D\"", "useful prefetch", m.l1d_useful);
    extract_after_key(roi, "\"cpu0_L1D\"", "useless prefetch", m.l1d_useless);
    extract_after_key(roi, "\"cpu0_L1D\"", "prefetch late", m.l1d_late);

    extract_after_key(roi, "\"cpu0_L2C\"", "prefetch issued", m.l2c_issued);
    extract_after_key(roi, "\"cpu0_L2C\"", "useful prefetch", m.l2c_useful);
    extract_after_key(roi, "\"cpu0_L2C\"", "useless prefetch", m.l2c_useless);
    extract_after_key(roi, "\"cpu0_L2C\"", "prefetch late", m.l2c_late);

    const size_t l2_pos = roi.find("\"cpu0_L2C\"");
    if (l2_pos != std::string::npos) {
        const std::string l2_sub = roi.substr(l2_pos);
        extract_after_key(l2_sub, "\"LOAD\"", "miss", m.l2c_load_miss);
    }
    const size_t llc_pos = roi.find("\"LLC\"");
    if (llc_pos != std::string::npos) {
        const std::string llc_sub = roi.substr(llc_pos);
        extract_after_key(llc_sub, "\"LOAD\"", "miss", m.llc_load_miss);
    }

    std::filesystem::remove(json_path, ec);
    std::filesystem::remove(log_path, ec);
    m.ok = true;
    return m;
}

class Dpc4TaskPlugin final : public TaskPlugin {
public:
    std::string name() const override { return "dpc4"; }
    bool higher_is_better() const override { return true; }
    AggregationMode aggregation_mode() const override { return AggregationMode::GeometricMean; }

    std::vector<Example> load_manifest(const std::string& manifest_path) const override {
        std::vector<Example> out;
        std::ifstream ifs(manifest_path);
        if (!ifs) throw std::runtime_error("Cannot open DPC4 split manifest: " + manifest_path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            auto cols = split_tab(line);
            if (cols.size() < 4 || cols[0] == "id") continue;
            Example ex;
            ex.id = cols[0];
            ex.family = cols[1];
            ex.split = parse_split(cols[2]);
            ex.uri = cols[3];
            if (cols.size() >= 5) ex.meta["remote_path"] = cols[4];
            if (cols.size() >= 6) ex.meta["size_bytes"] = cols[5];
            out.push_back(std::move(ex));
        }
        return out;
    }

    std::vector<ConstraintCheck> check_constraints(const CandidateSpec& cand) const override {
        std::vector<ConstraintCheck> checks;
        auto check_kb = [&](const std::string& key, const std::string& label, double limit_bytes) {
            ConstraintCheck c;
            c.name = label;
            c.limit = limit_bytes;
            auto it = cand.params.find(key);
            if (it == cand.params.end()) {
                c.actual = 0.0;
                c.passed = true;
                c.detail = "not specified (baseline/default)";
            } else {
                c.actual = std::stod(it->second);
                c.passed = (c.actual <= limit_bytes);
                c.detail = c.passed ? "within DPC4 hardware cap" : "EXCEEDS DPC4 hardware cap";
            }
            checks.push_back(std::move(c));
        };
        check_kb("storage_l1d_bytes", "L1D_storage_bytes", 32768.0);
        check_kb("storage_l2c_bytes", "L2C_storage_bytes", 131072.0);
        check_kb("storage_llc_bytes", "LLC_storage_bytes", 262144.0);

        ConstraintCheck bin_chk;
        bin_chk.name = "binary_exists";
        bin_chk.limit = 1.0;
        bin_chk.actual = std::filesystem::exists(cand.artifact_path) ? 1.0 : 0.0;
        bin_chk.passed = (bin_chk.actual >= 1.0);
        bin_chk.detail = cand.artifact_path;
        checks.push_back(std::move(bin_chk));
        return checks;
    }

    ExampleEvalResult evaluate_example(
        const CandidateSpec& cand,
        const Example& ex,
        const EvalConfig& cfg,
        std::vector<ResidualEvent>* out_residuals) const override {
        const auto t0 = std::chrono::steady_clock::now();
        ExampleEvalResult res;
        res.example_id = ex.id;
        res.family = ex.family;

        const std::string warmup = cfg.task_options.count("warmup") ? cfg.task_options.at("warmup") : "5000000";
        const std::string sim = cfg.task_options.count("sim") ? cfg.task_options.at("sim") : "15000000";
        const std::string tmp_dir = cfg.task_options.count("tmp_dir") ? cfg.task_options.at("tmp_dir") : "/tmp/agentopt_dpc4";
        std::filesystem::create_directories(tmp_dir);

        const std::string safe_id = [&]() {
            std::string s = cand.id + "_" + ex.id;
            for (char& c : s) {
                if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') c = '_';
            }
            return s;
        }();

        const std::string residual_path =
            (out_residuals != nullptr && cfg.collect_residuals)
                ? (tmp_dir + "/" + safe_id + "_residuals.jsonl")
                : "";

        std::string env_prefix;
        if (auto it = cand.params.find("env_knobs"); it != cand.params.end() && !it->second.empty()) {
            env_prefix += "AGENTOPT_KNOBS=" + it->second + " ";
        }
        if (auto it = cand.params.find("env_enable_mask"); it != cand.params.end() && !it->second.empty()) {
            env_prefix += "AGENTOPT_ENABLE_MASK=" + it->second + " ";
        }

        // Launch optional LimitBW (800 MTPS) concurrently with FullBW to halve straggler latency
        std::future<SingleRunMetrics> lim_future;
        bool has_limitbw = false;
        auto it_lim = cand.params.find("limitbw_binary");
        if (it_lim != cand.params.end() && !it_lim->second.empty() &&
            std::filesystem::exists(it_lim->second)) {
            has_limitbw = true;
            const std::string lim_bin = it_lim->second;
            const std::string lim_prefix = tmp_dir + "/" + safe_id + "_limitbw";
            lim_future = std::async(std::launch::async, [=]() {
                return run_champsim_once(lim_bin, ex.uri, warmup, sim, lim_prefix, "", env_prefix);
            });
        }

        // Primary FullBW evaluation
        const auto full = run_champsim_once(
            cand.artifact_path, ex.uri, warmup, sim, tmp_dir + "/" + safe_id + "_fullbw", residual_path, env_prefix);
        if (!full.ok) {
            if (has_limitbw) (void)lim_future.get();
            res.ok = false;
            res.error_message = full.err;
            return res;
        }

        double combined_ipc = full.ipc;
        res.metrics["fullbw_ipc"] = full.ipc;
        res.metrics["l2c_mpki"] = full.instructions > 0 ? (full.l2c_load_miss * 1000.0 / full.instructions) : 0.0;
        res.metrics["llc_mpki"] = full.instructions > 0 ? (full.llc_load_miss * 1000.0 / full.instructions) : 0.0;
        const double l2_tot = full.l2c_useful + full.l2c_useless;
        res.metrics["l2c_pf_accuracy"] = l2_tot > 0 ? (full.l2c_useful / l2_tot) : 0.0;
        res.metrics["l2c_pf_late_rate"] = full.l2c_useful > 0 ? (full.l2c_late / full.l2c_useful) : 0.0;
        const double l1_tot = full.l1d_useful + full.l1d_useless;
        res.metrics["l1d_pf_accuracy"] = l1_tot > 0 ? (full.l1d_useful / l1_tot) : 0.0;

        if (has_limitbw) {
            const auto lim = lim_future.get();
            if (!lim.ok) {
                res.ok = false;
                res.error_message = "LimitBW failed: " + lim.err;
                return res;
            }
            res.metrics["limitbw_ipc"] = lim.ipc;
            combined_ipc = std::sqrt(full.ipc * lim.ipc);
        }

        // Load structured residual events dumped by instrumented ChampSim prefetcher (if enabled).
        if (!residual_path.empty() && std::filesystem::exists(residual_path)) {
            std::ifstream rf(residual_path);
            std::string line;
            size_t loaded = 0;
            while (std::getline(rf, line) && loaded < cfg.max_residuals_per_example) {
                if (line.empty()) continue;
                ResidualEvent ev;
                ev.example_id = ex.id;
                ev.family = ex.family;
                if (!extract_json_string_field(line, "category", ev.category)) ev.category = "l2_miss_pc";
                extract_json_double_field(line, "impact", ev.impact_score);
                extract_json_string_field(line, "summary", ev.summary);
                extract_json_string_field(line, "current", ev.current_behavior);
                extract_json_string_field(line, "oracle", ev.oracle_signal);
                std::string pc_hex, dom_pattern;
                if (extract_json_string_field(line, "pc", pc_hex)) ev.features["pc"] = pc_hex;
                if (extract_json_string_field(line, "pattern", dom_pattern)) ev.features["pattern"] = dom_pattern;
                ev.features["fullbw_ipc"] = std::to_string(full.ipc);
                ev.features["l2c_mpki"] = std::to_string(res.metrics["l2c_mpki"]);
                if (res.metrics.count("limitbw_ipc")) {
                    ev.features["limitbw_ipc"] = std::to_string(res.metrics["limitbw_ipc"]);
                }
                out_residuals->push_back(std::move(ev));
                ++loaded;
            }
            std::error_code ec;
            std::filesystem::remove(residual_path, ec);
        } else if (out_residuals != nullptr && cfg.collect_residuals) {
            // Fallback trace-level residual when running uninstrumented baseline binaries
            ResidualEvent ev;
            ev.example_id = ex.id;
            ev.family = ex.family;
            ev.category = "trace_bottleneck";
            ev.impact_score = res.metrics["llc_mpki"];
            ev.summary = "Trace " + ex.id + " (" + ex.family + ") IPC=" + std::to_string(full.ipc) +
                         " L2_MPKI=" + std::to_string(res.metrics["l2c_mpki"]) +
                         " LLC_MPKI=" + std::to_string(res.metrics["llc_mpki"]);
            ev.current_behavior = "l2_acc=" + std::to_string(res.metrics["l2c_pf_accuracy"]) +
                                  " l2_late=" + std::to_string(res.metrics["l2c_pf_late_rate"]);
            ev.oracle_signal = "uninstrumented_run";
            out_residuals->push_back(std::move(ev));
        }

        const auto t1 = std::chrono::steady_clock::now();
        res.primary_score = combined_ipc;
        res.runtime_sec = std::chrono::duration<double>(t1 - t0).count();
        res.ok = true;
        return res;
    }
};

}  // namespace

void register_dpc4_task() {
    TaskRegistry::instance().register_task(
        "dpc4", []() { return std::make_unique<Dpc4TaskPlugin>(); });
}

}  // namespace agentopt
