#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "agentopt/runner.hpp"
#include "agentopt/task.hpp"

using namespace agentopt;

namespace {

void print_usage() {
    std::cerr
        << "Usage: agentopt_cli eval [options]\n"
        << "  --task <name>               Registered task plugin (e.g. dpc4)\n"
        << "  --manifest <path>           Split manifest file\n"
        << "  --split <split>             train_fit | train_mine | train_gate | held_out_test\n"
        << "  --candidate-id <id>         Unique candidate label\n"
        << "  --artifact <path>           Primary candidate binary/artifact\n"
        << "  --branch <name>             Git branch name\n"
        << "  --commit <hash>             Git commit hash\n"
        << "  --notes <text>              Short description of change\n"
        << "  --param <k=v>               Candidate param (repeatable, e.g. limitbw_binary=..., storage_l2c_bytes=...)\n"
        << "  --opt <k=v>                 Task eval option (repeatable, e.g. warmup=5000000, sim=15000000)\n"
        << "  --threads <N>               Worker threads (default 8)\n"
        << "  --baseline-score <val>      Optional baseline aggregate score for ratio reporting\n"
        << "  --decision <label>          Ledger label (BASELINE, ACCEPT, REJECT, MINE, EVAL)\n"
        << "  --ledger <path>             Append JSONL ledger path\n"
        << "  --scoreboard <path>         Append Markdown scoreboard path\n"
        << "  --dump-minibatches <dir>    Enable residual collection and export minibatches to dir\n"
        << "  --num-minibatches <N>       Number of minibatches to export (default 8)\n"
        << "  --events-per-batch <N>      Max events per minibatch (default 12)\n";
}

bool parse_kv(const std::string& arg, std::string& k, std::string& v) {
    const auto eq = arg.find('=');
    if (eq == std::string::npos) return false;
    k = arg.substr(0, eq);
    v = arg.substr(eq + 1);
    return !k.empty();
}

}  // namespace

int main(int argc, char** argv) {
    register_dpc4_task();
    if (argc < 2) {
        print_usage();
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "list-tasks") {
        for (const auto& t : TaskRegistry::instance().list_tasks()) std::cout << t << "\n";
        return 0;
    }
    if (cmd != "eval") {
        print_usage();
        return 1;
    }

    std::string task_name = "dpc4";
    std::string manifest_path;
    std::string split_str = "train_gate";
    CandidateSpec cand;
    cand.git_branch = "main";
    cand.git_commit = "unknown";
    EvalConfig cfg;
    cfg.threads = 8;
    std::string ledger_path;
    std::string scoreboard_path;
    std::string decision = "EVAL";
    std::optional<double> baseline_score;
    std::string dump_mb_dir;
    size_t num_mb = 8;
    size_t events_per_mb = 12;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--task") task_name = need_val();
        else if (a == "--manifest") manifest_path = need_val();
        else if (a == "--split") split_str = need_val();
        else if (a == "--candidate-id") cand.id = need_val();
        else if (a == "--artifact") cand.artifact_path = need_val();
        else if (a == "--branch") cand.git_branch = need_val();
        else if (a == "--commit") cand.git_commit = need_val();
        else if (a == "--notes") cand.notes = need_val();
        else if (a == "--threads") cfg.threads = std::stoi(need_val());
        else if (a == "--decision") decision = need_val();
        else if (a == "--ledger") ledger_path = need_val();
        else if (a == "--scoreboard") scoreboard_path = need_val();
        else if (a == "--baseline-score") baseline_score = std::stod(need_val());
        else if (a == "--dump-minibatches") {
            dump_mb_dir = need_val();
            cfg.collect_residuals = true;
        }
        else if (a == "--num-minibatches") num_mb = static_cast<size_t>(std::stoul(need_val()));
        else if (a == "--events-per-batch") events_per_mb = static_cast<size_t>(std::stoul(need_val()));
        else if (a == "--param") {
            std::string k, v;
            if (!parse_kv(need_val(), k, v)) return 2;
            cand.params[k] = v;
        } else if (a == "--opt") {
            std::string k, v;
            if (!parse_kv(need_val(), k, v)) return 2;
            cfg.task_options[k] = v;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return 2;
        }
    }

    cand.task_name = task_name;
    cfg.split = parse_split(split_str);

    try {
        auto task = TaskRegistry::instance().create(task_name);
        auto examples = task->load_manifest(manifest_path);
        EvalRunner runner;
        std::vector<ResidualEvent> residuals;
        auto summary = runner.evaluate_split(
            *task, cand, examples, cfg, cfg.collect_residuals ? &residuals : nullptr);

        if (!dump_mb_dir.empty()) {
            auto batches = EvalRunner::build_minibatches(residuals, num_mb, events_per_mb);
            EvalRunner::export_minibatches(batches, dump_mb_dir);
        }

        if (!ledger_path.empty() && !scoreboard_path.empty()) {
            EvalRunner::append_ledger_and_scoreboard(
                ledger_path, scoreboard_path, summary, decision, baseline_score);
        }

        std::cout << EvalRunner::summary_to_json(summary, decision, baseline_score) << "\n";
        return summary.all_constraints_passed() ? 0 : 3;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
