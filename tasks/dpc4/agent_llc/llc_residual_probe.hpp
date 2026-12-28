#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace agent_llc_ns {

// Strictly out-of-band LLC residual probe (only active on train_mine when
// AGENTOPT_LLC_RESIDUAL_OUT is set; NEVER read by any hardware prefetcher logic).
class LlcResidualProbe {
public:
    explicit LlcResidualProbe(std::string out_path) : out_path_(std::move(out_path)) {}

    void on_access(uint64_t raw_addr, uint64_t ip, uint8_t cache_hit,
                   bool useful_prefetch, uint8_t dram_bw, bool is_pf, bool in_roi) {
        if (!in_roi || is_pf) return;
        ++total_accesses_;
        const uint64_t cl = raw_addr >> 6;
        const uint64_t page = raw_addr >> 12;
        const uint32_t off = static_cast<uint32_t>(cl & 63u);

        if (!cache_hit) {
            ++total_misses_;
            ++bw_miss_quartiles_[std::min<size_t>(3u, dram_bw >> 2)];
            auto& ps = page_stats_[page];
            if (ps.count > 0) {
                const int d = static_cast<int>(off) - static_cast<int>(ps.last_off);
                if (d != 0 && d >= -63 && d <= 63) {
                    ++same_page_deltas_[d];
                    ++intra_page_misses_;
                }
            }
            ps.last_off = off;
            ps.seen_mask |= (1ULL << off);
            ++ps.count;
            if (ip == 0) ++zero_pc_misses_;

            auto& pc = pc_stats_[ip];
            ++pc.misses;
            pc.bw_sum += dram_bw;
            if (pc.has_last) {
                if (pc.last_page == page) {
                    const int d = static_cast<int>(off) - static_cast<int>(pc.last_off);
                    if (d != 0) ++pc.same_page_deltas[d];
                } else {
                    ++pc.cross_page;
                }
            }
            pc.last_page = page;
            pc.last_off = off;
            pc.has_last = true;
        } else if (useful_prefetch) {
            ++useful_pf_hits_;
        }
    }

    void flush() const {
        if (out_path_.empty()) return;
        std::ofstream ofs(out_path_);
        if (!ofs) return;

        // 1. Page-level intra-4KB-page LLC miss summary
        if (intra_page_misses_ > 0) {
            std::vector<std::pair<int, uint64_t>> top_d(same_page_deltas_.begin(), same_page_deltas_.end());
            std::sort(top_d.begin(), top_d.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            std::string dstr = "{";
            for (size_t i = 0; i < std::min<size_t>(8, top_d.size()); ++i) {
                if (i) dstr += ",";
                dstr += std::to_string(top_d[i].first) + ":" + std::to_string(top_d[i].second);
            }
            dstr += "}";
            double avg_lines = 0.0;
            for (const auto& [pg, st] : page_stats_) {
                avg_lines += static_cast<double>(__builtin_popcountll(st.seen_mask));
            }
            if (!page_stats_.empty()) avg_lines /= static_cast<double>(page_stats_.size());
            const double zshare = 100.0 * static_cast<double>(zero_pc_misses_) /
                                  static_cast<double>(std::max<uint64_t>(1, total_misses_));
            ofs << "{\"category\":\"llc_intra_page_miss\",\"impact\":" << intra_page_misses_
                << ",\"summary\":\"llc_intra_4KB_misses=" << intra_page_misses_
                << " total_llc_misses=" << total_misses_
                << " zero_pc_share=" << zshare << "% avg_lines_per_page=" << avg_lines
                << "/64 bw_quartiles=[" << bw_miss_quartiles_[0] << "," << bw_miss_quartiles_[1]
                << "," << bw_miss_quartiles_[2] << "," << bw_miss_quartiles_[3] << "]\""
                << ",\"current_behavior\":\"top_same_page_llc_miss_deltas=" << dstr << "\""
                << ",\"oracle_signal\":\"llc_spatial_or_region_prefetch_within_4kb_page\""
                << ",\"pattern\":\"llc_intra_4kb_page\"}\n";
        }

        // 2. Top uncovered LLC miss PCs
        std::vector<std::pair<uint64_t, const PcStat*>> pcs;
        for (const auto& [ip, st] : pc_stats_) {
            if (st.misses >= 100) pcs.push_back({ip, &st});
        }
        std::sort(pcs.begin(), pcs.end(),
                  [](const auto& a, const auto& b) { return a.second->misses > b.second->misses; });
        for (size_t i = 0; i < std::min<size_t>(6, pcs.size()); ++i) {
            const uint64_t ip = pcs[i].first;
            const auto& st = *pcs[i].second;
            std::vector<std::pair<int, uint64_t>> ds(st.same_page_deltas.begin(), st.same_page_deltas.end());
            std::sort(ds.begin(), ds.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            std::string dstr = "{";
            for (size_t j = 0; j < std::min<size_t>(6, ds.size()); ++j) {
                if (j) dstr += ",";
                dstr += std::to_string(ds[j].first) + ":" + std::to_string(ds[j].second);
            }
            dstr += "}";
            const double avg_bw = static_cast<double>(st.bw_sum) / static_cast<double>(std::max<uint64_t>(1, st.misses));
            const double cp_pct = 100.0 * static_cast<double>(st.cross_page) / static_cast<double>(std::max<uint64_t>(1, st.misses));
            ofs << "{\"category\":\"" << (ip == 0 ? "llc_zero_pc_miss" : "llc_uncovered_pc_miss")
                << "\",\"impact\":" << st.misses
                << ",\"summary\":\"PC=0x" << std::hex << ip << std::dec
                << " llc_misses=" << st.misses << " cross_page=" << cp_pct
                << "% avg_dram_bw=" << avg_bw << "\""
                << ",\"current_behavior\":\"same_page_deltas=" << dstr << "\""
                << ",\"oracle_signal\":\"bw_gated_llc_spatial_or_next_line_prefetch\""
                << ",\"pattern\":\"" << (ip == 0 ? "llc_zero_pc" : "llc_pc_miss") << "\"}\n";
        }
    }

private:
    struct PageStat {
        uint64_t seen_mask = 0;
        uint32_t last_off = 0;
        uint32_t count = 0;
    };
    struct PcStat {
        uint64_t misses = 0;
        uint64_t cross_page = 0;
        uint64_t bw_sum = 0;
        uint64_t last_page = 0;
        uint32_t last_off = 0;
        bool has_last = false;
        std::unordered_map<int, uint64_t> same_page_deltas;
    };

    std::string out_path_;
    uint64_t total_accesses_ = 0;
    uint64_t total_misses_ = 0;
    uint64_t intra_page_misses_ = 0;
    uint64_t zero_pc_misses_ = 0;
    uint64_t useful_pf_hits_ = 0;
    uint64_t bw_miss_quartiles_[4]{0, 0, 0, 0};
    std::unordered_map<uint64_t, PageStat> page_stats_;
    std::unordered_map<int, uint64_t> same_page_deltas_;
    std::unordered_map<uint64_t, PcStat> pc_stats_;
};

}  // namespace agent_llc_ns
