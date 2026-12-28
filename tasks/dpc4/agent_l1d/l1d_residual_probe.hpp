#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace agent_l1d_ns {

// Strictly out-of-band L1D virtual-address residual probe (only active on train_mine
// when AGENTOPT_L1D_RESIDUAL_OUT is set; NEVER read by any hardware prefetcher logic).
// Captures cross-4KB-page virtual strides & page-boundary stalls that intra-page Berti misses!
class L1dResidualProbe {
public:
    explicit L1dResidualProbe(std::string out_path) : out_path_(std::move(out_path)) {}

    void on_access(uint64_t raw_vaddr, uint64_t ip, uint8_t cache_hit,
                   bool useful_prefetch, uint8_t dram_bw, bool is_pf, bool in_roi) {
        if (!in_roi || is_pf) return;
        ++total_accesses_;
        const uint64_t vcl = raw_vaddr >> 6;
        const uint64_t vpage = raw_vaddr >> 12;
        const uint32_t voff = static_cast<uint32_t>(vcl & 63u);

        auto& pc = pc_stats_[ip];
        ++pc.accesses;
        if (!cache_hit) {
            ++total_misses_;
            ++pc.misses;
            pc.bw_sum += dram_bw;
            if (voff <= 3u || voff >= 60u) {
                ++page_edge_misses_;
                ++pc.page_edge_misses;
            }
        } else if (useful_prefetch) {
            ++pc.useful_pf;
        }

        if (pc.has_last) {
            const int64_t dcl = static_cast<int64_t>(vcl) - static_cast<int64_t>(pc.last_vcl);
            const int64_t dpg = static_cast<int64_t>(vpage) - static_cast<int64_t>(pc.last_vpage);
            if (dpg != 0) {
                ++pc.cross_page;
                if (!cache_hit) {
                    ++cross_page_misses_;
                    ++pc.cross_page_misses;
                    if (dpg >= -8 && dpg <= 8) {
                        ++cross_page_page_deltas_[static_cast<int>(dpg)];
                        ++pc.cross_page_deltas[static_cast<int>(dpg)];
                    }
                    if (dcl >= -128 && dcl <= 128 && dcl != 0) {
                        ++cross_page_cl_deltas_[static_cast<int>(dcl)];
                        ++pc.cl_deltas[static_cast<int>(dcl)];
                    }
                }
            } else if (!cache_hit && dcl != 0 && dcl >= -63 && dcl <= 63) {
                ++pc.cl_deltas[static_cast<int>(dcl)];
            }
        }
        pc.last_vcl = vcl;
        pc.last_vpage = vpage;
        pc.has_last = true;
    }

    void flush() const {
        if (out_path_.empty()) return;
        std::ofstream ofs(out_path_);
        if (!ofs) return;

        auto fmt_top = [](const std::unordered_map<int, uint64_t>& m, size_t k) {
            std::vector<std::pair<int, uint64_t>> v(m.begin(), m.end());
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            std::string s = "{";
            for (size_t i = 0; i < std::min(k, v.size()); ++i) {
                if (i) s += ",";
                s += std::to_string(v[i].first) + ":" + std::to_string(v[i].second);
            }
            s += "}";
            return s;
        };

        // 1. Global virtual cross-4KB-page & page-boundary L1D miss summary
        if (cross_page_misses_ > 0 || page_edge_misses_ > 0) {
            ofs << "{\"category\":\"l1d_cross_page_virtual_miss\",\"impact\":" << (cross_page_misses_ + page_edge_misses_)
                << ",\"summary\":\"l1d_total_misses=" << total_misses_
                << " cross_page_misses=" << cross_page_misses_
                << " page_edge_misses(off<=3|>=60)=" << page_edge_misses_ << "\""
                << ",\"current_behavior\":\"cross_page_vpage_deltas=" << fmt_top(cross_page_page_deltas_, 8)
                << " cross_page_cl_deltas=" << fmt_top(cross_page_cl_deltas_, 8) << "\""
                << ",\"oracle_signal\":\"l1d_virtual_cross_page_stream_or_next_page_prefetch\""
                << ",\"pattern\":\"l1d_virtual_cross_page\"}\n";
        }

        // 2. Top uncovered L1D miss PCs (especially cross-page virtual striders)
        std::vector<std::pair<uint64_t, const PcStat*>> pcs;
        for (const auto& [ip, st] : pc_stats_) {
            if (st.misses >= 200) pcs.push_back({ip, &st});
        }
        std::sort(pcs.begin(), pcs.end(),
                  [](const auto& a, const auto& b) { return a.second->misses > b.second->misses; });
        for (size_t i = 0; i < std::min<size_t>(8, pcs.size()); ++i) {
            const uint64_t ip = pcs[i].first;
            const auto& st = *pcs[i].second;
            const double cp_pct = 100.0 * static_cast<double>(st.cross_page_misses) /
                                  static_cast<double>(std::max<uint64_t>(1, st.misses));
            const double edge_pct = 100.0 * static_cast<double>(st.page_edge_misses) /
                                    static_cast<double>(std::max<uint64_t>(1, st.misses));
            const double avg_bw = static_cast<double>(st.bw_sum) /
                                  static_cast<double>(std::max<uint64_t>(1, st.misses));
            ofs << "{\"category\":\"l1d_uncovered_pc_miss\",\"impact\":" << st.misses
                << ",\"summary\":\"PC=0x" << std::hex << ip << std::dec
                << " l1d_misses=" << st.misses << " acc=" << st.accesses
                << " useful_pf=" << st.useful_pf
                << " cross_page_miss_pct=" << cp_pct << "% page_edge_pct=" << edge_pct
                << "% avg_dram_bw=" << avg_bw << "\""
                << ",\"current_behavior\":\"virtual_cl_deltas=" << fmt_top(st.cl_deltas, 8)
                << " vpage_deltas=" << fmt_top(st.cross_page_deltas, 6) << "\""
                << ",\"oracle_signal\":\"l1d_virtual_stride_or_cross_page_berti\""
                << ",\"pattern\":\"" << (cp_pct > 25.0 ? "l1d_cross_page_stride" : "l1d_intra_page_miss") << "\"}\n";
        }
    }

private:
    struct PcStat {
        uint64_t accesses = 0;
        uint64_t misses = 0;
        uint64_t useful_pf = 0;
        uint64_t cross_page = 0;
        uint64_t cross_page_misses = 0;
        uint64_t page_edge_misses = 0;
        uint64_t bw_sum = 0;
        uint64_t last_vcl = 0;
        uint64_t last_vpage = 0;
        bool has_last = false;
        std::unordered_map<int, uint64_t> cl_deltas;
        std::unordered_map<int, uint64_t> cross_page_deltas;
    };

    std::string out_path_;
    uint64_t total_accesses_ = 0;
    uint64_t total_misses_ = 0;
    uint64_t cross_page_misses_ = 0;
    uint64_t page_edge_misses_ = 0;
    std::unordered_map<int, uint64_t> cross_page_page_deltas_;
    std::unordered_map<int, uint64_t> cross_page_cl_deltas_;
    std::unordered_map<uint64_t, PcStat> pc_stats_;
};

}  // namespace agent_l1d_ns
