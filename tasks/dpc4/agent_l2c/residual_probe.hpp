#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "types.hpp"

namespace agent_l2c_ns {

// Out-of-band diagnostic probe. ONLY enabled when AGENTOPT_RESIDUAL_OUT env var is set
// (strictly on train_mine). NEVER readable by any prefetcher specialist.
class ResidualProbe {
public:
    explicit ResidualProbe(std::string out_path) : out_path_(std::move(out_path)) {}

    void on_access(const AccessEvent& ev, uint64_t retired_insts, uint64_t warmup_hint) {
        if (retired_insts < warmup_hint) return;
        ++roi_accesses_;
        const size_t bw_q = std::min<size_t>(3, ev.dram_bw / 4);
        ++bw_accesses_[bw_q];
        if (!ev.cache_hit) ++bw_misses_[bw_q];

        // Update delayed page-level oracle for previous accesses on this 4KB page
        auto& pg = page_hist_[ev.page];
        pg.touched_mask |= (uint64_t{1} << (ev.page_offset & 63u));
        if (!ev.cache_hit) ++pg.misses;
        if (!pg.recent_offsets.empty()) {
            const uint32_t prev_off = pg.recent_offsets.back();
            const int32_t pd = static_cast<int32_t>(ev.page_offset) - static_cast<int32_t>(prev_off);
            if (pd != 0) {
                ++pg.page_delta_counts[pd];
                ++global_page_deltas_[pd];
                if (!ev.cache_hit) ++global_miss_page_deltas_[pd];
                ++total_intra_page_transitions_;
                if (!ev.cache_hit) ++total_intra_page_miss_transitions_;
                if (ev.ip == 0 && !ev.cache_hit) ++zero_pc_intra_page_misses_;
            }
            // Lookahead 2-4 within the same 4KB page
            for (size_t k = 0; k + 1 < pg.recent_offsets.size(); ++k) {
                const int32_t d2 = static_cast<int32_t>(ev.page_offset) - static_cast<int32_t>(pg.recent_offsets[k]);
                if (d2 != 0 && !ev.cache_hit) ++global_miss_page_lookahead_[d2];
            }
        }
        pg.recent_offsets.push_back(ev.page_offset);
        if (pg.recent_offsets.size() > 6) pg.recent_offsets.pop_front();
        if (page_hist_.size() > 16384) {
            for (const auto& [_, pst] : page_hist_) {
                if (pst.misses > 0) {
                    const uint32_t pop = static_cast<uint32_t>(__builtin_popcountll(pst.touched_mask));
                    page_density_sum_ += pop;
                    ++page_density_count_;
                }
            }
            page_hist_.clear();
        }

        auto& st = pc_stats_[ev.ip];
        ++st.accesses;
        if (!ev.cache_hit) ++st.misses;
        if (ev.useful_prefetch) ++st.useful_pf;

        // Delayed lookahead oracle: record true future deltas from the last 4 accesses of this PC
        for (size_t k = 0; k < st.recent_cls.size(); ++k) {
            const int64_t d = static_cast<int64_t>(ev.cl_addr) - static_cast<int64_t>(st.recent_cls[k]);
            if (d != 0) {
                if (k + 1 == st.recent_cls.size()) {
                    // Immediate next access by this PC
                    if ((ev.cl_addr >> 6) != (st.recent_cls[k] >> 6)) ++st.cross_page_transitions;
                    ++st.total_transitions;
                    if (d >= -128 && d <= 128) ++st.oracle_next_deltas[static_cast<int32_t>(d)];
                    else ++st.oracle_large_deltas;
                } else if (d >= -64 && d <= 64) {
                    ++st.oracle_lookahead_deltas[static_cast<int32_t>(d)];
                }
            }
        }
        if (st.last_cl != 0) {
            const int64_t d = static_cast<int64_t>(ev.cl_addr) - static_cast<int64_t>(st.last_cl);
            if (st.sample_deltas.size() < 16) st.sample_deltas.push_back(d);
            if (st.sample_offsets.size() < 16) st.sample_offsets.push_back(ev.page_offset);
            st.gap_sum += (ev.cycle - st.last_cycle);
            ++st.gap_count;
        }
        st.last_cl = ev.cl_addr;
        st.last_cycle = ev.cycle;
        st.last_bw_sum += ev.dram_bw;
        st.recent_cls.push_back(ev.cl_addr);
        if (st.recent_cls.size() > 4) st.recent_cls.pop_front();
    }

    void on_prefetch_issued(uint8_t spec_id, uint8_t bucket_id, uint8_t bw, uint64_t cl_addr, bool in_roi) {
        if (!in_roi) return;
        const uint32_t key = make_bkey(spec_id, bucket_id, bw >= 8 ? 1 : 0);
        ++bucket_stats_[key].issued;
        inflight_[cl_addr] = key;
        if (inflight_.size() > 32768) inflight_.clear();
    }

    void on_demand_outcome(uint64_t cl_addr, bool hit, bool useful_pf, bool in_roi) {
        if (!in_roi) return;
        auto it = inflight_.find(cl_addr);
        if (it == inflight_.end()) return;
        auto& bs = bucket_stats_[it->second];
        if (useful_pf || hit) ++bs.useful;
        else ++bs.late_or_missed;
        inflight_.erase(it);
    }

    void on_evict_unused(uint64_t cl_addr, bool in_roi) {
        if (!in_roi) return;
        auto it = inflight_.find(cl_addr);
        if (it == inflight_.end()) return;
        ++bucket_stats_[it->second].useless;
        inflight_.erase(it);
    }

    void flush(const std::vector<std::string>& spec_names) const {
        if (out_path_.empty()) return;
        std::ofstream ofs(out_path_);
        if (!ofs) return;

        // 1. Top uncovered L2 miss PCs (sorted by misses)
        struct PcRank { uint64_t pc; const PcStat* st; };
        std::vector<PcRank> pcs;
        pcs.reserve(pc_stats_.size());
        for (const auto& [pc, st] : pc_stats_) {
            if (st.misses >= 100) pcs.push_back({pc, &st});
        }
        std::sort(pcs.begin(), pcs.end(), [](const PcRank& a, const PcRank& b) {
            return a.st->misses > b.st->misses;
        });

        const size_t top_k = std::min<size_t>(16, pcs.size());
        for (size_t i = 0; i < top_k; ++i) {
            const uint64_t pc = pcs[i].pc;
            const auto& st = *pcs[i].st;
            const double miss_pct = roi_accesses_ > 0 ? (100.0 * st.misses / roi_accesses_) : 0.0;
            const double cross_pct = st.total_transitions > 0 ? (100.0 * st.cross_page_transitions / st.total_transitions) : 0.0;
            const double avg_bw = st.accesses > 0 ? (static_cast<double>(st.last_bw_sum) / st.accesses) : 0.0;
            const double avg_gap = st.gap_count > 0 ? (static_cast<double>(st.gap_sum) / st.gap_count) : 0.0;

            // Classify dominant pattern (never recommend physical cross-page prefetching at L2C!)
            auto top_deltas = top_n_map(st.oracle_next_deltas, 5);
            std::string pattern = "irregular_or_large";
            std::string category = "uncovered_pc_miss";
            if (pc == 0) {
                pattern = "anonymous_zero_pc_stream";
                category = "zero_pc_l2_miss";
            } else if (!top_deltas.empty() && st.total_transitions > 0) {
                const double top1_share = static_cast<double>(top_deltas[0].second) / st.total_transitions;
                if (top1_share > 0.60) pattern = "dominant_stride";
                else if (top_deltas.size() >= 2 &&
                         static_cast<double>(top_deltas[0].second + top_deltas[1].second) / st.total_transitions > 0.55)
                    pattern = "multi_delta_cycle";
                else pattern = "irregular_within_page";
            }

            std::ostringstream pc_hex;
            pc_hex << "0x" << std::hex << pc;

            std::ostringstream sum, cur, ora;
            sum << "PC=" << pc_hex.str() << " misses=" << st.misses
                << " (" << std::fixed << std::setprecision(2) << miss_pct << "% of L2 accesses)"
                << " acc=" << st.accesses << " useful_pf=" << st.useful_pf
                << " cross_page=" << std::setprecision(1) << cross_pct << "%"
                << " avg_bw=" << avg_bw << " avg_gap=" << avg_gap;

            cur << "sample_deltas=[";
            for (size_t j = 0; j < st.sample_deltas.size(); ++j) {
                if (j) cur << ",";
                cur << st.sample_deltas[j];
            }
            cur << "] sample_page_offsets=[";
            for (size_t j = 0; j < st.sample_offsets.size(); ++j) {
                if (j) cur << ",";
                cur << st.sample_offsets[j];
            }
            cur << "]";

            ora << "oracle_next_deltas={";
            for (size_t j = 0; j < top_deltas.size(); ++j) {
                if (j) ora << ",";
                ora << top_deltas[j].first << ":" << top_deltas[j].second;
            }
            ora << "} large_deltas=" << st.oracle_large_deltas;
            auto top_la = top_n_map(st.oracle_lookahead_deltas, 4);
            ora << " lookahead_2_4_deltas={";
            for (size_t j = 0; j < top_la.size(); ++j) {
                if (j) ora << ",";
                ora << top_la[j].first << ":" << top_la[j].second;
            }
            ora << "}";

            ofs << "{\"category\":\"" << category
                << "\",\"impact\":" << st.misses
                << ",\"pc\":\"" << pc_hex.str()
                << "\",\"pattern\":\"" << pattern
                << "\",\"summary\":\"" << esc(sum.str())
                << "\",\"current\":\"" << esc(cur.str())
                << "\",\"oracle\":\"" << esc(ora.str()) << "\"}\n";
        }

        // 2. Intra-4KB-page spatial & per-page delta oracle summary (crucial for L2C physical-page prefetching!)
        if (total_intra_page_miss_transitions_ >= 200) {
            uint64_t dsum = page_density_sum_;
            uint64_t dcnt = page_density_count_;
            for (const auto& [_, pst] : page_hist_) {
                if (pst.misses > 0) {
                    dsum += static_cast<uint64_t>(__builtin_popcountll(pst.touched_mask));
                    ++dcnt;
                }
            }
            const double avg_lines_per_page = dcnt > 0 ? (static_cast<double>(dsum) / dcnt) : 0.0;
            const double zero_pc_pct = 100.0 * static_cast<double>(zero_pc_intra_page_misses_) /
                                       static_cast<double>(total_intra_page_miss_transitions_);
            auto top_pd = top_n_map(global_miss_page_deltas_, 8);
            auto top_la = top_n_map(global_miss_page_lookahead_, 6);

            std::ostringstream sum, cur, ora;
            sum << "intra_4KB_page_misses=" << total_intra_page_miss_transitions_
                << " (zero_pc_share=" << std::fixed << std::setprecision(1) << zero_pc_pct << "%)"
                << " avg_unique_lines_per_missed_4KB_page=" << std::setprecision(1) << avg_lines_per_page << "/64"
                << " bw_miss_quartiles=[" << bw_misses_[0] << "," << bw_misses_[1] << ","
                << bw_misses_[2] << "," << bw_misses_[3] << "]";
            cur << "top_same_page_miss_deltas={";
            for (size_t j = 0; j < top_pd.size(); ++j) {
                if (j) cur << ",";
                cur << top_pd[j].first << ":" << top_pd[j].second;
            }
            cur << "}";
            ora << "same_page_lookahead_2_6_deltas={";
            for (size_t j = 0; j < top_la.size(); ++j) {
                if (j) ora << ",";
                ora << top_la[j].first << ":" << top_la[j].second;
            }
            ora << "}";

            ofs << "{\"category\":\"intra_page_spatial_miss\""
                << ",\"impact\":" << total_intra_page_miss_transitions_
                << ",\"pc\":\"page_oracle\""
                << ",\"pattern\":\"intra_4kb_page\""
                << ",\"summary\":\"" << esc(sum.str())
                << "\",\"current\":\"" << esc(cur.str())
                << "\",\"oracle\":\"" << esc(ora.str()) << "\"}\n";
        }

        // 3. Specialist useless / late pollution records
        for (const auto& [key, bs] : bucket_stats_) {
            if (bs.issued < 200) continue;
            const uint8_t sid = static_cast<uint8_t>((key >> 8) & 0xFF);
            const uint8_t bid = static_cast<uint8_t>((key >> 1) & 0x7F);
            const bool hi_bw = (key & 1u) != 0;
            const std::string sname = sid < spec_names.size() ? spec_names[sid] : ("spec_" + std::to_string(sid));
            const double tot = static_cast<double>(bs.useful + bs.useless + bs.late_or_missed);
            const double acc = tot > 0 ? (100.0 * bs.useful / tot) : 0.0;
            const double late_pct = (bs.useful + bs.late_or_missed) > 0
                                        ? (100.0 * bs.late_or_missed / (bs.useful + bs.late_or_missed))
                                        : 0.0;
            std::string cat = (bs.late_or_missed > bs.useless) ? "late_prefetch_bucket" : "useless_pollution_bucket";
            const uint64_t impact = std::max(bs.useless, bs.late_or_missed);
            if (impact < 100) continue;

            std::ostringstream sum, cur, ora;
            sum << "specialist=" << sname << " bucket=" << static_cast<int>(bid)
                << " bw=" << (hi_bw ? "HIGH" : "LOW")
                << " issued=" << bs.issued << " useful=" << bs.useful
                << " late=" << bs.late_or_missed << " useless=" << bs.useless
                << " acc=" << std::fixed << std::setprecision(1) << acc << "%";
            cur << "accuracy=" << std::setprecision(1) << acc << "% late_rate=" << late_pct << "%";
            ora << (cat == "late_prefetch_bucket"
                        ? "increase_lookahead_distance_or_issue_earlier"
                        : "raise_confidence_or_throttle_under_bw");

            ofs << "{\"category\":\"" << cat
                << "\",\"impact\":" << impact
                << ",\"pc\":\"specialist:" << sname << ":" << static_cast<int>(bid)
                << "\",\"pattern\":\"" << (hi_bw ? "high_bw" : "low_bw")
                << "\",\"summary\":\"" << esc(sum.str())
                << "\",\"current\":\"" << esc(cur.str())
                << "\",\"oracle\":\"" << esc(ora.str()) << "\"}\n";
        }
    }

private:
    struct PcStat {
        uint64_t accesses = 0;
        uint64_t misses = 0;
        uint64_t useful_pf = 0;
        uint64_t last_cl = 0;
        uint64_t last_cycle = 0;
        uint64_t last_bw_sum = 0;
        uint64_t gap_sum = 0;
        uint64_t gap_count = 0;
        uint64_t total_transitions = 0;
        uint64_t cross_page_transitions = 0;
        uint64_t oracle_large_deltas = 0;
        std::deque<uint64_t> recent_cls;
        std::vector<int64_t> sample_deltas;
        std::vector<uint32_t> sample_offsets;
        std::unordered_map<int32_t, uint64_t> oracle_next_deltas;
        std::unordered_map<int32_t, uint64_t> oracle_lookahead_deltas;
    };

    struct PageStat {
        uint64_t touched_mask = 0;
        uint64_t misses = 0;
        std::deque<uint32_t> recent_offsets;
        std::unordered_map<int32_t, uint64_t> page_delta_counts;
    };

    struct BucketStat {
        uint64_t issued = 0;
        uint64_t useful = 0;
        uint64_t late_or_missed = 0;
        uint64_t useless = 0;
    };

    static uint32_t make_bkey(uint8_t s, uint8_t b, uint8_t hi) {
        return (static_cast<uint32_t>(s) << 8) | (static_cast<uint32_t>(b & 0x7F) << 1) | (hi & 1u);
    }

    static std::vector<std::pair<int32_t, uint64_t>> top_n_map(
        const std::unordered_map<int32_t, uint64_t>& m, size_t n) {
        std::vector<std::pair<int32_t, uint64_t>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (v.size() > n) v.resize(n);
        return v;
    }

    static std::string esc(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            if (c == '"' || c == '\\') out.push_back('\\');
            out.push_back(c);
        }
        return out;
    }

    std::string out_path_;
    uint64_t roi_accesses_ = 0;
    uint64_t total_intra_page_transitions_ = 0;
    uint64_t total_intra_page_miss_transitions_ = 0;
    uint64_t zero_pc_intra_page_misses_ = 0;
    uint64_t page_density_sum_ = 0;
    uint64_t page_density_count_ = 0;
    std::array<uint64_t, 4> bw_accesses_{};
    std::array<uint64_t, 4> bw_misses_{};
    std::unordered_map<uint64_t, PcStat> pc_stats_;
    std::unordered_map<uint64_t, PageStat> page_hist_;
    std::unordered_map<int32_t, uint64_t> global_page_deltas_;
    std::unordered_map<int32_t, uint64_t> global_miss_page_deltas_;
    std::unordered_map<int32_t, uint64_t> global_miss_page_lookahead_;
    std::unordered_map<uint32_t, BucketStat> bucket_stats_;
    std::unordered_map<uint64_t, uint32_t> inflight_;
};

}  // namespace agent_l2c_ns
