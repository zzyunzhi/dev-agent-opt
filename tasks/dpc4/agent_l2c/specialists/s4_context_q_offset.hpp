#ifndef AGENT_L2C_S4_CONTEXT_Q_OFFSET_HPP
#define AGENT_L2C_S4_CONTEXT_Q_OFFSET_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "../types.hpp"

namespace agent_l2c_ns {

namespace detail {
inline constexpr std::array<int8_t, 128> make_delta_to_act(const std::array<int8_t, 16>& actions) {
    std::array<int8_t, 128> lut{};
    for (size_t i = 0; i < 128; ++i) lut[i] = -1;
    for (size_t a = 1; a < 16; ++a) {
        const int idx = static_cast<int>(actions[a]) + 64;
        if (idx >= 0 && idx < 128) {
            lut[static_cast<size_t>(idx)] = static_cast<int8_t>(a);
        }
    }
    return lut;
}
}  // namespace detail

// Spec ID = 4 in CreditTracker.
// Multi-Feature Contextual Intra-Page Lookahead Offset Q-Specialist (22,544 bytes).
// Pythia-style tile-coded CMAC Q-table with PC-independent zero-PC tiles, direct intra-4KB-page
// lookahead offsets (+1..+16 / -1..-8), explicit NO_PREFETCH action, passive timely lookahead
// bootstrap (zero random exploration waste), and O(1) set-associative on-policy evaluation table.
class ContextQOffsetSpecialist {
public:
    static constexpr const char* NAME = "context_q_offset";
    static constexpr uint8_t SPEC_ID = 4;

    static constexpr size_t NUM_ACTIONS = 16;
    static constexpr size_t Q0_ROWS = 512;
    static constexpr size_t Q1_ROWS = 256;
    static constexpr size_t Q2_ROWS = 256;

    static constexpr size_t PAGE_SETS = 32;
    static constexpr size_t PAGE_WAYS = 4;
    static constexpr size_t EQ_SETS = 32;
    static constexpr size_t EQ_WAYS = 4;

    // Action 0 is explicit NO_PREFETCH; actions 1..15 are direct intra-4KB-page offsets.
    static constexpr std::array<int8_t, NUM_ACTIONS> ACTIONS = {
        0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, -1, -2, -3, -4, -8
    };

    // Constant ROM lookup: signed delta + 64 -> action index 1..15 (or -1 if unmapped).
    static constexpr std::array<int8_t, 128> DELTA_TO_ACT = detail::make_delta_to_act(ACTIONS);

    struct PageCtx {
        uint32_t page_tag = 0;    // 4 B: hashed ev.page
        uint32_t last_cycle = 0;  // 4 B: cycle of latest access on page
        uint32_t hist_trig[3]{};  // 12 B: [31]=valid, [30:25]=off(6b), [24:17]=t2(8b), [16:9]=t1(8b), [8:0]=t0(9b)
        uint16_t hist_dt[3]{};    // 6 B: elapsed cycles from hist_trig[k] to last_cycle (clamped 65535)
        int8_t deltas[3]{};       // 3 B: most recent 3 signed intra-page deltas
        uint8_t last_off = 0;     // 1 B: 0..63
        uint8_t access_cnt = 0;   // 1 B: [5:0]=count capped 63 (density tier = cnt>>4), [7]=valid, [6]=flag
        uint8_t lru_age = 0;      // 1 B: 0..3 exact LRU age
    };
    static_assert(sizeof(PageCtx) == 32, "PageCtx must be exactly 32 bytes");

    struct EqEntry {
        uint32_t pred_cl_tag = 0;  // 4 B: hash32(pf_cl)
        uint32_t issue_cycle = 0;  // 4 B: cycle when issued
        uint16_t t0_idx = 0;       // 2 B: 0..511
        uint16_t page_tag16 = 0;   // 2 B: low 16 bits of hash(pf_cl>>6)
        uint8_t t1_idx = 0;        // 1 B: 0..255
        uint8_t t2_idx = 0;        // 1 B: 0..255
        uint8_t action = 0;        // 1 B: 1..15
        uint8_t flags = 0;         // 1 B: [0]=valid, [1]=filled, [2]=bw_hi, [3]=demanded, [7:4]=lru_nibble
    };
    static_assert(sizeof(EqEntry) == 16, "EqEntry must be exactly 16 bytes");

    // Transient per-access arbitration metadata (stack-local in caller, not persistent SRAM).
    struct ProposalMeta {
        uint16_t t0_idx = 0;
        uint8_t t1_idx = 0;
        uint8_t t2_idx = 0;
        uint8_t action = 0;
        bool valid = false;
    };

    struct OperateResult {
        uint8_t emitted = 0;
        uint8_t hi_conf_emitted = 0;
        uint8_t hi_far_emitted = 0;
        uint8_t ultra_conf_emitted = 0;
        bool veto_next_line = false;
    };

    static constexpr size_t STORAGE_BYTES =
        Q0_ROWS * NUM_ACTIONS * sizeof(int8_t) +    //  8,192 B
        Q1_ROWS * NUM_ACTIONS * sizeof(int8_t) +    //  4,096 B
        Q2_ROWS * NUM_ACTIONS * sizeof(int8_t) +    //  4,096 B
        PAGE_SETS * PAGE_WAYS * sizeof(PageCtx) +   //  4,096 B
        EQ_SETS * EQ_WAYS * sizeof(EqEntry) +       //  2,048 B
        4 * sizeof(uint32_t);                       //     16 B
    static_assert(STORAGE_BYTES == 22544,
                  "ContextQOffsetSpecialist STORAGE_BYTES must be exactly 22,544 bytes");

    ContextQOffsetSpecialist() { reset(); }

    void reset() {
        for (auto& row : q0_) row.fill(0);
        for (auto& row : q1_) row.fill(0);
        for (auto& row : q2_) row.fill(0);
        for (auto& set : page_ctx_) {
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                set[w] = PageCtx{};
                set[w].lru_age = static_cast<uint8_t>(w);
            }
        }
        for (auto& set : eq_) {
            for (size_t w = 0; w < EQ_WAYS; ++w) {
                set[w] = EqEntry{};
                set[w].flags = static_cast<uint8_t>(w << 4);
            }
        }
        lru_clock_ = 0;
        eq_clock_ = 0;
        avg_fill_lat_ = 120;
        step_ctr_ = 0;
    }

    // O(1) demand evaluation: reward timely (+8/tile) vs late (+3/tile) hits in eq_.
    void on_demand(uint64_t cl_addr, uint64_t now_cycle, uint32_t avg_fill_lat,
                   bool cache_hit = false, bool useful_prefetch = false) {
        avg_fill_lat_ = std::max<uint32_t>(avg_fill_lat, 20u);
        if (cl_addr == 0) return;

        const uint64_t h = hash64(cl_addr);
        const size_t set_idx = static_cast<size_t>(h & (EQ_SETS - 1u));
        const uint32_t cl_tag = static_cast<uint32_t>(h >> 5);
        const uint16_t ptag16 = static_cast<uint16_t>(hash64(cl_addr >> 6) & 0xFFFFu);

        auto& set = eq_[set_idx];
        for (size_t w = 0; w < EQ_WAYS; ++w) {
            auto& e = set[w];
            if ((e.flags & FLAG_VALID) != 0u &&
                (e.flags & FLAG_DEMANDED) == 0u &&
                e.pred_cl_tag == cl_tag &&
                e.page_tag16 == ptag16) {
                e.flags |= FLAG_DEMANDED;
                const bool filled = (e.flags & FLAG_FILLED) != 0u;
                // Ignore redundant prefetch for a line already resident in L2 before fill
                if (!filled && cache_hit && !useful_prefetch) {
                    break;
                }
                const uint32_t elapsed = static_cast<uint32_t>(now_cycle) - e.issue_cycle;
                const bool timely = filled || (elapsed >= (avg_fill_lat_ >> 1));
                const int8_t r = timely ? 8 : 3;
                sat_add(q0_[e.t0_idx][e.action], r);
                sat_add(q1_[e.t1_idx][e.action], r);
                sat_add(q2_[e.t2_idx][e.action], r);
                if (timely) {
                    sat_add(q0_[e.t0_idx][0], -1);
                    sat_add(q1_[e.t1_idx][0], -1);
                    sat_add(q2_[e.t2_idx][0], -1);
                }
                break;
            }
        }
    }

    // O(1) L2 prefetch fill notification: mark eq_ entry as filled (timely if demanded later).
    void on_fill(uint64_t fill_cl) {
        if (fill_cl == 0) return;
        const uint64_t h = hash64(fill_cl);
        const size_t set_idx = static_cast<size_t>(h & (EQ_SETS - 1u));
        const uint32_t cl_tag = static_cast<uint32_t>(h >> 5);
        const uint16_t ptag16 = static_cast<uint16_t>(hash64(fill_cl >> 6) & 0xFFFFu);

        auto& set = eq_[set_idx];
        for (size_t w = 0; w < EQ_WAYS; ++w) {
            auto& e = set[w];
            if ((e.flags & FLAG_VALID) != 0u &&
                (e.flags & FLAG_DEMANDED) == 0u &&
                e.pred_cl_tag == cl_tag &&
                e.page_tag16 == ptag16) {
                e.flags |= FLAG_FILLED;
                break;
            }
        }
    }

    // O(1) L2 eviction notification: penalize filled-but-undemanded prefetches immediately.
    void on_evict(uint64_t evicted_cl) {
        if (evicted_cl == 0) return;
        const uint64_t h = hash64(evicted_cl);
        const size_t set_idx = static_cast<size_t>(h & (EQ_SETS - 1u));
        const uint32_t cl_tag = static_cast<uint32_t>(h >> 5);
        const uint16_t ptag16 = static_cast<uint16_t>(hash64(evicted_cl >> 6) & 0xFFFFu);

        auto& set = eq_[set_idx];
        for (size_t w = 0; w < EQ_WAYS; ++w) {
            auto& e = set[w];
            if ((e.flags & FLAG_VALID) != 0u &&
                (e.flags & FLAG_FILLED) != 0u &&
                (e.flags & FLAG_DEMANDED) == 0u &&
                e.pred_cl_tag == cl_tag &&
                e.page_tag16 == ptag16) {
                apply_useless_penalty(e);
                e.flags &= static_cast<uint8_t>(~FLAG_VALID);
                break;
            }
        }
    }

    // Called ONLY when issue_step actually issues a prefetch matching an s4 proposal.
    void record_issued(uint64_t pf_cl, uint16_t t0, uint8_t t1, uint8_t t2,
                       uint8_t action, uint64_t now_cycle, bool bw_hi) {
        if (pf_cl == 0 || action == 0u || action >= NUM_ACTIONS) return;
        ++eq_clock_;

        const uint64_t h = hash64(pf_cl);
        const size_t set_idx = static_cast<size_t>(h & (EQ_SETS - 1u));
        const uint32_t cl_tag = static_cast<uint32_t>(h >> 5);
        const uint16_t ptag16 = static_cast<uint16_t>(hash64(pf_cl >> 6) & 0xFFFFu);

        auto& set = eq_[set_idx];
        size_t vic = EQ_WAYS;
        // 1. Check if this exact line is already present in set
        for (size_t w = 0; w < EQ_WAYS; ++w) {
            if ((set[w].flags & FLAG_VALID) != 0u &&
                set[w].pred_cl_tag == cl_tag &&
                set[w].page_tag16 == ptag16) {
                if ((set[w].flags & FLAG_DEMANDED) == 0u) {
                    touch_eq_lru(set, w);
                    return;
                }
                vic = w;
                break;
            }
        }

        // 2. Prefer invalid slot, then already-demanded slot, then LRU active slot
        if (vic == EQ_WAYS) {
            for (size_t w = 0; w < EQ_WAYS; ++w) {
                if ((set[w].flags & FLAG_VALID) == 0u) {
                    vic = w;
                    break;
                }
            }
        }
        if (vic == EQ_WAYS) {
            uint8_t best_age = 0;
            for (size_t w = 0; w < EQ_WAYS; ++w) {
                if ((set[w].flags & FLAG_DEMANDED) != 0u) {
                    const uint8_t age = eq_lru(set[w].flags);
                    if (vic == EQ_WAYS || age >= best_age) {
                        best_age = age;
                        vic = w;
                    }
                }
            }
        }
        if (vic == EQ_WAYS) {
            uint8_t best_age = 0;
            vic = 0;
            for (size_t w = 0; w < EQ_WAYS; ++w) {
                const uint8_t age = eq_lru(set[w].flags);
                if (age >= best_age) {
                    best_age = age;
                    vic = w;
                }
            }
            // Penalize unevicted-undemanded victim if it had time to be used (catches FillLLC too)
            const auto& old_e = set[vic];
            if ((old_e.flags & FLAG_VALID) != 0u && (old_e.flags & FLAG_DEMANDED) == 0u) {
                const uint32_t age_cycles = static_cast<uint32_t>(now_cycle) - old_e.issue_cycle;
                if ((old_e.flags & FLAG_FILLED) != 0u || age_cycles >= avg_fill_lat_) {
                    apply_useless_penalty(old_e);
                }
            }
        }

        const uint8_t saved_lru = eq_lru(set[vic].flags);
        set[vic].pred_cl_tag = cl_tag;
        set[vic].issue_cycle = static_cast<uint32_t>(now_cycle);
        set[vic].t0_idx = static_cast<uint16_t>(t0 & (Q0_ROWS - 1u));
        set[vic].page_tag16 = ptag16;
        set[vic].t1_idx = t1;
        set[vic].t2_idx = t2;
        set[vic].action = action;
        set[vic].flags = static_cast<uint8_t>(
            FLAG_VALID | (bw_hi ? FLAG_BW_HI : 0u) | ((saved_lru & 0x03u) << 4));
        touch_eq_lru(set, vic);
    }

    // O(1) PageCtx lookup/update, passive timely lookahead bootstrap, and multi-offset emission.
    OperateResult operate(const AccessEvent& ev, uint8_t bw_pressure, bool bw_hi,
                          ProposalList& out,
                          std::array<ProposalMeta, MAX_PROPOSALS>& out_meta) {
        OperateResult res{};
        ++step_ctr_;

        const uint64_t page = ev.page;
        const uint8_t off = static_cast<uint8_t>(ev.page_offset & 63u);
        const uint64_t ph = hash64(page);
        const size_t set_idx = static_cast<size_t>(ph & (PAGE_SETS - 1u));
        const uint32_t ptag = static_cast<uint32_t>(ph >> 5);

        auto& set = page_ctx_[set_idx];
        size_t hit_way = PAGE_WAYS;
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if ((set[w].access_cnt & 0x80u) != 0u && set[w].page_tag == ptag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way == PAGE_WAYS) {
            ++lru_clock_;
            size_t vic = 0;
            uint8_t max_age = 0;
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                if ((set[w].access_cnt & 0x80u) == 0u) {
                    vic = w;
                    break;
                }
                if (set[w].lru_age >= max_age) {
                    max_age = set[w].lru_age;
                    vic = w;
                }
            }
            const uint8_t saved_lru = set[vic].lru_age;
            set[vic] = PageCtx{};
            set[vic].page_tag = ptag;
            set[vic].last_cycle = static_cast<uint32_t>(ev.cycle);
            set[vic].last_off = off;
            set[vic].access_cnt = static_cast<uint8_t>(0x80u | 1u);
            set[vic].lru_age = saved_lru;
            touch_page_lru(set, vic);
            hit_way = vic;
        } else {
            auto& ctx = set[hit_way];
            touch_page_lru(set, hit_way);

            // Repeated access to same cache line: do not corrupt delta history or spam prefetches
            if (off == ctx.last_off) {
                return res;
            }

            const int cur_d = static_cast<int>(off) - static_cast<int>(ctx.last_off);
            const uint32_t raw_dt = static_cast<uint32_t>(ev.cycle) - ctx.last_cycle;
            const uint32_t dt = std::clamp<uint32_t>(raw_dt, 1u, 65535u);

            if (raw_dt > 16384u) {
                // Huge idle gap since last access on this page: start fresh pass without
                // training spurious wraparound deltas or rewarding NO_PREFETCH on stale state.
                ctx.hist_trig[0] = ctx.hist_trig[1] = ctx.hist_trig[2] = 0;
                ctx.hist_dt[0] = ctx.hist_dt[1] = ctx.hist_dt[2] = 0;
                ctx.deltas[0] = ctx.deltas[1] = ctx.deltas[2] = 0;
                ctx.last_off = off;
                ctx.last_cycle = static_cast<uint32_t>(ev.cycle);
                ctx.access_cnt = static_cast<uint8_t>(0x80u | 1u);
            } else {
                // Passive Timely Lookahead Bootstrap (zero random exploration pollution)
                for (size_t k = 0; k < 3; ++k) {
                    const uint32_t trig = ctx.hist_trig[k];
                    if ((trig & 0x80000000u) == 0u) continue;

                    const uint32_t ndt = static_cast<uint32_t>(ctx.hist_dt[k]) + dt;
                    ctx.hist_dt[k] = static_cast<uint16_t>(std::min<uint32_t>(ndt, 65535u));
                    if (ctx.hist_dt[k] > 16384u) continue;

                    const int hist_off = static_cast<int>((trig >> 25) & 0x3Fu);
                    const uint8_t ht2 = static_cast<uint8_t>((trig >> 17) & 0xFFu);
                    const uint8_t ht1 = static_cast<uint8_t>((trig >> 9) & 0xFFu);
                    const uint16_t ht0 = static_cast<uint16_t>(trig & 0x1FFu);

                    const int la_d = static_cast<int>(off) - hist_off;
                    const int8_t a = DELTA_TO_ACT[static_cast<size_t>(la_d + 64)];
                    if (a > 0) {
                        const int8_t pr = (ctx.hist_dt[k] >= (avg_fill_lat_ >> 1)) ? 3 : 1;
                        bootstrap_up(q0_[ht0][static_cast<size_t>(a)], pr, 18);
                        bootstrap_up(q1_[ht1][static_cast<size_t>(a)], pr, 18);
                        bootstrap_up(q2_[ht2][static_cast<size_t>(a)], pr, 18);
                    } else if (k == 0) {
                        bootstrap_up(q0_[ht0][0], 1, 16);
                        bootstrap_up(q1_[ht1][0], 1, 16);
                        bootstrap_up(q2_[ht2][0], 1, 16);
                    }
                }

                ctx.deltas[2] = ctx.deltas[1];
                ctx.deltas[1] = ctx.deltas[0];
                ctx.deltas[0] = static_cast<int8_t>(cur_d);
                ctx.last_off = off;
                ctx.last_cycle = static_cast<uint32_t>(ev.cycle);
                const uint8_t cnt = static_cast<uint8_t>(ctx.access_cnt & 0x3Fu);
                if (cnt < 63u) {
                    ctx.access_cnt = static_cast<uint8_t>((ctx.access_cnt & 0xC0u) | (cnt + 1u));
                }
            }
        }

        auto& ctx = set[hit_way];
        const uint8_t density_tier = static_cast<uint8_t>((ctx.access_cnt & 0x3Fu) >> 4);

        // Compute 3 tile indices: t0 (PC or dedicated zero-PC namespace), t1 (PC-indep), t2 (coarse+BW)
        const uint32_t dh = pack3(ctx.deltas);
        uint16_t t0 = 0;
        if (ev.ip != 0) {
            const uint32_t ip_h = static_cast<uint32_t>(hash64(ev.ip));
            t0 = static_cast<uint16_t>(mix32(ip_h ^ (dh * 0x9e3779b1u)) & (Q0_ROWS - 1u));
        } else {
            const uint32_t zseed = (0x1A5u ^ static_cast<uint32_t>(off)) |
                                   (static_cast<uint32_t>(density_tier) << 10) |
                                   0xA5000000u;
            t0 = static_cast<uint16_t>(mix32(zseed ^ (dh * 0x85ebca6bu)) & (Q0_ROWS - 1u));
        }

        const uint32_t d0u = static_cast<uint32_t>(static_cast<int>(ctx.deltas[0]) + 64) & 0x7Fu;
        const uint32_t d1u = static_cast<uint32_t>(static_cast<int>(ctx.deltas[1]) + 64) & 0x7Fu;
        const uint32_t k1 = static_cast<uint32_t>(off) | (d0u << 6) | (d1u << 13);
        const uint8_t t1 = static_cast<uint8_t>(mix32(k1 ^ 0x243f6a88u) & (Q1_ROWS - 1u));

        const uint32_t k2 = (static_cast<uint32_t>(off >> 2)) |
                            (dh << 4) |
                            (bw_hi ? (1u << 25) : 0u);
        const uint8_t t2 = static_cast<uint8_t>(mix32(k2 ^ 0xb7e15162u) & (Q2_ROWS - 1u));

        // Push current trigger into hist_trig (spans 1, 2, and ~4 steps back)
        const uint32_t old_trig1 = ctx.hist_trig[1];
        const uint16_t old_dt1 = ctx.hist_dt[1];
        if ((ctx.access_cnt & 1u) == 0u) {
            ctx.hist_trig[2] = old_trig1;
            ctx.hist_dt[2] = old_dt1;
        }
        ctx.hist_trig[1] = ctx.hist_trig[0];
        ctx.hist_dt[1] = ctx.hist_dt[0];
        ctx.hist_trig[0] = pack_trig(off, t2, t1, t0);
        ctx.hist_dt[0] = 0;

        // Evaluate all 15 offset actions against NO_PREFETCH + BW-tiered margin
        const int16_t q_nopf = static_cast<int16_t>(q0_[t0][0]) +
                               static_cast<int16_t>(q1_[t1][0]) +
                               static_cast<int16_t>(q2_[t2][0]);
        const int16_t q_plus1 = static_cast<int16_t>(q0_[t0][1]) +
                                static_cast<int16_t>(q1_[t1][1]) +
                                static_cast<int16_t>(q2_[t2][1]);
        static constexpr int16_t MARGIN[4] = {6, 12, 22, 34};
        const uint8_t bwp = std::min<uint8_t>(bw_pressure, 3u);
        const int16_t margin = MARGIN[bwp];
        const int16_t thresh = static_cast<int16_t>(q_nopf + margin);
        res.veto_next_line = (bwp >= 2u && q_nopf >= 24 && q_plus1 <= q_nopf);

        struct TopCand {
            uint8_t action = 0;
            uint8_t target_off = 0;
            int16_t q = -32768;
        };
        std::array<TopCand, 4> top{};
        size_t top_cnt = 0;

        for (size_t a = 1; a < NUM_ACTIONS; ++a) {
            const int target_off = static_cast<int>(off) + static_cast<int>(ACTIONS[a]);
            if (target_off < 0 || target_off >= 64) continue;  // STRICT 4KB physical page boundary!

            const int16_t q = static_cast<int16_t>(q0_[t0][a]) +
                              static_cast<int16_t>(q1_[t1][a]) +
                              static_cast<int16_t>(q2_[t2][a]);
            if (q <= thresh) continue;

            TopCand cand{static_cast<uint8_t>(a), static_cast<uint8_t>(target_off), q};
            // Maintain top-4 sorted descending by Q
            size_t pos = top_cnt;
            if (pos < 4u) {
                ++top_cnt;
            } else if (q <= top[3].q) {
                continue;
            } else {
                pos = 3u;
            }
            while (pos > 0u && cand.q > top[pos - 1u].q) {
                top[pos] = top[pos - 1u];
                --pos;
            }
            top[pos] = cand;
        }

        size_t max_k = 4u;
        if (bwp == 2u) {
            max_k = 2u;
        } else if (bwp >= 3u) {
            max_k = (top_cnt >= 2u && top[1].q >= static_cast<int16_t>(q_nopf + 50)) ? 2u : 1u;
        }
        const size_t emit_cnt = std::min(top_cnt, max_k);
        const bool multi_delta =
            (ctx.deltas[0] != 0 && ctx.deltas[1] != 0 && ctx.deltas[0] != ctx.deltas[1]);

        for (size_t i = 0; i < emit_cnt; ++i) {
            const auto& c = top[i];
            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(c.target_off);
            if (pf_cl == 0 || (pf_cl >> 6) != page) continue;  // STRICT 4KB physical page invariant!

            const bool hi_conf = (c.q >= static_cast<int16_t>(q_nopf + margin + 24));
            const bool ultra_conf = (c.q >= static_cast<int16_t>(q_nopf + 50));
            const int act_off = static_cast<int>(ACTIONS[c.action]);
            const int abs_act = (act_off >= 0) ? act_off : -act_off;
            const bool is_far_or_multi = (abs_act >= 3) || multi_delta;
            const uint8_t bucket = static_cast<uint8_t>(
                (hi_conf ? 1u : 0u) |
                ((abs_act >= 3) ? 2u : 0u) |
                ((ev.ip == 0) ? 4u : 0u));
            const bool fill_l2 = hi_conf || (bwp <= 1u);
            const uint8_t prio = hi_conf ? 175u : 140u;

            const size_t before_cnt = out.count;
            if (out.push(pf_cl, SPEC_ID, bucket, fill_l2, prio)) {
                out_meta[before_cnt] = ProposalMeta{t0, t1, t2, c.action, true};
                ++res.emitted;
                if (hi_conf) {
                    ++res.hi_conf_emitted;
                    if (is_far_or_multi) ++res.hi_far_emitted;
                }
                if (ultra_conf) ++res.ultra_conf_emitted;
            } else {
                // Deduplicated against an existing proposal: still attach s4 metadata for on-policy RL
                for (size_t j = 0; j < out.count; ++j) {
                    if (out.items[j].pf_cl_addr == pf_cl) {
                        if (!out_meta[j].valid) {
                            out_meta[j] = ProposalMeta{t0, t1, t2, c.action, true};
                        }
                        if (hi_conf) {
                            ++res.hi_conf_emitted;
                            if (is_far_or_multi) ++res.hi_far_emitted;
                        }
                        if (ultra_conf) ++res.ultra_conf_emitted;
                        break;
                    }
                }
            }
        }

        return res;
    }

private:
    static constexpr uint8_t FLAG_VALID = 0x01u;
    static constexpr uint8_t FLAG_FILLED = 0x02u;
    static constexpr uint8_t FLAG_BW_HI = 0x04u;
    static constexpr uint8_t FLAG_DEMANDED = 0x08u;

    static uint64_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static uint32_t pack3(const int8_t d[3]) {
        const uint32_t d0 = static_cast<uint32_t>(static_cast<int>(d[0]) + 64) & 0x7Fu;
        const uint32_t d1 = static_cast<uint32_t>(static_cast<int>(d[1]) + 64) & 0x7Fu;
        const uint32_t d2 = static_cast<uint32_t>(static_cast<int>(d[2]) + 64) & 0x7Fu;
        return d0 | (d1 << 7) | (d2 << 14);
    }

    static uint32_t pack_trig(uint8_t off, uint8_t t2, uint8_t t1, uint16_t t0) {
        return 0x80000000u |
               ((static_cast<uint32_t>(off) & 0x3Fu) << 25) |
               (static_cast<uint32_t>(t2) << 17) |
               (static_cast<uint32_t>(t1) << 9) |
               (static_cast<uint32_t>(t0) & 0x1FFu);
    }

    static void sat_add(int8_t& val, int8_t delta) {
        int v = static_cast<int>(val) + static_cast<int>(delta);
        if (v > 63) v = 63;
        else if (v < -64) v = -64;
        val = static_cast<int8_t>(v);
    }

    static void bootstrap_up(int8_t& val, int8_t delta, int8_t cap) {
        if (val < cap) {
            // Respect negative on-policy penalties (allow slow +1 phase recovery only)
            const int8_t eff_d = (val < 0) ? 1 : delta;
            int v = static_cast<int>(val) + static_cast<int>(eff_d);
            if (v > cap) v = cap;
            val = static_cast<int8_t>(v);
        }
    }

    void apply_useless_penalty(const EqEntry& e) {
        const bool ev_bw_hi = (e.flags & FLAG_BW_HI) != 0u;
        const int8_t r = ev_bw_hi ? -12 : -5;
        const int8_t nr = ev_bw_hi ? 3 : 1;
        sat_add(q0_[e.t0_idx][e.action], r);
        sat_add(q1_[e.t1_idx][e.action], r);
        sat_add(q2_[e.t2_idx][e.action], r);
        sat_add(q0_[e.t0_idx][0], nr);
        sat_add(q1_[e.t1_idx][0], nr);
        sat_add(q2_[e.t2_idx][0], nr);
    }

    static void touch_page_lru(std::array<PageCtx, PAGE_WAYS>& set, size_t hit_way) {
        const uint8_t old_age = set[hit_way].lru_age;
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (w == hit_way) set[w].lru_age = 0;
            else if (set[w].lru_age < old_age) ++set[w].lru_age;
        }
    }

    static uint8_t eq_lru(uint8_t flags) {
        return static_cast<uint8_t>((flags >> 4) & 0x03u);
    }

    static void touch_eq_lru(std::array<EqEntry, EQ_WAYS>& set, size_t hit_way) {
        const uint8_t old_age = eq_lru(set[hit_way].flags);
        for (size_t w = 0; w < EQ_WAYS; ++w) {
            uint8_t age = eq_lru(set[w].flags);
            if (w == hit_way) age = 0;
            else if (age < old_age) ++age;
            set[w].flags = static_cast<uint8_t>((set[w].flags & 0x0Fu) | ((age & 0x03u) << 4));
        }
    }

    std::array<std::array<PageCtx, PAGE_WAYS>, PAGE_SETS> page_ctx_{};
    std::array<std::array<EqEntry, EQ_WAYS>, EQ_SETS> eq_{};
    uint32_t lru_clock_ = 0;
    uint32_t eq_clock_ = 0;
    uint32_t avg_fill_lat_ = 120;
    uint32_t step_ctr_ = 0;
    std::array<std::array<int8_t, NUM_ACTIONS>, Q0_ROWS> q0_{};
    std::array<std::array<int8_t, NUM_ACTIONS>, Q1_ROWS> q1_{};
    std::array<std::array<int8_t, NUM_ACTIONS>, Q2_ROWS> q2_{};
};

static_assert(sizeof(ContextQOffsetSpecialist) == ContextQOffsetSpecialist::STORAGE_BYTES,
              "ContextQOffsetSpecialist actual size must match exact STORAGE_BYTES");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S4_CONTEXT_Q_OFFSET_HPP
