#ifndef AGENT_L2C_S4_RL_TILE_OFFSET_HPP
#define AGENT_L2C_S4_RL_TILE_OFFSET_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../types.hpp"

namespace agent_l2c_ns {

namespace detail {
template <size_t N>
constexpr std::array<uint8_t, 127> make_rl_delta_to_action(const std::array<int8_t, N>& actions) {
    std::array<uint8_t, 127> map{};
    for (size_t i = 0; i < 127; ++i) map[i] = 0xFFu;
    for (size_t a = 1; a < N; ++a) {
        const int idx = static_cast<int>(actions[a]) + 63;
        if (idx >= 0 && idx < 127) {
            map[static_cast<size_t>(idx)] = static_cast<uint8_t>(a);
        }
    }
    return map;
}
}  // namespace detail

// Spec ID = 4 in CreditTracker.
// Long-Horizon Non-Locking 256-Tile PC & 128-Tile Zero-PC RL Offset Specialist (26,432 bytes exact).
// Combines:
//  (1) 2-tiling CMAC pure F_PC Q-table (q_pc_: 2 x 256 x 20 B = 10,240 B) enabling
//      low-collision 1st-touch prediction on randomized 4KB physical pages.
//  (2) 2-tiling CMAC F_PC_Delta Q-table (q_pc_delta_: 2 x 128 x 20 B = 5,120 B)
//      indexed by (PC, d1, d0) for multi-delta cycles and signed stride context.
//  (3) Dedicated 2-tiling CMAC Zero-PC Q-table (q_zeropc_: 2 x 128 x 20 B = 5,120 B)
//      indexed by 3-delta signature (d2, d1, d0) and (page_offset >> 2, d1, d0).
//  (4) 256-entry Page History Table (64x4 = 4,096 B) for O(4) zero-BW passive
//      intra-page delta discovery and 3-delta state transitions.
//  (5) 128-entry Delayed Evaluation Table (32x4 = 1,536 B) and 16-entry No-Prefetch
//      Tracker (4x4 = 192 B) for closed-loop BW-aware SARSA/TD credit assignment,
//      with non-positive NO_PREFETCH invariant, O(1)-amortized Q-table mean reversion,
//      and bounded low-BW (dram_bw < 10) exploration.
// Strictly enforces the L2C randomized physical-page boundary invariant:
// EVERY emitted prefetch satisfies (pf_cl_addr >> 6) == ev.page.
class RLTileOffsetSpecialist {
public:
    static constexpr const char* NAME = "rl_tile_offset";
    static constexpr uint8_t SPEC_ID = 4;

    static constexpr size_t N_ACTIONS = 20;
    static constexpr size_t PC_TILES = 2;
    static constexpr size_t PC_TILE_SIZE = 256;
    static constexpr size_t PCD_TILE_SIZE = 128;
    static constexpr size_t ZPC_TILES = 2;
    static constexpr size_t ZPC_TILE_SIZE = 128;

    static_assert(PC_TILES * PC_TILE_SIZE == 512, "q_pc_ must have 512 rows");
    static_assert(PC_TILES * PCD_TILE_SIZE == 256, "q_pc_delta_ must have 256 rows");
    static_assert(ZPC_TILES * ZPC_TILE_SIZE == 256, "q_zeropc_ must have 256 rows");

    static constexpr size_t HIST_SETS = 64;
    static constexpr size_t HIST_WAYS = 4;
    static constexpr size_t EVAL_SETS = 32;
    static constexpr size_t EVAL_WAYS = 4;
    static constexpr size_t NOPF_SETS = 4;
    static constexpr size_t NOPF_WAYS = 4;

    // Action 0 = explicit NO_PREFETCH; actions 1..19 = signed intra-page cache-line offsets
    static constexpr std::array<int8_t, N_ACTIONS> ACTIONS = {
        0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 22, 23, 30, 32, -1, -2, -3, -4, -6
    };

    static constexpr std::array<uint8_t, 127> DELTA_TO_ACTION =
        detail::make_rl_delta_to_action(ACTIONS);

    static constexpr uint8_t EVAL_FLAG_VALID       = 0x01u;
    static constexpr uint8_t EVAL_FLAG_FILLED_L2   = 0x02u;
    static constexpr uint8_t EVAL_FLAG_BW_HI       = 0x04u;
    static constexpr uint8_t EVAL_FLAG_ZEROPC      = 0x08u;
    static constexpr uint8_t EVAL_FLAG_HAS_DELTA   = 0x10u;
    static constexpr uint8_t EVAL_FLAG_FILL_L2_REQ = 0x20u;

    static constexpr uint8_t NOPF_FLAG_VALID       = 0x01u;
    static constexpr uint8_t NOPF_FLAG_BW_HI       = 0x02u;
    static constexpr uint8_t NOPF_FLAG_ZEROPC      = 0x04u;
    static constexpr uint8_t NOPF_FLAG_HAS_DELTA   = 0x08u;
    static constexpr uint8_t NOPF_FLAG_MISS_SEEN   = 0x10u;

    static constexpr uint8_t CTX_FLAG_VALID        = 0x01u;
    static constexpr uint8_t CTX_FLAG_ZEROPC       = 0x02u;
    static constexpr uint8_t CTX_FLAG_HAS_DELTA    = 0x04u;
    static constexpr uint8_t CTX_FLAG_FIRST_TOUCH  = 0x08u;

    struct PageHistEntry {
        uint32_t page_tag = 0;   // 4 B
        uint8_t first_off = 0;   // 1 B: [5:0]=first_off, [6]=valid, [7]=first_is_zeropc
        uint8_t last_off = 0;    // 1 B: [5:0]=last_off
        int8_t d0 = 0;           // 1 B: most recent intra-page delta
        int8_t d1 = 0;           // 1 B: previous intra-page delta
        int8_t d2 = 0;           // 1 B: 2-ago intra-page delta
        uint8_t flags_cnt = 0;   // 1 B: [7]=last_is_zeropc, [6]=last_has_delta, [5:0]=touch_cnt
        uint8_t first_h0 = 0;    // 1 B
        uint8_t first_h1 = 0;    // 1 B
        uint8_t last_h0 = 0;     // 1 B
        uint8_t last_h1 = 0;     // 1 B
        uint8_t last_pd_h0 = 0;  // 1 B
        uint8_t last_pd_h1 = 0;  // 1 B

        bool valid() const { return (first_off & 0x40u) != 0u; }
        bool first_is_zeropc() const { return (first_off & 0x80u) != 0u; }
        uint8_t first_offset() const { return static_cast<uint8_t>(first_off & 0x3Fu); }
        uint8_t last_offset() const { return static_cast<uint8_t>(last_off & 0x3Fu); }
        bool last_is_zeropc() const { return (flags_cnt & 0x80u) != 0u; }
        bool last_has_delta() const { return (flags_cnt & 0x40u) != 0u; }
        uint8_t touch_cnt() const { return static_cast<uint8_t>(flags_cnt & 0x3Fu); }
    };
    static_assert(sizeof(PageHistEntry) == 16, "PageHistEntry must be exactly 16 bytes");

    struct EvalEntry {
        uint32_t cl_tag = 0;     // 4 B
        uint16_t issue_q4 = 0;   // 2 B: (now_cycle >> 2) & 0xFFFF
        uint8_t h0 = 0;          // 1 B
        uint8_t h1 = 0;          // 1 B
        uint8_t h2 = 0;          // 1 B
        uint8_t h3 = 0;          // 1 B
        uint8_t action_idx = 0;  // 1 B
        uint8_t flags = 0;       // 1 B: [0]=valid,[1]=filled_l2,[2]=bw_hi,[3]=zeropc,[4]=has_delta,[5]=fill_l2_req

        bool valid() const { return (flags & EVAL_FLAG_VALID) != 0u; }
        bool filled_l2() const { return (flags & EVAL_FLAG_FILLED_L2) != 0u; }
        bool bw_hi() const { return (flags & EVAL_FLAG_BW_HI) != 0u; }
        bool is_zeropc() const { return (flags & EVAL_FLAG_ZEROPC) != 0u; }
        bool has_delta() const { return (flags & EVAL_FLAG_HAS_DELTA) != 0u; }
        bool fill_l2_req() const { return (flags & EVAL_FLAG_FILL_L2_REQ) != 0u; }
    };
    static_assert(sizeof(EvalEntry) == 12, "EvalEntry must be exactly 12 bytes");

    struct NoPfEntry {
        uint32_t page_tag = 0;    // 4 B
        uint16_t issue_q4 = 0;    // 2 B: (now_cycle >> 2) & 0xFFFF
        uint8_t h0 = 0;           // 1 B
        uint8_t h1 = 0;           // 1 B
        uint8_t h2 = 0;           // 1 B
        uint8_t h3 = 0;           // 1 B
        uint8_t trigger_off = 0;  // 1 B
        uint8_t flags = 0;        // 1 B: [0]=valid,[1]=bw_hi,[2]=zeropc,[3]=has_delta,[4]=miss_seen

        bool valid() const { return (flags & NOPF_FLAG_VALID) != 0u; }
        bool bw_hi() const { return (flags & NOPF_FLAG_BW_HI) != 0u; }
        bool is_zeropc() const { return (flags & NOPF_FLAG_ZEROPC) != 0u; }
        bool has_delta() const { return (flags & NOPF_FLAG_HAS_DELTA) != 0u; }
        bool miss_seen() const { return (flags & NOPF_FLAG_MISS_SEEN) != 0u; }
    };
    static_assert(sizeof(NoPfEntry) == 12, "NoPfEntry must be exactly 12 bytes");

    struct ScalarState {
        uint32_t last_avg_fill_lat = 120;
        uint32_t eval_hits = 0;
        uint32_t eval_unused = 0;
        uint32_t nopf_resolved = 0;
        uint32_t access_cnt = 0;
        uint16_t decay_cursor = 0;
        uint8_t cur_h0 = 0;
        uint8_t cur_h1 = 0;
        uint8_t cur_h2 = 0;
        uint8_t cur_h3 = 0;
        uint8_t cur_flags = 0;
        uint8_t explore_rng = 0x5Au;
    };
    static_assert(sizeof(ScalarState) == 28, "ScalarState must be exactly 28 bytes");

    // Ephemeral stack-returned candidate (0 B persistent SRAM)
    struct Candidate {
        uint64_t pf_cl_addr = 0;
        uint8_t bucket_id = 0;
        uint8_t priority = 135;
        bool fill_l2 = false;
        uint8_t action_idx = 0;
        uint8_t flags = 0;
        uint8_t h0 = 0;
        uint8_t h1 = 0;
        uint8_t h2 = 0;
        uint8_t h3 = 0;
    };

    static constexpr size_t STORAGE_BYTES =
        PC_TILES * PC_TILE_SIZE * N_ACTIONS * sizeof(int8_t) +     // 10,240 B (q_pc_)
        PC_TILES * PCD_TILE_SIZE * N_ACTIONS * sizeof(int8_t) +    //  5,120 B (q_pc_delta_)
        ZPC_TILES * ZPC_TILE_SIZE * N_ACTIONS * sizeof(int8_t) +   //  5,120 B (q_zeropc_)
        HIST_SETS * HIST_WAYS * sizeof(PageHistEntry) +            //  4,096 B (page_hist_)
        EVAL_SETS * EVAL_WAYS * sizeof(EvalEntry) +                //  1,536 B (eval_tbl_)
        NOPF_SETS * NOPF_WAYS * sizeof(NoPfEntry) +                //    192 B (nopf_tbl_)
        HIST_SETS + EVAL_SETS + NOPF_SETS + sizeof(ScalarState);   //    128 B (RR + scalars)

    static_assert(STORAGE_BYTES == 26432, "RLTileOffsetSpecialist must be exactly 26,432 bytes");

    RLTileOffsetSpecialist() { reset(); }

    void reset() {
        for (auto& s : page_hist_)
            for (auto& e : s) e = PageHistEntry{};
        for (auto& s : eval_tbl_)
            for (auto& e : s) e = EvalEntry{};
        for (auto& s : nopf_tbl_)
            for (auto& e : s) e = NoPfEntry{};
        scalars_ = ScalarState{};
        scalars_.explore_rng = 0x5Au;
        for (auto& t : q_pc_)
            for (auto& r : t) r.fill(0);
        for (auto& t : q_pc_delta_)
            for (auto& r : t) r.fill(0);
        for (auto& t : q_zeropc_)
            for (auto& r : t) r.fill(0);
        set_rr_hist_.fill(0);
        set_rr_eval_.fill(0);
        set_rr_nopf_.fill(0);
    }

    // Called on every L2C access right after CreditTracker::on_demand.
    // O(4) page_hist_ lookup, delayed RL credit resolution, nopf_tbl_ miss check,
    // zero-BW passive intra-page discovery, and page_hist_ update.
    void on_demand(const AccessEvent& ev, uint32_t avg_fill_lat) {
        if (ev.cl_addr == 0) {
            scalars_.cur_flags = 0;
            return;
        }
        scalars_.last_avg_fill_lat = std::clamp<uint32_t>(avg_fill_lat, 32u, 2048u);

        // Periodic O(1)-amortized Q-table mean reversion (1 row per 64 accesses; full 1024-row sweep every 65,536 accesses)
        ++scalars_.access_cnt;
        if ((scalars_.access_cnt & 63u) == 0u) {
            decay_one_row();
        }

        const uint8_t off = static_cast<uint8_t>(ev.page_offset & 63u);
        const bool is_zeropc = (ev.ip == 0u);

        const uint64_t ph = mix64(ev.page);
        const size_t pset = static_cast<size_t>(ph & (HIST_SETS - 1u));
        const uint32_t ptag = static_cast<uint32_t>(ph >> 32);

        // 1. O(4) page_hist_ lookup BEFORE updating page_hist_
        auto& hset = page_hist_[pset];
        size_t hit_way = HIST_WAYS;
        for (size_t w = 0; w < HIST_WAYS; ++w) {
            if (hset[w].valid() && hset[w].page_tag == ptag) {
                hit_way = w;
                break;
            }
        }

        const bool first_touch = (hit_way == HIST_WAYS);
        int8_t new_d0 = 0;
        int8_t new_d1 = 0;
        int8_t new_d2 = 0;
        int32_t d_last = 0;
        int32_t d_first = 0;

        if (!first_touch) {
            const auto& e = hset[hit_way];
            d_last = static_cast<int32_t>(off) - static_cast<int32_t>(e.last_offset());
            d_first = static_cast<int32_t>(off) - static_cast<int32_t>(e.first_offset());
            if (d_last != 0) {
                new_d2 = e.d1;
                new_d1 = e.d0;
                new_d0 = static_cast<int8_t>(d_last);
            } else {
                new_d2 = e.d2;
                new_d1 = e.d1;
                new_d0 = e.d0;
            }
        }

        const bool has_delta = (!is_zeropc) && (new_d0 != 0);

        uint8_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        compute_hashes(ev.ip, off, new_d2, new_d1, new_d0, has_delta, h0, h1, h2, h3);

        // Stash current access state for operate() in this same cycle
        scalars_.cur_h0 = h0;
        scalars_.cur_h1 = h1;
        scalars_.cur_h2 = h2;
        scalars_.cur_h3 = h3;
        scalars_.cur_flags = static_cast<uint8_t>(
            CTX_FLAG_VALID |
            (is_zeropc ? CTX_FLAG_ZEROPC : 0u) |
            (has_delta ? CTX_FLAG_HAS_DELTA : 0u) |
            (first_touch ? CTX_FLAG_FIRST_TOUCH : 0u));

        // 2. Compute cur_max_q = max_{a=0..19} eval_q(a) for TD bootstrapping
        int32_t cur_max_q = eval_q(is_zeropc, has_delta, h0, h1, h2, h3, 0u);
        for (size_t a = 1; a < N_ACTIONS; ++a) {
            const int32_t qa = eval_q(is_zeropc, has_delta, h0, h1, h2, h3, static_cast<uint8_t>(a));
            if (qa > cur_max_q) cur_max_q = qa;
        }

        // 3. Resolve any hit in eval_tbl_[hash(ev.cl_addr) & 31]
        const uint64_t ch = mix64(ev.cl_addr);
        const size_t eset = static_cast<size_t>(ch & (EVAL_SETS - 1u));
        const uint32_t ctag = static_cast<uint32_t>(ch >> 32);
        auto& eval_set = eval_tbl_[eset];
        for (size_t w = 0; w < EVAL_WAYS; ++w) {
            auto& ee = eval_set[w];
            if (ee.valid() && ee.cl_tag == ctag) {
                const uint32_t elapsed = elapsed_cycles(ev.cycle, ee.issue_q4);
                if (!ee.filled_l2() && ev.cache_hit != 0 && !ev.useful_prefetch) {
                    // Already resident in L2 before prefetch filled (redundant): clear without reward
                    ee.flags = 0;
                } else {
                    const bool timely =
                        ee.filled_l2() ||
                        (ev.cache_hit != 0 && ev.useful_prefetch &&
                         elapsed >= (scalars_.last_avg_fill_lat >> 1));
                    const int32_t reward = timely ? 40 : 24;
                    td_update(ee.is_zeropc(), ee.has_delta(), ee.h0, ee.h1, ee.h2, ee.h3,
                              ee.action_idx, reward, cur_max_q);
                    ++scalars_.eval_hits;
                    ee.flags = 0;
                }
                break;
            }
        }

        // 4. Mark miss_seen (and reap expired entries) in nopf_tbl_[hash(ev.page) & 3]
        const size_t nset = static_cast<size_t>(ph & (NOPF_SETS - 1u));
        auto& nopf_set = nopf_tbl_[nset];
        for (size_t w = 0; w < NOPF_WAYS; ++w) {
            auto& ne = nopf_set[w];
            if (!ne.valid()) continue;
            const uint32_t dt = elapsed_cycles(ev.cycle, ne.issue_q4);
            if (dt > 1024u) {
                resolve_nopf_entry(ne);
            } else if (ne.page_tag == ptag && !ne.miss_seen()) {
                const int32_t d = static_cast<int32_t>(off) - static_cast<int32_t>(ne.trigger_off);
                if (delta_to_action(d) != 0xFFu) {
                    ne.flags |= NOPF_FLAG_MISS_SEEN;
                }
            }
        }

        // 5. Zero-BW Passive Intra-Page Discovery Bootstrap (using stored page_hist_ state)
        if (!first_touch) {
            const auto& e = hset[hit_way];
            const uint8_t a_last = delta_to_action(d_last);
            if (a_last != 0xFFu) {
                const bool l_zpc = e.last_is_zeropc();
                const bool l_hd = e.last_has_delta();
                const int32_t ql = eval_q(l_zpc, l_hd, e.last_h0, e.last_h1,
                                          e.last_pd_h0, e.last_pd_h1, a_last);
                if (ql < 18) {
                    const int32_t nudge = (ql < 0) ? 4 : 3;
                    passive_nudge_state(l_zpc, l_hd, e.last_h0, e.last_h1,
                                        e.last_pd_h0, e.last_pd_h1, a_last, nudge, 14);
                }
            }

            const uint8_t a_first = (d_first != d_last) ? delta_to_action(d_first) : 0xFFu;
            if (a_first != 0xFFu) {
                const bool f_zpc = e.first_is_zeropc();
                const int32_t qf = eval_q(f_zpc, false, e.first_h0, e.first_h1, 0u, 0u, a_first);
                if (qf < 18) {
                    const int32_t nudge = (qf < 0) ? 3 : 2;
                    passive_nudge_state(f_zpc, false, e.first_h0, e.first_h1, 0u, 0u, a_first, nudge, 14);
                }
            }

            // Update existing page_hist_ entry
            auto& ew = hset[hit_way];
            if (d_last != 0) {
                ew.d2 = new_d2;
                ew.d1 = new_d1;
                ew.d0 = new_d0;
                ew.last_off = off;
            }
            const uint8_t cnt = static_cast<uint8_t>(
                std::min<uint32_t>(63u, static_cast<uint32_t>(ew.touch_cnt()) + 1u));
            ew.flags_cnt = static_cast<uint8_t>(
                (is_zeropc ? 0x80u : 0u) | (has_delta ? 0x40u : 0u) | cnt);
            ew.last_h0 = h0;
            ew.last_h1 = h1;
            ew.last_pd_h0 = h2;
            ew.last_pd_h1 = h3;
        } else {
            // Allocate in page_hist_ (first invalid way, else 4-way RR)
            size_t vic = HIST_WAYS;
            for (size_t w = 0; w < HIST_WAYS; ++w) {
                if (!hset[w].valid()) {
                    vic = w;
                    break;
                }
            }
            if (vic == HIST_WAYS) {
                vic = set_rr_hist_[pset] & (HIST_WAYS - 1u);
                set_rr_hist_[pset] = static_cast<uint8_t>((vic + 1u) & (HIST_WAYS - 1u));
            }
            auto& ew = hset[vic];
            ew.page_tag = ptag;
            ew.first_off = static_cast<uint8_t>(off | 0x40u | (is_zeropc ? 0x80u : 0u));
            ew.last_off = off;
            ew.d0 = 0;
            ew.d1 = 0;
            ew.d2 = 0;
            ew.flags_cnt = static_cast<uint8_t>((is_zeropc ? 0x80u : 0u) | 1u);
            ew.first_h0 = h0;
            ew.first_h1 = h1;
            ew.last_h0 = h0;
            ew.last_h1 = h1;
            ew.last_pd_h0 = 0;
            ew.last_pd_h1 = 0;
        }
    }

    // Evaluates Q[0..19], applies OOB penalty if greedy action crosses 4KB page boundary,
    // selects up to max_deg (1..6) strictly intra-4KB-page candidates (with optional chaining),
    // or records NO_PREFETCH in nopf_tbl_ when max_deg == 0.
    size_t operate(const AccessEvent& ev, uint32_t avg_fill_lat,
                   std::array<Candidate, 6>& out_cands) {
        if (ev.cl_addr == 0 || (scalars_.cur_flags & CTX_FLAG_VALID) == 0u) return 0;
        scalars_.last_avg_fill_lat = std::clamp<uint32_t>(avg_fill_lat, 32u, 2048u);

        const bool is_zeropc = (scalars_.cur_flags & CTX_FLAG_ZEROPC) != 0u;
        const bool has_delta = (scalars_.cur_flags & CTX_FLAG_HAS_DELTA) != 0u;
        const bool first_touch = (scalars_.cur_flags & CTX_FLAG_FIRST_TOUCH) != 0u;
        const uint8_t h0 = scalars_.cur_h0;
        const uint8_t h1 = scalars_.cur_h1;
        const uint8_t h2 = scalars_.cur_h2;
        const uint8_t h3 = scalars_.cur_h3;

        const bool rl_bw_hi = (ev.dram_bw >= 12u);
        const int32_t cur_off = static_cast<int32_t>(ev.page_offset & 63u);

        std::array<int32_t, N_ACTIONS> q{};
        for (size_t a = 0; a < N_ACTIONS; ++a) {
            q[a] = eval_q(is_zeropc, has_delta, h0, h1, h2, h3, static_cast<uint8_t>(a));
        }
        const int32_t q0 = q[0];

        const int32_t q_thresh = rl_bw_hi ? std::max<int32_t>(q0 + 8, 16)
                                          : std::max<int32_t>(q0 + 2, 4);

        // Find best strictly in-bounds non-zero action
        int32_t q_best = -1000;
        for (size_t a = 1; a < N_ACTIONS; ++a) {
            const int32_t pf_off = cur_off + static_cast<int32_t>(ACTIONS[a]);
            if (pf_off < 0 || pf_off >= 64) continue;
            if (q[a] > q_best) q_best = q[a];
        }

        // Dynamic emission degree from q_best and true DRAM BW level
        uint8_t max_deg = 0;
        if (!rl_bw_hi) {
            if (q_best >= 44) max_deg = 6;
            else if (q_best >= 30) max_deg = 4;
            else if (q_best >= 16) max_deg = 2;
            else if (q_best >= q_thresh) max_deg = 1;
        } else {
            if (q_best >= 52) max_deg = (ev.dram_bw >= 14u) ? 3u : 4u;
            else if (q_best >= 36) max_deg = 2;
            else if (q_best >= q_thresh) max_deg = 1;
        }

        if (max_deg == 0u) {
            // Bounded low-BW exploration strictly disabled for dram_bw >= 10 (0 extra LimitBW / 4C MC traffic)
            if (!rl_bw_hi && ev.dram_bw < 10u) {
                uint8_t rng = scalars_.explore_rng;
                if (rng == 0u) rng = 0x5Au;
                rng = static_cast<uint8_t>((rng >> 1) ^ ((rng & 1u) ? 0xB8u : 0u));
                scalars_.explore_rng = rng;
                if ((rng & 63u) == 0u) {
                    uint8_t exp_a = 0;
                    int32_t exp_q = -17;
                    int32_t exp_abs = 100;
                    for (size_t a = 1; a < N_ACTIONS; ++a) {
                        if (q[a] < -16) continue;
                        const int32_t pf_off = cur_off + static_cast<int32_t>(ACTIONS[a]);
                        if (pf_off < 0 || pf_off >= 64) continue;  // STRICT 4KB physical page boundary
                        const int32_t abs_d = std::abs(static_cast<int32_t>(ACTIONS[a]));
                        if (q[a] > exp_q || (q[a] == exp_q && abs_d < exp_abs)) {
                            exp_q = q[a];
                            exp_a = static_cast<uint8_t>(a);
                            exp_abs = abs_d;
                        }
                    }
                    if (exp_a != 0u) {
                        const int32_t pf_off = cur_off + static_cast<int32_t>(ACTIONS[exp_a]);
                        const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(pf_off);
                        if (pf_cl != 0 && (pf_cl >> 6) == ev.page) {  // STRICT 4KB physical page invariant
                            const uint8_t bkt = static_cast<uint8_t>(
                                (is_zeropc ? 4u : 0u) | (first_touch ? 2u : 0u));
                            const uint8_t exp_flags = static_cast<uint8_t>(
                                (is_zeropc ? EVAL_FLAG_ZEROPC : 0u) |
                                (has_delta ? EVAL_FLAG_HAS_DELTA : 0u));
                            out_cands[0] = Candidate{pf_cl, bkt, 115u, false, exp_a,
                                                     exp_flags, h0, h1, h2, h3};
                            return 1;
                        }
                    }
                }
            }
            record_nopf(ev, rl_bw_hi, is_zeropc, has_delta, h0, h1, h2, h3);
            return 0;
        }

        const uint8_t cand_state_flags = static_cast<uint8_t>(
            (rl_bw_hi ? EVAL_FLAG_BW_HI : 0u) |
            (is_zeropc ? EVAL_FLAG_ZEROPC : 0u) |
            (has_delta ? EVAL_FLAG_HAS_DELTA : 0u));

        auto make_candidate = [&](uint64_t pf_cl, uint8_t a_idx, int32_t q_cand) -> Candidate {
            const uint8_t bkt = static_cast<uint8_t>(
                (is_zeropc ? 4u : 0u) |
                (first_touch ? 2u : 0u) |
                ((q_cand >= 36) ? 1u : 0u));
            const bool fill_l2 = (!rl_bw_hi && q_cand >= 12) || (rl_bw_hi && q_cand >= 36);
            const uint8_t prio = (q_cand >= 40) ? 175u : ((q_cand >= 20) ? 155u : 135u);
            return Candidate{pf_cl, bkt, prio, fill_l2, a_idx, cand_state_flags, h0, h1, h2, h3};
        };

        // Select up to max_deg distinct top-scoring strictly in-bounds actions a != 0 with q[a] >= q_thresh
        size_t count = 0;
        uint32_t used_mask = 0;
        uint8_t first_action = 0;

        for (uint8_t pick = 0; pick < max_deg && count < out_cands.size(); ++pick) {
            uint8_t best_a = 0;
            int32_t best_q = q_thresh - 1;
            int32_t best_abs = 100;
            for (size_t a = 1; a < N_ACTIONS; ++a) {
                if ((used_mask & (uint32_t{1} << a)) != 0u) continue;
                if (q[a] < q_thresh) continue;
                const int32_t pf_off = cur_off + static_cast<int32_t>(ACTIONS[a]);
                if (pf_off < 0 || pf_off >= 64) continue;  // STRICT 4KB physical page boundary
                const int32_t abs_d = std::abs(static_cast<int32_t>(ACTIONS[a]));
                if (q[a] > best_q || (q[a] == best_q && abs_d < best_abs)) {
                    best_q = q[a];
                    best_a = static_cast<uint8_t>(a);
                    best_abs = abs_d;
                }
            }
            if (best_a == 0u) break;
            used_mask |= (uint32_t{1} << best_a);

            const int32_t pf_off = cur_off + static_cast<int32_t>(ACTIONS[best_a]);
            if (pf_off < 0 || pf_off >= 64) continue;
            const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(pf_off);
            if ((pf_cl >> 6) != ev.page) continue;  // STRICT 4KB physical page invariant

            if (count == 0) first_action = best_a;
            out_cands[count++] = make_candidate(pf_cl, best_a, q[best_a]);
        }

        // Chaining: if only 1 action passed q_thresh yet max_deg >= 2, q[a1] >= 36, and |ACTIONS[a1]| <= 8
        if (count == 1u && max_deg >= 2u && first_action != 0u &&
            q[first_action] >= 36 && std::abs(static_cast<int32_t>(ACTIONS[first_action])) <= 8) {
            const int32_t stride = static_cast<int32_t>(ACTIONS[first_action]);
            const int32_t q1 = q[first_action];
            for (uint8_t step = 2u; step <= max_deg && count < out_cands.size(); ++step) {
                const int32_t total_d = static_cast<int32_t>(step) * stride;
                const int32_t pf_off = cur_off + total_d;
                if (pf_off < 0 || pf_off >= 64) break;  // Break immediately at 4KB page boundary!
                const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(pf_off);
                if ((pf_cl >> 6) != ev.page) break;

                const uint8_t a_step = delta_to_action(total_d);
                // Do not chain into an offset that RL has already explicitly learned is negative
                if (a_step != 0xFFu && q[a_step] < -4) break;
                const uint8_t credit_action = (a_step != 0xFFu) ? a_step : first_action;
                out_cands[count++] = make_candidate(pf_cl, credit_action, q1);
            }
        }

        return count;
    }

    // Called ONLY when intern_->prefetch_line succeeds for spec_id == 4 so eval_tbl_ has 100% exact accounting.
    void on_issue_confirmed(const Candidate& cand, uint64_t now_cycle, bool actual_fill_l2) {
        if (cand.pf_cl_addr == 0 || cand.action_idx == 0u || cand.action_idx >= N_ACTIONS) return;

        const uint64_t ch = mix64(cand.pf_cl_addr);
        const size_t eset = static_cast<size_t>(ch & (EVAL_SETS - 1u));
        const uint32_t ctag = static_cast<uint32_t>(ch >> 32);
        const uint32_t stale_thresh =
            std::clamp<uint32_t>(scalars_.last_avg_fill_lat * 8u, 1536u, 8192u);

        auto& set = eval_tbl_[eset];
        size_t vic = EVAL_WAYS;
        size_t oldest_stale_way = EVAL_WAYS;
        uint32_t oldest_stale_age = 0;

        for (size_t w = 0; w < EVAL_WAYS; ++w) {
            auto& e = set[w];
            if (!e.valid()) {
                if (vic == EVAL_WAYS) vic = w;
            } else if (e.cl_tag == ctag) {
                vic = w;
                break;
            } else {
                const uint32_t age = elapsed_cycles(now_cycle, e.issue_q4);
                const uint32_t e_thresh = e.filled_l2() ? (stale_thresh * 2u) : stale_thresh;
                if (age >= e_thresh && age >= oldest_stale_age) {
                    oldest_stale_age = age;
                    oldest_stale_way = w;
                }
            }
        }

        if (vic == EVAL_WAYS) {
            if (oldest_stale_way != EVAL_WAYS) {
                vic = oldest_stale_way;
            } else {
                vic = set_rr_eval_[eset] & (EVAL_WAYS - 1u);
                set_rr_eval_[eset] = static_cast<uint8_t>((vic + 1u) & (EVAL_WAYS - 1u));
            }
        }

        auto& slot = set[vic];
        if (slot.valid()) {
            const uint32_t age = elapsed_cycles(now_cycle, slot.issue_q4);
            const uint32_t slot_thresh = slot.filled_l2() ? (stale_thresh * 2u) : stale_thresh;
            // Penalize ONLY stale eval-table timeouts; NEVER penalize young inflight evictions!
            if (age >= slot_thresh) {
                const int32_t pen = slot.bw_hi() ? -24 : -10;
                td_update(slot.is_zeropc(), slot.has_delta(), slot.h0, slot.h1,
                          slot.h2, slot.h3, slot.action_idx, pen, 0);
                ++scalars_.eval_unused;
            }
        }

        slot.cl_tag = ctag;
        slot.issue_q4 = static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        slot.h0 = cand.h0;
        slot.h1 = cand.h1;
        slot.h2 = cand.h2;
        slot.h3 = cand.h3;
        slot.action_idx = cand.action_idx;
        slot.flags = static_cast<uint8_t>(
            EVAL_FLAG_VALID |
            (cand.flags & (EVAL_FLAG_BW_HI | EVAL_FLAG_ZEROPC | EVAL_FLAG_HAS_DELTA)) |
            (actual_fill_l2 ? EVAL_FLAG_FILL_L2_REQ : 0u));
    }

    // Called on L2C cache fill
    void on_cache_fill(uint64_t fill_cl, bool is_prefetch, uint64_t /*now_cycle*/) {
        if (fill_cl == 0) return;
        const uint64_t ch = mix64(fill_cl);
        const size_t eset = static_cast<size_t>(ch & (EVAL_SETS - 1u));
        const uint32_t ctag = static_cast<uint32_t>(ch >> 32);
        auto& set = eval_tbl_[eset];
        for (size_t w = 0; w < EVAL_WAYS; ++w) {
            auto& e = set[w];
            if (e.valid() && e.cl_tag == ctag) {
                if (is_prefetch) {
                    e.flags |= EVAL_FLAG_FILLED_L2;
                } else {
                    // Merged with an already-existing demand fill: clear to avoid false unused penalty
                    e.flags = 0;
                }
                break;
            }
        }
    }

    // Called when an L2C line is evicted: penalize unused prefetch fills immediately
    void on_evict_l2(uint64_t evicted_cl) {
        if (evicted_cl == 0) return;
        const uint64_t ch = mix64(evicted_cl);
        const size_t eset = static_cast<size_t>(ch & (EVAL_SETS - 1u));
        const uint32_t ctag = static_cast<uint32_t>(ch >> 32);
        auto& set = eval_tbl_[eset];
        for (size_t w = 0; w < EVAL_WAYS; ++w) {
            auto& e = set[w];
            if (e.valid() && e.filled_l2() && e.cl_tag == ctag) {
                const int32_t pen = e.bw_hi() ? -24 : -10;
                td_update(e.is_zeropc(), e.has_delta(), e.h0, e.h1, e.h2, e.h3,
                          e.action_idx, pen, 0);
                ++scalars_.eval_unused;
                e.flags = 0;
                break;
            }
        }
    }

private:
    static inline uint64_t mix64(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static inline uint8_t delta_to_action(int32_t d) {
        if (d == 0 || d < -63 || d > 63) return 0xFFu;
        return DELTA_TO_ACTION[static_cast<size_t>(d + 63)];
    }

    static inline uint32_t elapsed_cycles(uint64_t now_cycle, uint16_t issue_q4) {
        const uint16_t now_q4 = static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        const uint16_t diff_q4 = static_cast<uint16_t>(now_q4 - issue_q4);
        return static_cast<uint32_t>(diff_q4) << 2;
    }

    static inline void add_clamp_tile(int8_t& cell, int32_t step, bool is_nopf) {
        const int32_t hi = is_nopf ? 0 : 120;
        const int32_t v = std::clamp<int32_t>(static_cast<int32_t>(cell) + step, -48, hi);
        cell = static_cast<int8_t>(v);
    }

    static inline void passive_nudge_tile(int8_t& cell, int32_t delta, int32_t cap) {
        if (cell < cap) {
            const int32_t v = std::min<int32_t>(static_cast<int32_t>(cell) + delta, cap);
            cell = static_cast<int8_t>(v);
        }
    }

    static inline void compute_hashes(uint64_t ip, uint8_t page_offset,
                                      int8_t d2, int8_t d1, int8_t d0, bool has_delta,
                                      uint8_t& h0, uint8_t& h1, uint8_t& h2, uint8_t& h3) {
        if (ip != 0u) {
            h0 = static_cast<uint8_t>(mix64(ip) & (PC_TILE_SIZE - 1u));
            h1 = static_cast<uint8_t>(mix64(ip ^ 0x9e3779b97f4a7c15ULL) & (PC_TILE_SIZE - 1u));
            if (has_delta) {
                const uint32_t dsig =
                    ((static_cast<uint32_t>(static_cast<int32_t>(d1) + 64) & 0x7Fu) << 7) |
                    (static_cast<uint32_t>(static_cast<int32_t>(d0) + 64) & 0x7Fu);
                h2 = static_cast<uint8_t>(
                    mix64(ip ^ (static_cast<uint64_t>(dsig) * 0xbf58476d1ce4e5b9ULL)) &
                    (PCD_TILE_SIZE - 1u));
                h3 = static_cast<uint8_t>(
                    mix64((ip >> 3) ^ (static_cast<uint64_t>(dsig) * 0x94d049bb133111ebULL)) &
                    (PCD_TILE_SIZE - 1u));
            } else {
                h2 = 0;
                h3 = 0;
            }
        } else {
            const uint32_t dsig3 =
                ((static_cast<uint32_t>(static_cast<int32_t>(d2) + 64) & 0x7Fu) << 14) |
                ((static_cast<uint32_t>(static_cast<int32_t>(d1) + 64) & 0x7Fu) << 7) |
                (static_cast<uint32_t>(static_cast<int32_t>(d0) + 64) & 0x7Fu);
            h0 = static_cast<uint8_t>(mix64(dsig3) & (ZPC_TILE_SIZE - 1u));
            h1 = static_cast<uint8_t>(
                mix64((static_cast<uint64_t>(page_offset >> 2) << 14) ^
                      static_cast<uint64_t>(dsig3 & 0x3FFFu) ^
                      0x517cc1b727220a95ULL) &
                (ZPC_TILE_SIZE - 1u));
            h2 = 0;
            h3 = 0;
        }
    }

    int32_t eval_q(bool is_zeropc, bool has_delta,
                   uint8_t h0, uint8_t h1, uint8_t h2, uint8_t h3,
                   uint8_t a) const {
        if (is_zeropc) {
            return static_cast<int32_t>(q_zeropc_[0][h0 & (ZPC_TILE_SIZE - 1u)][a]) +
                   static_cast<int32_t>(q_zeropc_[1][h1 & (ZPC_TILE_SIZE - 1u)][a]);
        }
        const int32_t base =
            static_cast<int32_t>(q_pc_[0][h0 & (PC_TILE_SIZE - 1u)][a]) +
            static_cast<int32_t>(q_pc_[1][h1 & (PC_TILE_SIZE - 1u)][a]);
        if (!has_delta) {
            return base;
        }
        const int32_t pd =
            static_cast<int32_t>(q_pc_delta_[0][h2 & (PCD_TILE_SIZE - 1u)][a]) +
            static_cast<int32_t>(q_pc_delta_[1][h3 & (PCD_TILE_SIZE - 1u)][a]);
        return (base + pd) >> 1;
    }

    void td_update(bool is_zeropc, bool has_delta,
                   uint8_t h0, uint8_t h1, uint8_t h2, uint8_t h3,
                   uint8_t a, int32_t reward_q71, int32_t next_q_q71) {
        if (a >= N_ACTIONS) return;
        const int32_t cur_q = eval_q(is_zeropc, has_delta, h0, h1, h2, h3, a);
        const int32_t target =
            std::clamp<int32_t>(reward_q71 + ((5 * next_q_q71) >> 3), -160, 160);
        const int32_t err = target - cur_q;
        int32_t step = (err >= 0) ? ((err + 16) >> 5) : -((-err + 16) >> 5);
        if (step == 0 && std::abs(err) >= 6) {
            step = (err > 0) ? 1 : -1;
        }
        if (step == 0) return;

        const bool is_nopf = (a == 0u);
        if (is_zeropc) {
            add_clamp_tile(q_zeropc_[0][h0 & (ZPC_TILE_SIZE - 1u)][a], step, is_nopf);
            add_clamp_tile(q_zeropc_[1][h1 & (ZPC_TILE_SIZE - 1u)][a], step, is_nopf);
        } else {
            add_clamp_tile(q_pc_[0][h0 & (PC_TILE_SIZE - 1u)][a], step, is_nopf);
            add_clamp_tile(q_pc_[1][h1 & (PC_TILE_SIZE - 1u)][a], step, is_nopf);
            if (has_delta) {
                add_clamp_tile(q_pc_delta_[0][h2 & (PCD_TILE_SIZE - 1u)][a], step, is_nopf);
                add_clamp_tile(q_pc_delta_[1][h3 & (PCD_TILE_SIZE - 1u)][a], step, is_nopf);
            }
        }
    }

    void passive_nudge_state(bool is_zeropc, bool has_delta,
                             uint8_t h0, uint8_t h1, uint8_t h2, uint8_t h3,
                             uint8_t a, int32_t delta, int32_t cap) {
        if (a == 0u || a >= N_ACTIONS) return;
        if (is_zeropc) {
            passive_nudge_tile(q_zeropc_[0][h0 & (ZPC_TILE_SIZE - 1u)][a], delta, cap);
            passive_nudge_tile(q_zeropc_[1][h1 & (ZPC_TILE_SIZE - 1u)][a], delta, cap);
        } else {
            passive_nudge_tile(q_pc_[0][h0 & (PC_TILE_SIZE - 1u)][a], delta, cap);
            passive_nudge_tile(q_pc_[1][h1 & (PC_TILE_SIZE - 1u)][a], delta, cap);
            if (has_delta) {
                passive_nudge_tile(q_pc_delta_[0][h2 & (PCD_TILE_SIZE - 1u)][a], delta, cap);
                passive_nudge_tile(q_pc_delta_[1][h3 & (PCD_TILE_SIZE - 1u)][a], delta, cap);
            }
        }
    }

    void decay_one_row() {
        const uint16_t row = static_cast<uint16_t>((scalars_.decay_cursor++) & 1023u);
        std::array<int8_t, N_ACTIONS>* target_row = nullptr;
        if (row < 512u) {
            target_row = &q_pc_[row >> 8][row & 255u];
        } else if (row < 768u) {
            const uint16_t r = static_cast<uint16_t>(row - 512u);
            target_row = &q_pc_delta_[r >> 7][r & 127u];
        } else {
            const uint16_t r = static_cast<uint16_t>(row - 768u);
            target_row = &q_zeropc_[r >> 7][r & 127u];
        }
        auto& qrow = *target_row;
        for (size_t a = 0; a < N_ACTIONS; ++a) {
            int32_t v = static_cast<int32_t>(qrow[a]);
            if (v < 0) {
                v += std::max<int32_t>(1, (-v) >> 3);
                qrow[a] = static_cast<int8_t>(v);
            } else if (v > 0) {
                v -= (v >> 4);
                qrow[a] = static_cast<int8_t>(v);
            }
        }
    }

    void resolve_nopf_entry(NoPfEntry& ne) {
        if (!ne.valid()) return;
        // NEVER reward NO_PREFETCH positively (eliminates long-horizon silence lockouts)
        const int32_t rew = ne.miss_seen()
                                ? (ne.bw_hi() ? -4 : -8)
                                : (ne.bw_hi() ? 0 : -2);
        td_update(ne.is_zeropc(), ne.has_delta(), ne.h0, ne.h1, ne.h2, ne.h3, 0u, rew, 0);
        ++scalars_.nopf_resolved;
        ne.flags = 0;
    }

    void record_nopf(const AccessEvent& ev, bool rl_bw_hi, bool is_zeropc, bool has_delta,
                     uint8_t h0, uint8_t h1, uint8_t h2, uint8_t h3) {
        const uint64_t ph = mix64(ev.page);
        const size_t nset = static_cast<size_t>(ph & (NOPF_SETS - 1u));
        const uint32_t ptag = static_cast<uint32_t>(ph >> 32);
        auto& set = nopf_tbl_[nset];

        size_t vic = NOPF_WAYS;
        size_t expired_way = NOPF_WAYS;
        for (size_t w = 0; w < NOPF_WAYS; ++w) {
            auto& e = set[w];
            if (!e.valid()) {
                if (vic == NOPF_WAYS) vic = w;
            } else if (e.page_tag == ptag) {
                if (e.miss_seen() || elapsed_cycles(ev.cycle, e.issue_q4) > 1024u) {
                    vic = w;
                    break;
                }
                // Active unexpired tracker for this exact page already exists
                return;
            } else if (expired_way == NOPF_WAYS && elapsed_cycles(ev.cycle, e.issue_q4) > 1024u) {
                expired_way = w;
            }
        }

        if (vic == NOPF_WAYS) {
            if (expired_way != NOPF_WAYS) {
                vic = expired_way;
            } else {
                vic = set_rr_nopf_[nset] & (NOPF_WAYS - 1u);
                set_rr_nopf_[nset] = static_cast<uint8_t>((vic + 1u) & (NOPF_WAYS - 1u));
            }
        }

        auto& slot = set[vic];
        if (slot.valid()) {
            resolve_nopf_entry(slot);
        }

        slot.page_tag = ptag;
        slot.issue_q4 = static_cast<uint16_t>((ev.cycle >> 2) & 0xFFFFu);
        slot.h0 = h0;
        slot.h1 = h1;
        slot.h2 = h2;
        slot.h3 = h3;
        slot.trigger_off = static_cast<uint8_t>(ev.page_offset & 63u);
        slot.flags = static_cast<uint8_t>(
            NOPF_FLAG_VALID |
            (rl_bw_hi ? NOPF_FLAG_BW_HI : 0u) |
            (is_zeropc ? NOPF_FLAG_ZEROPC : 0u) |
            (has_delta ? NOPF_FLAG_HAS_DELTA : 0u));
    }

    // Ordered 4B-aligned first, then 1B-aligned -> zero compiler padding (exact 26,432 B)
    std::array<std::array<PageHistEntry, HIST_WAYS>, HIST_SETS> page_hist_{};         //  4,096 B
    std::array<std::array<EvalEntry, EVAL_WAYS>, EVAL_SETS> eval_tbl_{};              //  1,536 B
    std::array<std::array<NoPfEntry, NOPF_WAYS>, NOPF_SETS> nopf_tbl_{};              //    192 B
    ScalarState scalars_{};                                                           //     28 B
    std::array<std::array<std::array<int8_t, N_ACTIONS>, PC_TILE_SIZE>, PC_TILES> q_pc_{};         // 10,240 B
    std::array<std::array<std::array<int8_t, N_ACTIONS>, PCD_TILE_SIZE>, PC_TILES> q_pc_delta_{};  //  5,120 B
    std::array<std::array<std::array<int8_t, N_ACTIONS>, ZPC_TILE_SIZE>, ZPC_TILES> q_zeropc_{};   //  5,120 B
    std::array<uint8_t, HIST_SETS> set_rr_hist_{};                                    //     64 B
    std::array<uint8_t, EVAL_SETS> set_rr_eval_{};                                    //     32 B
    std::array<uint8_t, NOPF_SETS> set_rr_nopf_{};                                    //      4 B
};

static_assert(sizeof(RLTileOffsetSpecialist) == 26432,
              "RLTileOffsetSpecialist physical size must be exactly 26,432 B!");
static_assert(sizeof(RLTileOffsetSpecialist) == RLTileOffsetSpecialist::STORAGE_BYTES,
              "RLTileOffsetSpecialist physical size must match exact STORAGE_BYTES (26,432 B)!");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S4_RL_TILE_OFFSET_HPP
