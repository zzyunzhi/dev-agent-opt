#ifndef AGENT_L2C_S4_PC_MULTIDELTA_CYCLE_HPP
#define AGENT_L2C_S4_PC_MULTIDELTA_CYCLE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../types.hpp"

namespace agent_l2c_ns {

// Spec ID = 4 in CreditTracker.
// PC Multi-Delta Cycle Unroller & Signed-Q Intra-Page Contextual Predictor (10,832 bytes = 10.58 KB).
// Combines:
//  (1) PcHistTable (64x4 = 256 entries, 4,160 B): per-PC 4-delta history + period-1/2/3 cycle lock
//      with cross-page phase preservation & wraparound phase advance.
//  (2) Dual-Feature Signed-Q Tables (Table A: (PC, d0, d1) 512x4B + Table B: (PC, page_offset) 512x4B)
//      with explicit NO-PREFETCH competition via dynamic BW-pressure Q thresholds.
//  (3) ZeroPcCycleTable (16x4 = 64 entries, 1,552 B): page-indexed period-1/2/3 cycle & streak unroller
//      with 64-bit seen_mask for anonymous (ip == 0) L2 streams.
//  (4) EvalCache (256 direct-mapped entries, 1,024 B): self-contained closed-loop online reward/penalty
//      verifier wired to demand arrivals, L2 evictions, and age-out overwrites.
class PcMultiDeltaCycleSpecialist {
public:
    static constexpr const char* NAME = "s4_pc_multidelta_cycle";
    static constexpr uint8_t SPEC_ID = 4;

    static constexpr size_t PC_SETS = 64;
    static constexpr size_t PC_WAYS = 4;
    static constexpr size_t PC_ENTRIES = PC_SETS * PC_WAYS;  // 256

    static constexpr size_t Q_TABLE_SIZE = 512;

    static constexpr size_t ZP_SETS = 16;
    static constexpr size_t ZP_WAYS = 4;
    static constexpr size_t ZP_ENTRIES = ZP_SETS * ZP_WAYS;  // 64

    static constexpr size_t EVAL_SIZE = 256;

    // Table 1 entry: 16 bytes exact, zero padding
    struct PcHistEntry {
        uint32_t pc_tag = 0;         // 4 B: hashed PC tag
        uint32_t last_page_tag = 0;  // 4 B: hashed 4KB physical page tag
        int8_t d[4]{};               // 4 B: d[0]=most recent intra-page delta, d[1..3]=prev 3 deltas
        uint8_t last_offset = 0;     // 1 B: 0..63 cache-line offset within 4KB page
        uint8_t cyc_meta = 0;        // 1 B: [1:0]=locked_period, [5:2]=cycle_conf (0..15), [6]=has_prev_ctx, [7]=valid
        uint16_t prev_ctx = 0;       // 2 B: [8:0]=prev_idx_a (0..511), [14:9]=prev_offset (0..63), [15]=prev_valid

        bool valid() const { return (cyc_meta & 0x80u) != 0u; }
        bool has_prev_ctx() const { return (cyc_meta & 0x40u) != 0u; }
        uint8_t locked_period() const { return static_cast<uint8_t>(cyc_meta & 0x03u); }
        uint8_t cycle_conf() const { return static_cast<uint8_t>((cyc_meta >> 2) & 0x0Fu); }

        void set_valid(bool v) {
            if (v) cyc_meta |= 0x80u;
            else cyc_meta &= static_cast<uint8_t>(~0x80u);
        }
        void set_locked_period(uint8_t p) {
            cyc_meta = static_cast<uint8_t>((cyc_meta & 0xFCu) | (p & 0x03u));
        }
        void set_cycle_conf(uint8_t c) {
            const uint8_t clamped = std::min<uint8_t>(c, 15u);
            cyc_meta = static_cast<uint8_t>((cyc_meta & 0xC3u) | ((clamped & 0x0Fu) << 2));
        }

        bool prev_valid() const { return (prev_ctx & 0x8000u) != 0u; }
        uint16_t prev_idx_a() const { return static_cast<uint16_t>(prev_ctx & 0x01FFu); }
        uint8_t prev_offset() const { return static_cast<uint8_t>((prev_ctx >> 9) & 0x3Fu); }
        void set_prev_ctx(uint16_t idx_a, uint8_t off, bool v) {
            const uint32_t packed =
                (static_cast<uint32_t>(idx_a) & 0x01FFu) |
                ((static_cast<uint32_t>(off) & 0x3Fu) << 9) |
                (v ? 0x8000u : 0u);
            prev_ctx = static_cast<uint16_t>(packed);
            if (v) cyc_meta |= 0x40u;
            else cyc_meta &= static_cast<uint8_t>(~0x40u);
        }
    };
    static_assert(sizeof(PcHistEntry) == 16, "PcHistEntry must be exactly 16 bytes");

    // Table 2 & 3 entry: 4 bytes exact, zero padding
    struct ActionEntry {
        int8_t d0 = 0;  // Action slot 0 delta in [-63, +63]
        int8_t d1 = 0;  // Action slot 1 delta in [-63, +63]
        int8_t q0 = 0;  // Signed Q-score in [-16, +31]
        int8_t q1 = 0;  // Signed Q-score in [-16, +31]
    };
    static_assert(sizeof(ActionEntry) == 4, "ActionEntry must be exactly 4 bytes");

    // Table 4 entry: 24 bytes exact, zero padding
    struct ZeroPcCycleEntry {
        uint64_t seen_mask = 0;   // 8 B: 64-bit intra-4KB-page demanded line mask
        uint32_t page_tag = 0;    // 4 B: hashed 4KB physical page tag
        int8_t d[4]{};            // 4 B: recent intra-page deltas
        uint8_t last_offset = 0;  // 1 B: 0..63
        uint8_t cyc_meta = 0;     // 1 B: [1:0]=locked_period, [5:2]=cycle_conf (0..15), [7]=valid
        uint8_t seq_streak = 0;   // 1 B: consecutive constant small-stride count (0..15)
        uint8_t pf_frontier = 0;  // 1 B: last prefetched offset on page
        uint32_t last_cycle = 0;  // 4 B: cycle of last demand

        bool valid() const { return (cyc_meta & 0x80u) != 0u; }
        uint8_t locked_period() const { return static_cast<uint8_t>(cyc_meta & 0x03u); }
        uint8_t cycle_conf() const { return static_cast<uint8_t>((cyc_meta >> 2) & 0x0Fu); }

        void set_valid(bool v) {
            if (v) cyc_meta |= 0x80u;
            else cyc_meta &= static_cast<uint8_t>(~0x80u);
        }
        void set_locked_period(uint8_t p) {
            cyc_meta = static_cast<uint8_t>((cyc_meta & 0xFCu) | (p & 0x03u));
        }
        void set_cycle_conf(uint8_t c) {
            const uint8_t clamped = std::min<uint8_t>(c, 15u);
            cyc_meta = static_cast<uint8_t>((cyc_meta & 0xC3u) | ((clamped & 0x0Fu) << 2));
        }
    };
    static_assert(sizeof(ZeroPcCycleEntry) == 24, "ZeroPcCycleEntry must be exactly 24 bytes");

    // Table 5 entry: 4 bytes exact, zero padding
    struct EvalSlot {
        uint16_t cl_tag16 = 0;  // 2 B: 16-bit cache-line tag
        uint16_t meta = 0;      // 2 B: [8:0]=table_idx, [9]=table_sel, [10]=slot_sel,
                                //      [11]=valid, [12]=was_bw_hi, [15:13]=age_tick

        uint16_t table_idx() const { return static_cast<uint16_t>(meta & 0x01FFu); }
        uint8_t table_sel() const { return static_cast<uint8_t>((meta >> 9) & 1u); }
        uint8_t slot_sel() const { return static_cast<uint8_t>((meta >> 10) & 1u); }
        bool valid() const { return (meta & 0x0800u) != 0u; }
        bool was_bw_hi() const { return (meta & 0x1000u) != 0u; }
        uint8_t age_tick() const { return static_cast<uint8_t>((meta >> 13) & 0x07u); }

        void clear_valid() { meta &= static_cast<uint16_t>(~0x0800u); }
        void set(uint16_t tag16, uint16_t tidx, uint8_t tsel, uint8_t ssel,
                 bool bw_hi, uint8_t epoch) {
            cl_tag16 = tag16;
            const uint32_t packed =
                (static_cast<uint32_t>(tidx) & 0x01FFu) |
                ((static_cast<uint32_t>(tsel) & 1u) << 9) |
                ((static_cast<uint32_t>(ssel) & 1u) << 10) |
                0x0800u |
                (bw_hi ? 0x1000u : 0u) |
                ((static_cast<uint32_t>(epoch) & 0x07u) << 13);
            meta = static_cast<uint16_t>(packed);
        }
    };
    static_assert(sizeof(EvalSlot) == 4, "EvalSlot must be exactly 4 bytes");

    static constexpr size_t STORAGE_BYTES =
        PC_ENTRIES * sizeof(PcHistEntry) +        // 4,096 B
        PC_SETS * sizeof(uint8_t) +               //    64 B
        Q_TABLE_SIZE * sizeof(ActionEntry) +      // 2,048 B (Table A)
        Q_TABLE_SIZE * sizeof(ActionEntry) +      // 2,048 B (Table B)
        ZP_ENTRIES * sizeof(ZeroPcCycleEntry) +   // 1,536 B
        ZP_SETS * sizeof(uint8_t) +               //    16 B
        EVAL_SIZE * sizeof(EvalSlot);             // 1,024 B
    static_assert(STORAGE_BYTES == 10832,
                  "PcMultiDeltaCycleSpecialist must be exactly 10,832 bytes");

    PcMultiDeltaCycleSpecialist() { reset(); }

    void reset() {
        for (auto& e : pc_hist_) e = PcHistEntry{};
        for (auto& r : pc_rr_) r = 0u;
        for (auto& a : table_a_) a = ActionEntry{};
        for (auto& b : table_b_) b = ActionEntry{};
        for (auto& z : zp_table_) z = ZeroPcCycleEntry{};
        for (auto& r : zp_rr_) r = 0u;
        for (auto& s : eval_slots_) s = EvalSlot{};
    }

    // O(1) online reward check, multi-delta cycle lock/unroll, dual-feature signed-Q selection,
    // and zero-PC page-cycle path. Returns count of high-confidence s4 proposals
    // (bucket_id in {1, 3, 5, 7}).
    size_t operate(const AccessEvent& ev, uint8_t bw_pressure, bool bw_hi, ProposalList& out) {
        const uint8_t bp = std::min<uint8_t>(bw_pressure, 3u);
        const uint8_t cur_epoch = static_cast<uint8_t>((ev.cycle >> 10) & 0x07u);

        // Step A: Self-contained closed-loop reward check on EVERY L2 access
        check_eval_demand(ev.cl_addr, ev.cache_hit != 0);

        if (ev.ip == 0u) {
            return operate_zero_pc(ev, bp, out);
        }

        return operate_pc(ev, bp, bw_hi, cur_epoch, out);
    }

    // Called from agent_l2c::prefetcher_cache_fill when an L2 line is evicted.
    void on_evict_l2(uint64_t evicted_cl) {
        if (evicted_cl == 0u) return;

        // 1. Penalize unused Q-table prefetch immediately on L2 eviction
        const uint64_t ch = hash64(evicted_cl);
        auto& slot = eval_slots_[static_cast<size_t>(ch & (EVAL_SIZE - 1u))];
        const uint16_t evict_tag = static_cast<uint16_t>((ch >> 8) & 0xFFFFu);
        if (slot.valid() && slot.cl_tag16 == evict_tag) {
            const int32_t pen = slot.was_bw_hi() ? -4 : -3;
            adjust_q(slot.table_idx(), slot.table_sel(), slot.slot_sel(), pen);
            slot.clear_valid();
        }

        // 2. Clear evicted line from ZeroPcCycleTable seen_mask so future passes can re-prefetch
        const uint64_t page = evicted_cl >> 6;
        const uint8_t off = static_cast<uint8_t>(evicted_cl & 63u);
        const uint64_t ph = hash_page(page);
        const size_t set_base = static_cast<size_t>(ph & (ZP_SETS - 1u)) * ZP_WAYS;
        const uint32_t ptag = make_page_tag(ph);
        for (size_t w = 0; w < ZP_WAYS; ++w) {
            auto& z = zp_table_[set_base + w];
            if (z.valid() && z.page_tag == ptag) {
                z.seen_mask &= ~(uint64_t{1} << off);
                return;
            }
        }
    }

private:
    static uint64_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static uint64_t hash_page(uint64_t page) {
        page ^= page >> 17;
        page *= 0xbf58476d1ce4e5b9ULL;
        page ^= page >> 31;
        return page;
    }

    static uint32_t make_page_tag(uint64_t page_hash) {
        return static_cast<uint32_t>(page_hash >> 4);
    }

    static int8_t clamp_q(int32_t v) {
        return static_cast<int8_t>(std::clamp<int32_t>(v, -16, 31));
    }

    static uint16_t make_idx_a(uint32_t pc_hash9, int8_t d0, int8_t d1) {
        const uint32_t ud0 = static_cast<uint32_t>(static_cast<uint8_t>(d0) & 0x7Fu);
        const uint32_t ud1 = static_cast<uint32_t>(static_cast<uint8_t>(d1) & 0x7Fu);
        return static_cast<uint16_t>((pc_hash9 ^ ((ud0 * 13u) ^ (ud1 * 3u))) & (Q_TABLE_SIZE - 1u));
    }

    static uint16_t make_idx_b(uint32_t pc_hash9, uint8_t page_offset) {
        return static_cast<uint16_t>(
            (pc_hash9 ^ (static_cast<uint32_t>(page_offset & 63u) * 7u)) & (Q_TABLE_SIZE - 1u));
    }

    static bool is_cycle_consistent(uint8_t lp, const int8_t d[4], bool allow_unit_p1) {
        if (lp == 2u) {
            return (d[0] == d[2] && d[1] == d[3] && d[0] != d[1] && d[0] != 0 && d[1] != 0);
        }
        if (lp == 3u) {
            return (d[0] == d[3] && d[0] != 0 && d[1] != 0 && d[2] != 0 &&
                    !(d[0] == d[1] && d[1] == d[2]));
        }
        if (lp == 1u) {
            const int ad0 = std::abs(static_cast<int>(d[0]));
            const bool mag_ok = allow_unit_p1 ? (ad0 >= 1 && ad0 <= 4) : (ad0 >= 2);
            return (d[0] == d[1] && d[0] == d[2] && mag_ok);
        }
        return false;
    }

    static void shift_delta(int8_t d[4], int8_t nd) {
        d[3] = d[2];
        d[2] = d[1];
        d[1] = d[0];
        d[0] = nd;
    }

    static void update_cycle_detector(int8_t d[4], uint8_t& lp, uint8_t& cc, bool allow_unit_p1) {
        const int8_t d0 = d[0];
        const int8_t d1 = d[1];
        const int8_t d2 = d[2];
        const int8_t d3 = d[3];
        const int ad0 = std::abs(static_cast<int>(d0));

        if (d0 == d2 && d1 == d3 && d0 != d1 && d0 != 0 && d1 != 0) {
            if (lp == 2u) {
                cc = std::min<uint8_t>(15u, static_cast<uint8_t>(cc + 2u));
            } else if (lp == 0u || cc <= 4u) {
                lp = 2u;
                cc = 3u;
            } else {
                cc = (cc > 1u) ? static_cast<uint8_t>(cc - 2u) : 0u;
                if (cc == 0u) lp = 0u;
            }
        } else if (d0 == d3 && d0 != 0 && d1 != 0 && d2 != 0 && !(d0 == d1 && d1 == d2)) {
            if (lp == 3u) {
                cc = std::min<uint8_t>(15u, static_cast<uint8_t>(cc + 2u));
            } else if (lp == 0u || cc <= 4u) {
                lp = 3u;
                cc = 2u;
            } else {
                cc = (cc > 1u) ? static_cast<uint8_t>(cc - 2u) : 0u;
                if (cc == 0u) lp = 0u;
            }
        } else if (d0 == d1 && d0 == d2 && (allow_unit_p1 ? (ad0 >= 1 && ad0 <= 4) : (ad0 >= 2))) {
            if (lp == 1u) {
                cc = std::min<uint8_t>(15u, static_cast<uint8_t>(cc + 1u));
            } else if (lp == 0u || cc <= 4u) {
                lp = 1u;
                cc = allow_unit_p1 ? 3u : 2u;
            } else {
                cc = (cc > 1u) ? static_cast<uint8_t>(cc - 2u) : 0u;
                if (cc == 0u) lp = 0u;
            }
        } else {
            cc = (cc > 1u) ? static_cast<uint8_t>(cc - 2u) : 0u;
            if (cc == 0u) lp = 0u;
        }
    }

    static bool emit_proposal(ProposalList& out, uint64_t pf_cl, uint8_t bucket_id,
                              bool fill_l2, uint8_t priority) {
        if (pf_cl == 0u) return false;
        for (size_t i = 0; i < out.count; ++i) {
            if (out.items[i].pf_cl_addr == pf_cl) {
                // Upgrade low-priority proposals from other specialists when s4 has high confidence
                // so a noisy low-accuracy bucket cannot suppress s4's locked cycle / high-Q signal.
                if (priority >= 175u && out.items[i].priority <= 155u) {
                    out.items[i].specialist_id = SPEC_ID;
                    out.items[i].bucket_id = bucket_id;
                    out.items[i].fill_l2 = fill_l2;
                    out.items[i].priority = priority;
                    return true;
                }
                if (priority > out.items[i].priority) {
                    out.items[i].priority = priority;
                    out.items[i].fill_l2 = out.items[i].fill_l2 || fill_l2;
                }
                return false;
            }
        }
        return out.push(pf_cl, SPEC_ID, bucket_id, fill_l2, priority);
    }

    void adjust_q(uint16_t table_idx, uint8_t table_sel, uint8_t slot_sel, int32_t dq) {
        auto& ae = (table_sel == 0u)
            ? table_a_[table_idx & (Q_TABLE_SIZE - 1u)]
            : table_b_[table_idx & (Q_TABLE_SIZE - 1u)];
        if (slot_sel == 0u) {
            if (ae.d0 != 0) ae.q0 = clamp_q(static_cast<int32_t>(ae.q0) + dq);
        } else {
            if (ae.d1 != 0) ae.q1 = clamp_q(static_cast<int32_t>(ae.q1) + dq);
        }
    }

    void check_eval_demand(uint64_t cl_addr, bool cache_hit) {
        const uint64_t ch = hash64(cl_addr);
        auto& slot = eval_slots_[static_cast<size_t>(ch & (EVAL_SIZE - 1u))];
        const uint16_t expected_tag = static_cast<uint16_t>((ch >> 8) & 0xFFFFu);
        if (slot.valid() && slot.cl_tag16 == expected_tag) {
            const int32_t reward = cache_hit ? 4 : 3;
            adjust_q(slot.table_idx(), slot.table_sel(), slot.slot_sel(), reward);
            slot.clear_valid();
        }
    }

    void record_eval(uint64_t pf_cl, uint16_t tidx, uint8_t tsel, uint8_t ssel,
                     bool bw_hi, uint8_t cur_epoch) {
        const uint64_t ch = hash64(pf_cl);
        auto& slot = eval_slots_[static_cast<size_t>(ch & (EVAL_SIZE - 1u))];
        const uint16_t tag16 = static_cast<uint16_t>((ch >> 8) & 0xFFFFu);

        if (slot.valid()) {
            if (slot.cl_tag16 == tag16) {
                return;  // Already tracking this exact pending prefetch
            }
            const uint8_t age = static_cast<uint8_t>((cur_epoch - slot.age_tick()) & 0x07u);
            if (age >= 2u) {
                // Occupied for >= 2 epochs without demand -> useless prefetch
                const int32_t pen = slot.was_bw_hi() ? -4 : -2;
                adjust_q(slot.table_idx(), slot.table_sel(), slot.slot_sel(), pen);
            }
        }
        slot.set(tag16, tidx, tsel, ssel, bw_hi, cur_epoch);
    }

    static void update_action_table(ActionEntry& ae, int8_t delta) {
        if (delta == 0) return;
        if (ae.d0 == delta) {
            ae.q0 = clamp_q(static_cast<int32_t>(ae.q0) + 2);
            return;
        }
        if (ae.d1 == delta) {
            ae.q1 = clamp_q(static_cast<int32_t>(ae.q1) + 2);
            return;
        }
        if (ae.d0 == 0) {
            ae.d0 = delta;
            ae.q0 = 2;
            return;
        }
        if (ae.d1 == 0) {
            ae.d1 = delta;
            ae.q1 = 2;
            return;
        }
        // Both slots occupied with other deltas: decay weaker slot, replace if <= 0.
        // Never swap slots 0/1 so pending EvalSlot indices remain valid.
        if (ae.q0 <= ae.q1) {
            const int8_t old_q = ae.q0;
            ae.q0 = clamp_q(static_cast<int32_t>(ae.q0) - 1);
            if (ae.q0 <= 0) {
                ae.d0 = delta;
                ae.q0 = (old_q <= -4) ? 0 : 2;
            }
        } else {
            const int8_t old_q = ae.q1;
            ae.q1 = clamp_q(static_cast<int32_t>(ae.q1) - 1);
            if (ae.q1 <= 0) {
                ae.d1 = delta;
                ae.q1 = (old_q <= -4) ? 0 : 2;
            }
        }
    }

    // Step B & C: Non-Zero PC update, period-K cycle unrolling, and dual-feature signed-Q selection
    size_t operate_pc(const AccessEvent& ev, uint8_t bp, bool bw_hi,
                      uint8_t cur_epoch, ProposalList& out) {
        const uint64_t ph = hash64(ev.ip);
        const size_t set_idx = static_cast<size_t>(ph & (PC_SETS - 1u));
        const size_t set_base = set_idx * PC_WAYS;
        const uint32_t pc_tag = static_cast<uint32_t>(ph >> 6);
        const uint32_t pc_hash9 = static_cast<uint32_t>((ph >> 12) & 0x1FFu);

        const uint64_t pgh = hash_page(ev.page);
        const uint32_t cur_page_tag = make_page_tag(pgh);
        const uint8_t cur_off = static_cast<uint8_t>(ev.page_offset & 63u);

        size_t hit_way = PC_WAYS;
        for (size_t w = 0; w < PC_WAYS; ++w) {
            const auto& e = pc_hist_[set_base + w];
            if (e.valid() && e.pc_tag == pc_tag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way == PC_WAYS) {
            // Allocate invalid way, else lowest cycle_conf starting from round-robin pointer
            size_t vic = PC_WAYS;
            for (size_t w = 0; w < PC_WAYS; ++w) {
                if (!pc_hist_[set_base + w].valid()) {
                    vic = w;
                    break;
                }
            }
            if (vic == PC_WAYS) {
                const size_t start = static_cast<size_t>(pc_rr_[set_idx] & (PC_WAYS - 1u));
                vic = start;
                uint8_t min_conf = pc_hist_[set_base + start].cycle_conf();
                for (size_t k = 1; k < PC_WAYS; ++k) {
                    const size_t w = (start + k) & (PC_WAYS - 1u);
                    const uint8_t c = pc_hist_[set_base + w].cycle_conf();
                    if (c < min_conf) {
                        min_conf = c;
                        vic = w;
                    }
                }
                pc_rr_[set_idx] = static_cast<uint8_t>((pc_rr_[set_idx] + 1u) & (PC_WAYS - 1u));
            }

            auto& e = pc_hist_[set_base + vic];
            e = PcHistEntry{};
            e.pc_tag = pc_tag;
            e.last_page_tag = cur_page_tag;
            e.last_offset = cur_off;
            e.set_valid(true);
            hit_way = vic;
        } else {
            auto& e = pc_hist_[set_base + hit_way];
            const bool same_page = (e.last_page_tag == cur_page_tag);
            if (same_page) {
                const int32_t delta = static_cast<int32_t>(cur_off) - static_cast<int32_t>(e.last_offset);
                if (delta == 0) {
                    return 0u;  // Repeat access to same cache line: preserve state & avoid duplicate issue
                }
                const int8_t d8 = static_cast<int8_t>(delta);

                // 1. Supervised correlation update on previous same-page context
                if (e.prev_valid()) {
                    const uint16_t prev_idx_a = e.prev_idx_a();
                    const uint16_t prev_idx_b = make_idx_b(pc_hash9, e.prev_offset());
                    update_action_table(table_a_[prev_idx_a], d8);
                    update_action_table(table_b_[prev_idx_b], d8);
                }

                // 2. Shift delta history & update period-K cycle detector
                shift_delta(e.d, d8);
                uint8_t lp = e.locked_period();
                uint8_t cc = e.cycle_conf();
                update_cycle_detector(e.d, lp, cc, false);
                e.set_locked_period(lp);
                e.set_cycle_conf(cc);
                e.last_offset = cur_off;
            } else {
                // Cross-page transition: preserve locked_period & d[0..3]!
                // On contiguous loop wraparound into a new randomized physical page, advance cycle phase
                // when exact wraparound offset matches so period-2/3 stays 100% phase-locked.
                const uint8_t lp = e.locked_period();
                uint8_t cc = e.cycle_conf();
                if (lp == 2u && is_cycle_consistent(2u, e.d, false)) {
                    const int32_t next_pos = static_cast<int32_t>(e.last_offset) + static_cast<int32_t>(e.d[1]);
                    if ((next_pos < 0 || next_pos >= 64) &&
                        (static_cast<uint8_t>(next_pos & 63) == cur_off)) {
                        shift_delta(e.d, e.d[1]);
                    }
                } else if (lp == 3u && is_cycle_consistent(3u, e.d, false)) {
                    const int32_t next_pos1 = static_cast<int32_t>(e.last_offset) + static_cast<int32_t>(e.d[2]);
                    if ((next_pos1 < 0 || next_pos1 >= 64) &&
                        (static_cast<uint8_t>(next_pos1 & 63) == cur_off)) {
                        shift_delta(e.d, e.d[2]);
                    } else {
                        const int32_t next_pos2 = next_pos1 + static_cast<int32_t>(e.d[1]);
                        if ((next_pos2 < 0 || next_pos2 >= 64) &&
                            (static_cast<uint8_t>(next_pos2 & 63) == cur_off)) {
                            const int8_t s1 = e.d[2];
                            const int8_t s2 = e.d[1];
                            shift_delta(e.d, s1);
                            shift_delta(e.d, s2);
                        }
                    }
                }
                if (cc > 6u) {
                    e.set_cycle_conf(static_cast<uint8_t>(cc - 1u));
                }
                e.last_page_tag = cur_page_tag;
                e.last_offset = cur_off;
            }
        }

        auto& e = pc_hist_[set_base + hit_way];
        const uint16_t cur_idx_a = make_idx_a(pc_hash9, e.d[0], e.d[1]);
        const uint16_t cur_idx_b = make_idx_b(pc_hash9, cur_off);
        e.set_prev_ctx(cur_idx_a, cur_off, true);

        size_t hiconf_emitted = 0u;
        uint64_t path1_mask = 0ULL;
        size_t path1_emitted = 0u;

        // ---------------------------------------------------------------------
        // Step C, Path 1: Locked Period-2 / Period-3 / Compound-Stride Unroller
        // ---------------------------------------------------------------------
        const uint8_t lp = e.locked_period();
        const uint8_t cc = e.cycle_conf();
        const bool p1_trigger =
            ((lp == 2u && cc >= 3u) ||
             (lp == 3u && cc >= 3u) ||
             (lp == 1u && cc >= 4u)) &&
            is_cycle_consistent(lp, e.d, false);

        if (p1_trigger) {
            uint8_t max_steps = 0u;
            if (bp == 0u) {
                max_steps = (cc >= 6u) ? 6u : 4u;
            } else if (bp == 1u) {
                max_steps = (cc >= 6u) ? 4u : 2u;
            } else if (bp == 2u) {
                max_steps = (cc >= 6u) ? 3u : ((cc >= 4u) ? 1u : 0u);
            } else {
                max_steps = (cc >= 8u) ? 2u : ((cc >= 6u) ? 1u : 0u);
            }

            int32_t cum_delta = 0;
            const int8_t p3[3] = {e.d[2], e.d[1], e.d[0]};
            for (uint8_t step = 1u; step <= max_steps; ++step) {
                int8_t step_d = 0;
                if (lp == 2u) {
                    step_d = ((step & 1u) != 0u) ? e.d[1] : e.d[0];
                } else if (lp == 3u) {
                    step_d = p3[(step - 1u) % 3u];
                } else {
                    step_d = e.d[0];
                }
                cum_delta += static_cast<int32_t>(step_d);
                if (cum_delta == 0) break;  // Oscillating cycle returned to current line

                const int32_t target_off = static_cast<int32_t>(cur_off) + cum_delta;
                if (target_off < 0 || target_off >= 64) break;  // STRICT 4KB physical page boundary!

                const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(target_off);
                if ((pf_cl >> 6) != ev.page) break;

                const uint8_t bkt = (step == 1u)
                    ? ((cc >= 5u) ? 3u : 2u)
                    : ((cc >= 5u) ? 7u : 6u);
                const bool fill_l2 = (cc >= 5u && bp <= 2u);
                const uint8_t base_prio = (cc >= 5u) ? 185u : 155u;
                const uint8_t prio = static_cast<uint8_t>(base_prio - std::min<uint8_t>(step - 1u, 5u) * 2u);

                if (emit_proposal(out, pf_cl, bkt, fill_l2, prio)) {
                    ++path1_emitted;
                    if (bkt == 3u || bkt == 7u) ++hiconf_emitted;
                } else if (bkt == 3u || bkt == 7u) {
                    ++hiconf_emitted;
                }
                path1_mask |= (uint64_t{1} << target_off);
            }
        }

        // ---------------------------------------------------------------------
        // Step C, Path 2: Pythia-Style Dual-Feature Signed-Q Action Selection
        // ---------------------------------------------------------------------
        if (path1_emitted > 0u && bp >= 2u) {
            return hiconf_emitted;  // Preserve BW when locked cycle already covers this PC
        }

        static constexpr int16_t MIN_Q[4] = {5, 7, 10, 14};
        static constexpr int16_t L2_Q[4]  = {10, 12, 16, 20};
        const int16_t min_q = (path1_emitted > 0u) ? L2_Q[bp] : MIN_Q[bp];
        const int16_t l2_q  = L2_Q[bp];

        struct QCand {
            int8_t delta = 0;
            int16_t score = 0;
            uint16_t tidx = 0;
            uint8_t tsel = 0;
            uint8_t ssel = 0;
            int8_t own_q = -128;
        };
        std::array<QCand, 4> cands{};
        size_t n_cands = 0u;

        auto add_cand = [&](int8_t delta, int8_t q, uint8_t tsel, uint16_t tidx, uint8_t ssel) {
            if (delta == 0) return;
            for (size_t i = 0; i < n_cands; ++i) {
                if (cands[i].delta == delta) {
                    cands[i].score = static_cast<int16_t>(cands[i].score + q);
                    if (q > cands[i].own_q || (q == cands[i].own_q && ((ev.cycle & 1u) != 0u))) {
                        cands[i].tidx = tidx;
                        cands[i].tsel = tsel;
                        cands[i].ssel = ssel;
                        cands[i].own_q = q;
                    }
                    return;
                }
            }
            if (n_cands < 4u) {
                cands[n_cands++] = {delta, static_cast<int16_t>(q), tidx, tsel, ssel, q};
            }
        };

        const auto& ea = table_a_[cur_idx_a];
        const auto& eb = table_b_[cur_idx_b];
        add_cand(ea.d0, ea.q0, 0u, cur_idx_a, 0u);
        add_cand(ea.d1, ea.q1, 0u, cur_idx_a, 1u);
        add_cand(eb.d0, eb.q0, 1u, cur_idx_b, 0u);
        add_cand(eb.d1, eb.q1, 1u, cur_idx_b, 1u);

        // Sort up to 4 candidates descending by combined Q-score
        for (size_t i = 0; i < n_cands; ++i) {
            for (size_t j = i + 1; j < n_cands; ++j) {
                if (cands[j].score > cands[i].score) {
                    std::swap(cands[i], cands[j]);
                }
            }
        }

        const size_t max_q_emit = (bp <= 1u) ? 2u : 1u;
        size_t q_emitted = 0u;
        for (size_t i = 0; i < n_cands && q_emitted < max_q_emit; ++i) {
            const auto& c = cands[i];
            if (c.score < min_q) break;  // Explicit NO-PREFETCH wins!

            const int32_t target_off = static_cast<int32_t>(cur_off) + static_cast<int32_t>(c.delta);
            if (target_off < 0 || target_off >= 64) continue;  // STRICT 4KB page invariant
            if ((path1_mask & (uint64_t{1} << target_off)) != 0ULL) continue;

            const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(target_off);
            if ((pf_cl >> 6) != ev.page) continue;

            const bool hi_q = (c.score >= l2_q);
            const uint8_t bkt = hi_q ? 1u : 0u;
            const bool fill_l2 = hi_q;
            const uint8_t prio = hi_q ? 175u : 140u;

            emit_proposal(out, pf_cl, bkt, fill_l2, prio);
            record_eval(pf_cl, c.tidx, c.tsel, c.ssel, bw_hi, cur_epoch);
            ++q_emitted;
            if (hi_q) ++hiconf_emitted;
        }

        return hiconf_emitted;
    }

    // Step D: Zero-PC (ev.ip == 0) page-indexed cycle & streak detector/unroller
    size_t operate_zero_pc(const AccessEvent& ev, uint8_t bp, ProposalList& out) {
        const uint64_t ph = hash_page(ev.page);
        const size_t set_idx = static_cast<size_t>(ph & (ZP_SETS - 1u));
        const size_t set_base = set_idx * ZP_WAYS;
        const uint32_t ptag = make_page_tag(ph);
        const uint8_t cur_off = static_cast<uint8_t>(ev.page_offset & 63u);
        const uint32_t now32 = static_cast<uint32_t>(ev.cycle);

        size_t hit_way = ZP_WAYS;
        for (size_t w = 0; w < ZP_WAYS; ++w) {
            const auto& z = zp_table_[set_base + w];
            if (z.valid() && z.page_tag == ptag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way == ZP_WAYS) {
            size_t vic = ZP_WAYS;
            for (size_t w = 0; w < ZP_WAYS; ++w) {
                if (!zp_table_[set_base + w].valid()) {
                    vic = w;
                    break;
                }
            }
            if (vic == ZP_WAYS) {
                const size_t start = static_cast<size_t>(zp_rr_[set_idx] & (ZP_WAYS - 1u));
                vic = start;
                uint8_t min_conf = zp_table_[set_base + start].cycle_conf();
                for (size_t k = 1; k < ZP_WAYS; ++k) {
                    const size_t w = (start + k) & (ZP_WAYS - 1u);
                    const uint8_t c = zp_table_[set_base + w].cycle_conf();
                    if (c < min_conf) {
                        min_conf = c;
                        vic = w;
                    }
                }
                zp_rr_[set_idx] = static_cast<uint8_t>((zp_rr_[set_idx] + 1u) & (ZP_WAYS - 1u));
            }
            auto& z = zp_table_[set_base + vic];
            z = ZeroPcCycleEntry{};
            z.seen_mask = (uint64_t{1} << cur_off);
            z.page_tag = ptag;
            z.last_offset = cur_off;
            z.set_valid(true);
            z.last_cycle = now32;
            return 0u;
        }

        auto& z = zp_table_[set_base + hit_way];
        const uint64_t off_bit = uint64_t{1} << cur_off;
        if (ev.cache_hit == 0 && (z.seen_mask & off_bit) != 0ULL &&
            __builtin_popcountll(z.seen_mask) >= 4) {
            // New pass over this 4KB page after L2 eviction
            z.seen_mask = off_bit;
            z.last_offset = cur_off;
            z.seq_streak = 0u;
            z.last_cycle = now32;
            return 0u;
        }

        z.seen_mask |= off_bit;
        z.last_cycle = now32;
        const int32_t delta = static_cast<int32_t>(cur_off) - static_cast<int32_t>(z.last_offset);
        z.last_offset = cur_off;
        if (delta == 0) return 0u;

        const int8_t d8 = static_cast<int8_t>(delta);
        const int8_t prev_d0 = z.d[0];
        shift_delta(z.d, d8);

        const int ad = std::abs(delta);
        if (ad >= 1 && ad <= 4 && d8 == prev_d0) {
            if (z.seq_streak < 15u) ++z.seq_streak;
        } else if (z.seq_streak > 0u) {
            --z.seq_streak;
        }

        uint8_t lp = z.locked_period();
        uint8_t cc = z.cycle_conf();
        update_cycle_detector(z.d, lp, cc, true);
        z.set_locked_period(lp);
        z.set_cycle_conf(cc);

        const bool cyc_ok = (cc >= 3u) && is_cycle_consistent(lp, z.d, true);
        const bool seq_ok = (z.seq_streak >= 3u && z.d[0] == z.d[1] &&
                             std::abs(static_cast<int>(z.d[0])) >= 1 &&
                             std::abs(static_cast<int>(z.d[0])) <= 4);
        if (!cyc_ok && !seq_ok) return 0u;

        const uint8_t eff_period = cyc_ok ? lp : 1u;
        const uint8_t eff_conf = cyc_ok ? cc : z.seq_streak;

        uint8_t max_steps = 0u;
        if (bp == 0u) {
            max_steps = (eff_conf >= 5u) ? 4u : 3u;
        } else if (bp == 1u) {
            max_steps = (eff_conf >= 5u) ? 3u : 2u;
        } else if (bp == 2u) {
            max_steps = (eff_conf >= 5u) ? 2u : 1u;
        } else {
            max_steps = (eff_conf >= 7u) ? 1u : 0u;
        }
        if (max_steps == 0u) return 0u;

        size_t hiconf_emitted = 0u;
        int32_t cum_delta = 0;
        const int8_t p3[3] = {z.d[2], z.d[1], z.d[0]};
        for (uint8_t step = 1u; step <= max_steps; ++step) {
            int8_t step_d = 0;
            if (eff_period == 2u) {
                step_d = ((step & 1u) != 0u) ? z.d[1] : z.d[0];
            } else if (eff_period == 3u) {
                step_d = p3[(step - 1u) % 3u];
            } else {
                step_d = z.d[0];
            }
            cum_delta += static_cast<int32_t>(step_d);
            if (cum_delta == 0) break;

            const int32_t target_off = static_cast<int32_t>(cur_off) + cum_delta;
            if (target_off < 0 || target_off >= 64) break;  // STRICT 4KB physical page invariant!
            if ((z.seen_mask & (uint64_t{1} << target_off)) != 0ULL) continue;

            const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(target_off);
            if ((pf_cl >> 6) != ev.page) break;

            const uint8_t bkt = (eff_conf >= 5u) ? 5u : 4u;
            const bool fill_l2 = (eff_conf >= 5u && bp <= 2u);
            const uint8_t prio = (eff_conf >= 5u)
                ? static_cast<uint8_t>(182u - (step - 1u) * 3u)
                : static_cast<uint8_t>(152u - (step - 1u) * 3u);

            if (emit_proposal(out, pf_cl, bkt, fill_l2, prio)) {
                if (bkt == 5u) ++hiconf_emitted;
            } else if (bkt == 5u) {
                ++hiconf_emitted;
            }
            z.pf_frontier = static_cast<uint8_t>(target_off);
        }

        return hiconf_emitted;
    }

    // Members ordered by alignment descending -> zero padding, exact sizeof == 10,832 B
    std::array<ZeroPcCycleEntry, ZP_ENTRIES> zp_table_{};  // 1,536 B (align 8)
    std::array<PcHistEntry, PC_ENTRIES> pc_hist_{};        // 4,096 B (align 4)
    std::array<EvalSlot, EVAL_SIZE> eval_slots_{};         // 1,024 B (align 2)
    std::array<ActionEntry, Q_TABLE_SIZE> table_a_{};      // 2,048 B (align 1)
    std::array<ActionEntry, Q_TABLE_SIZE> table_b_{};      // 2,048 B (align 1)
    std::array<uint8_t, PC_SETS> pc_rr_{};                 //    64 B (align 1)
    std::array<uint8_t, ZP_SETS> zp_rr_{};                 //    16 B (align 1)
};

static_assert(sizeof(PcMultiDeltaCycleSpecialist) == PcMultiDeltaCycleSpecialist::STORAGE_BYTES,
              "PcMultiDeltaCycleSpecialist sizeof must match STORAGE_BYTES exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S4_PC_MULTIDELTA_CYCLE_HPP
