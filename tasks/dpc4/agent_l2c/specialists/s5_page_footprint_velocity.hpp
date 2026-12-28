#ifndef AGENT_L2C_S5_PAGE_FOOTPRINT_VELOCITY_HPP
#define AGENT_L2C_S5_PAGE_FOOTPRINT_VELOCITY_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../types.hpp"

namespace agent_l2c_ns {

// Spec ID = 5 in CreditTracker.
// Zero-PC-Immune Page Spatial Footprint & Arrival-Velocity Lead Specialist (12,304 bytes).
// Combines:
//  (1) Active Page Accumulation Table (APAT: 64 sets x 4 ways = 256 active 4KB pages)
//      tracking exact 64-bit demand/prefetched masks, dominant intra-page stride, and
//      per-page inter-access arrival velocity (EWMA cycles/step) for exact timeliness lead.
//  (2) Zero-PC-Immune Spatial Footprint Pattern Table (SFPT: 128 sets x 2 ways = 256 entries)
//      learning Jaccard-verified 64-bit intra-4KB-page bitmasks keyed by (PC, first_off) or
//      (first_off, first_delta) when ip == 0 (100% invariant to randomized physical pages).
//  (3) Cross-specialist intra-page duplicate suppression & L2 eviction coherency hooks.
class PageFootprintVelocitySpecialist {
public:
    static constexpr const char* NAME = "page_footprint_velocity";
    static constexpr uint8_t SPEC_ID = 5;

    static constexpr size_t APAT_SETS = 64;
    static constexpr size_t APAT_WAYS = 4;
    static constexpr size_t SFPT_SETS = 128;
    static constexpr size_t SFPT_WAYS = 2;

    struct ActivePage {
        uint64_t demand_mask = 0;       // 8 B: exact 64-bit bitmask of demanded lines 0..63 on this page
        uint64_t prefetched_mask = 0;   // 8 B: exact 64-bit bitmask of lines already prefetched on this page
        uint32_t page_tag = 0;          // 4 B: hashed ev.page
        uint32_t last_cycle = 0;        // 4 B: cycle of last demand on this page
        uint16_t ema_step_cycles = 64;  // 2 B: per-page EWMA inter-access cycles (clamped 4..4095)
        uint8_t first_off = 0;          // 1 B: [5:0]=entry offset 0..63, [6]=sfpt_replayed, [7]=valid
        uint8_t last_off = 0;           // 1 B: [5:0]=latest offset 0..63, [6]=is_zero_pc, [7]=has_first_delta
        int8_t dom_stride = 0;          // 1 B: dominant signed intra-page stride (-32..+32)
        uint8_t stride_conf_lru = 0;    // 1 B: [3:0]=stride_conf (0..15), [7:4]=lru_nibble
        int8_t first_delta = 0;         // 1 B: first signed delta on this page (zero-PC SFPT disambiguator)
        uint8_t trig_pc_hash = 0;       // 1 B: folded 8-bit trigger PC hash (0 when ip==0)

        bool valid() const { return (first_off & 0x80u) != 0u; }
        bool sfpt_replayed() const { return (first_off & 0x40u) != 0u; }
        uint8_t entry_offset() const { return static_cast<uint8_t>(first_off & 0x3Fu); }
        bool has_first_delta() const { return (last_off & 0x80u) != 0u; }
        bool is_zero_pc() const { return (last_off & 0x40u) != 0u; }
        uint8_t latest_offset() const { return static_cast<uint8_t>(last_off & 0x3Fu); }
        uint8_t stride_conf() const { return static_cast<uint8_t>(stride_conf_lru & 0x0Fu); }
        uint8_t lru() const { return static_cast<uint8_t>((stride_conf_lru >> 4) & 0x0Fu); }

        void set_stride_conf(uint8_t c) {
            stride_conf_lru = static_cast<uint8_t>((stride_conf_lru & 0xF0u) | (c & 0x0Fu));
        }
        void set_lru(uint8_t l) {
            stride_conf_lru = static_cast<uint8_t>((stride_conf_lru & 0x0Fu) | ((l & 0x0Fu) << 4));
        }
        void set_latest_offset(uint8_t off) {
            last_off = static_cast<uint8_t>((last_off & 0xC0u) | (off & 0x3Fu));
        }
    };
    static_assert(sizeof(ActivePage) == 32, "ActivePage must be exactly 32 bytes");

    struct FootprintEntry {
        uint64_t bitmask = 0;    // 8 B: full 64-bit intra-4KB-page spatial footprint
        uint32_t ctx_tag = 0;    // 4 B: tag of (PC, first_off) or (first_off, first_delta) for ip==0
        uint8_t conf = 0;        // 1 B: 0..15 saturating Jaccard-verified confidence
        uint8_t popcnt = 0;      // 1 B: popcount(bitmask) 0..64
        int8_t init_delta = 0;   // 1 B: initial page travel direction/stride
        uint8_t lru_flags = 0;   // 1 B: [0]=valid, [1]=zero_pc_key, [7:4]=lru_nibble

        bool valid() const { return (lru_flags & 0x01u) != 0u; }
        bool zero_pc_key() const { return (lru_flags & 0x02u) != 0u; }
        uint8_t lru() const { return static_cast<uint8_t>((lru_flags >> 4) & 0x0Fu); }
        void set_lru(uint8_t l) {
            lru_flags = static_cast<uint8_t>((lru_flags & 0x0Fu) | ((l & 0x0Fu) << 4));
        }
    };
    static_assert(sizeof(FootprintEntry) == 16, "FootprintEntry must be exactly 16 bytes");

    struct GlobalDensityStats {
        uint16_t ema_popcnt_q4 = 128;  // 2 B: Q4.4 EWMA of evicted page popcount (init 8.0)
        uint16_t ema_seq_q8 = 64;      // 2 B: Q0.8 EWMA of dense |first_delta|==1 pages
        uint32_t evicted_pages = 0;    // 4 B
        uint32_t lru_tick = 0;         // 4 B
        uint32_t avg_fill_lat = 100;   // 4 B
    };
    static_assert(sizeof(GlobalDensityStats) == 16, "GlobalDensityStats must be exactly 16 bytes");

    static constexpr size_t STORAGE_BYTES =
        APAT_SETS * APAT_WAYS * sizeof(ActivePage) +     // 8,192 bytes
        SFPT_SETS * SFPT_WAYS * sizeof(FootprintEntry) + // 4,096 bytes
        sizeof(GlobalDensityStats);                      //    16 bytes
    static_assert(STORAGE_BYTES == 12304, "PageFootprintVelocitySpecialist must be exactly 12,304 bytes");

    PageFootprintVelocitySpecialist() { reset(); }

    void reset() {
        for (auto& set : apat_) {
            for (size_t w = 0; w < APAT_WAYS; ++w) {
                set[w] = ActivePage{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& set : sfpt_) {
            for (size_t w = 0; w < SFPT_WAYS; ++w) {
                set[w] = FootprintEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        stats_ = GlobalDensityStats{};
    }

    struct BucketStats {
        double prec = 0.50;
        double late = 0.25;
        uint16_t samples = 0;
    };

    // O(1) active-page tracking, accuracy-gated velocity frontier projection, and SFPT replay.
    // Returns count of high-confidence proposals (bucket & 1) generated by s5 this cycle.
    size_t operate(const AccessEvent& ev, uint8_t bw_pressure, bool /*bw_hi*/,
                   uint32_t avg_fill_lat,
                   const BucketStats& vel_hi, const BucketStats& vel_lo,
                   const BucketStats& sfpt_hi, const BucketStats& sfpt_lo,
                   ProposalList& out) {
        const uint8_t bp = std::min<uint8_t>(bw_pressure, 3u);
        if (avg_fill_lat >= 16u && avg_fill_lat <= 2048u) {
            stats_.avg_fill_lat = avg_fill_lat;
        }
        ++stats_.lru_tick;

        // Long-horizon SFPT aging: every 1,024 calls, decay 1 SFPT set (full sweep every 131K accesses)
        if ((stats_.lru_tick & 1023u) == 0u) {
            auto& age_set = sfpt_[static_cast<size_t>((stats_.lru_tick >> 10) & (SFPT_SETS - 1u))];
            for (size_t w = 0; w < SFPT_WAYS; ++w) {
                if (age_set[w].valid() && age_set[w].conf > 2u) {
                    --age_set[w].conf;
                }
            }
        }

        const uint64_t page = ev.page;
        const uint8_t off = static_cast<uint8_t>(ev.page_offset & 63u);
        const uint64_t h = hash_page(page);
        const size_t set_idx = static_cast<size_t>(h & (APAT_SETS - 1u));
        const uint32_t ptag = make_page_tag(h);
        const uint32_t now32 = static_cast<uint32_t>(ev.cycle);
        const bool is_zero_pc = (ev.ip == 0u);

        auto& set = apat_[set_idx];
        size_t hit_way = APAT_WAYS;
        for (size_t w = 0; w < APAT_WAYS; ++w) {
            if (set[w].valid() && set[w].page_tag == ptag) {
                hit_way = w;
                break;
            }
        }

        bool is_new_pass = false;
        if (hit_way == APAT_WAYS) {
            // Miss: pick invalid way, else true LRU way
            size_t vic = 0;
            uint8_t max_age = 0;
            for (size_t w = 0; w < APAT_WAYS; ++w) {
                if (!set[w].valid()) {
                    vic = w;
                    break;
                }
                if (set[w].lru() >= max_age) {
                    max_age = set[w].lru();
                    vic = w;
                }
            }
            if (set[vic].valid()) {
                train_sfpt_on_evict(set[vic]);
            }
            const uint8_t vic_lru = set[vic].lru();
            init_active_page(set[vic], ptag, off, now32, ev.ip, vic_lru);
            touch_apat_lru(set, vic);
            hit_way = vic;
            is_new_pass = true;
        } else {
            auto& ap = set[hit_way];
            touch_apat_lru(set, hit_way);

            if (ap.demand_mask == 0ULL) {
                // All prior lines on this page were evicted from L2C -> treat as clean new pass
                const uint8_t cur_lru = ap.lru();
                init_active_page(ap, ptag, off, now32, ev.ip, cur_lru);
                is_new_pass = true;
            } else {
                const uint8_t prev_off = ap.latest_offset();
                if (off == prev_off) {
                    ap.demand_mask |= (uint64_t{1} << off);
                    ap.last_cycle = now32;
                    return 0u;
                }

                const int8_t d = static_cast<int8_t>(static_cast<int>(off) - static_cast<int>(prev_off));
                const uint32_t dt_raw = now32 - ap.last_cycle;
                const uint16_t dt = static_cast<uint16_t>(std::clamp<uint32_t>(dt_raw, 4u, 4095u));
                ap.ema_step_cycles = static_cast<uint16_t>((3u * ap.ema_step_cycles + dt) >> 2);

                if (!ap.has_first_delta()) {
                    ap.first_delta = d;
                    ap.last_off |= 0x80u;  // has_first_delta = 1
                    ap.dom_stride = d;
                    ap.set_stride_conf(1u);
                } else if (d == ap.dom_stride) {
                    const uint8_t sc = ap.stride_conf();
                    if (sc < 15u) ap.set_stride_conf(static_cast<uint8_t>(sc + 1u));
                } else {
                    const uint8_t sc = ap.stride_conf();
                    const int d_int = static_cast<int>(d);
                    const int dom_int = static_cast<int>(ap.dom_stride);
                    const int abs_d = std::abs(d_int);
                    const int abs_dom = std::abs(dom_int);
                    // OoO/L1D skipped-line gap resilience on stride-1 (+/-1..3) and stride-2 (+/-2, +/-4) streams
                    const bool ooo_gap_match =
                        ((d_int > 0 && dom_int > 0) || (d_int < 0 && dom_int < 0)) &&
                        ((abs_dom == 1 && abs_d <= 3) ||
                         (abs_d == 1 && abs_dom <= 3) ||
                         (abs_dom == 2 && abs_d == 4) ||
                         (abs_d == 2 && abs_dom == 4));
                    if (ooo_gap_match) {
                        if (abs_d < abs_dom) {
                            ap.dom_stride = d;
                        }
                        const uint32_t new_pop = static_cast<uint32_t>(
                            __builtin_popcountll(ap.demand_mask | (uint64_t{1} << off)));
                        if (new_pop >= 4u) {
                            const uint8_t next_sc = (sc > 2u) ? static_cast<uint8_t>(sc - 1u) : 2u;
                            ap.set_stride_conf(next_sc);
                        } else {
                            const uint8_t next_sc = (sc > 1u) ? static_cast<uint8_t>(sc - 1u) : 1u;
                            ap.set_stride_conf(next_sc);
                        }
                    } else if (sc <= 1u) {
                        ap.dom_stride = d;
                        ap.set_stride_conf(1u);
                    } else {
                        ap.set_stride_conf(static_cast<uint8_t>(sc - 1u));
                    }
                }

                ap.set_latest_offset(off);
                ap.demand_mask |= (uint64_t{1} << off);
                ap.last_cycle = now32;
            }
        }

        auto& ap = set[hit_way];
        size_t hiconf_emitted = 0u;
        const uint8_t zbit = is_zero_pc ? 4u : 0u;

        // -------------------------------------------------------------------------
        // Mode A: Velocity-Matched Frontier Sweep (strictly intra-4KB physical page)
        // -------------------------------------------------------------------------
        if (!is_new_pass) {
            const uint8_t sc = ap.stride_conf();
            const int abs_stride = std::abs(static_cast<int>(ap.dom_stride));
            const bool stride_ok = (sc >= 2u && ap.dom_stride != 0 && abs_stride <= 16);
            const bool global_dense_sweep =
                (stats_.ema_popcnt_q4 >= static_cast<uint16_t>(40u << 4)) &&
                (stats_.ema_seq_q8 >= 180u) &&
                ap.has_first_delta() &&
                (ap.first_delta == 1 || ap.first_delta == -1) &&
                (ap.dom_stride == ap.first_delta) &&
                (bp <= 2u);

            if (stride_ok || global_dense_sweep) {
                const bool hi_vel = (sc >= 4u);
                const BucketStats& vst = hi_vel ? vel_hi : vel_lo;
                const double vel_prec = vst.prec;
                const double vel_late = vst.late;
                const uint16_t vel_samples = vst.samples;

                const bool vel_suppress_lo = (vel_samples >= 16u && vel_prec < 0.30 && bp <= 1u);
                const bool vel_suppress_hi = (vel_samples >= 16u && vel_prec < 0.48 && bp >= 2u);
                const bool vel_probe = vel_suppress_lo && (bp == 0u) && ((stats_.lru_tick & 15u) == 0u);

                uint8_t lead_cap = 0u;
                uint8_t burst_cap = 0u;
                bool force_no_l2 = false;

                if (vel_probe) {
                    lead_cap = 1u;
                    burst_cap = 1u;
                    force_no_l2 = true;
                } else if (!vel_suppress_lo && !vel_suppress_hi) {
                    if (vel_samples < 16u) {
                        // Conservative cold-start cap until bucket accuracy is verified
                        if (bp <= 1u) {
                            lead_cap = hi_vel ? 8u : 4u;
                            burst_cap = hi_vel ? 3u : 2u;
                        } else if (bp == 2u) {
                            lead_cap = 2u;
                            burst_cap = 1u;
                        }
                    } else if (vel_prec < 0.50) {
                        // Marginal empirical accuracy (0.30..0.50)
                        if (bp <= 1u) {
                            lead_cap = 3u;
                            burst_cap = 1u;
                            force_no_l2 = true;
                        } else if (bp == 2u) {
                            lead_cap = 2u;
                            burst_cap = 1u;
                            force_no_l2 = true;
                        }
                    } else if (vel_prec < 0.65) {
                        // Moderate empirical accuracy (0.50..0.65)
                        if (bp == 0u) {
                            lead_cap = 8u;
                            burst_cap = 3u;
                        } else if (bp == 1u) {
                            lead_cap = 6u;
                            burst_cap = 2u;
                        } else if (bp == 2u) {
                            lead_cap = 3u;
                            burst_cap = 1u;
                        }
                    } else {
                        // High empirical accuracy (vel_prec >= 0.65)
                        if (bp == 0u) {
                            lead_cap = (vel_prec >= 0.82 && vel_late >= 0.50) ? 20u : 14u;
                            burst_cap = (hi_vel && vel_prec >= 0.85) ? 6u : 4u;
                        } else if (bp == 1u) {
                            lead_cap = (vel_prec >= 0.82 && vel_late >= 0.50 && ev.dram_bw < 9u) ? 16u : 10u;
                            burst_cap = (hi_vel && vel_prec >= 0.85 && ev.dram_bw < 9u) ? 4u : 3u;
                        } else if (bp == 2u) {
                            lead_cap = (vel_prec >= 0.75) ? 5u : 3u;
                            burst_cap = (vel_prec >= 0.75) ? 2u : 1u;
                        } else {  // bp >= 3u
                            lead_cap = (vel_prec >= 0.85) ? 3u : 0u;
                            burst_cap = (vel_prec >= 0.85) ? 1u : 0u;
                        }
                    }
                }

                if (lead_cap > 0u && burst_cap > 0u) {
                    const uint32_t step = std::max<uint32_t>(ap.ema_step_cycles, 4u);
                    const uint32_t raw_lead = (stats_.avg_fill_lat + step - 1u) / step;
                    const uint8_t min_lead = std::min<uint8_t>(2u, lead_cap);
                    const uint8_t lead = vel_probe
                                             ? 1u
                                             : static_cast<uint8_t>(
                                                   std::clamp<uint32_t>(raw_lead, min_lead, lead_cap));

                    // Sweep from k=1..lead: `covered` jumps straight to the frontier in O(1)
                    // without abandoning lines k=1..4 at page entry (avoids LLC demand misses).
                    const uint8_t bucket = static_cast<uint8_t>((hi_vel ? 1u : 0u) | zbit);
                    const bool fill_l2 = !force_no_l2 && (bp <= 1u || vel_prec >= 0.82);
                    const uint8_t prio = (hi_vel && !force_no_l2) ? 180u : 155u;
                    const uint64_t covered = ap.demand_mask | ap.prefetched_mask;

                    uint8_t emitted = 0u;
                    for (uint8_t k = 1u; k <= lead && emitted < burst_cap; ++k) {
                        const int target_off =
                            static_cast<int>(off) + static_cast<int>(k) * static_cast<int>(ap.dom_stride);
                        if (target_off < 0 || target_off >= 64) break;  // STRICT 4KB page invariant
                        if ((covered & (uint64_t{1} << target_off)) != 0ULL) continue;

                        const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(target_off);
                        if ((pf_cl >> 6) != page) break;

                        if (out.count >= MAX_PROPOSALS) break;
                        const bool pushed = out.push(pf_cl, SPEC_ID, bucket, fill_l2, prio);
                        if (pushed) {
                            ++emitted;
                            if (hi_vel && !force_no_l2) ++hiconf_emitted;
                        } else if (hi_vel && !force_no_l2) {
                            ++hiconf_emitted;
                        }
                    }
                }
            }
        }

        // -------------------------------------------------------------------------
        // Mode B: Zero-PC-Immune Spatial Footprint Replay (SFPT)
        // -------------------------------------------------------------------------
        const bool can_trigger_sfpt =
            !ap.sfpt_replayed() &&
            ((!ap.is_zero_pc() && is_new_pass) || (ap.is_zero_pc() && ap.has_first_delta()));

        if (can_trigger_sfpt) {
            ap.first_off |= 0x40u;  // Trigger once per page visit

            const uint32_t key = ap.is_zero_pc()
                ? make_sfpt_key_zero_pc(ap.entry_offset(), ap.first_delta)
                : make_sfpt_key_pc(ap.trig_pc_hash, ap.entry_offset());
            const FootprintEntry* ent = lookup_sfpt(key, ap.is_zero_pc());
            if (ent != nullptr) {
                const bool hi_sfpt = (ent->conf >= 6u);
                const BucketStats& sst = hi_sfpt ? sfpt_hi : sfpt_lo;
                const double sfpt_prec = sst.prec;
                const double sfpt_late = sst.late;
                const uint16_t sfpt_samples = sst.samples;

                const bool sfpt_suppress_lo = (sfpt_samples >= 16u && sfpt_prec < 0.30 && bp <= 1u);
                const bool sfpt_suppress_hi = (sfpt_samples >= 16u && sfpt_prec < 0.50 && bp >= 2u);
                const bool sfpt_probe = sfpt_suppress_lo && (bp == 0u) && ((stats_.lru_tick & 15u) == 0u);
                const bool sfpt_allowed =
                    sfpt_probe || (!sfpt_suppress_lo && !sfpt_suppress_hi && (bp < 3u || sfpt_prec >= 0.75));

                const uint8_t min_confs[4] = {2u, 3u, 4u, 6u};
                const uint8_t max_replays[4] = {5u, 3u, 2u, 1u};
                uint8_t min_conf = min_confs[bp];
                if (sfpt_samples >= 16u && sfpt_prec < 0.50) {
                    min_conf = static_cast<uint8_t>(min_conf + 1u);
                }

                if (sfpt_allowed && ent->conf >= min_conf) {
                    const uint64_t pending = ent->bitmask & ~(ap.demand_mask | ap.prefetched_mask);
                    const uint8_t max_replay = sfpt_probe ? 1u : max_replays[bp];
                    const uint8_t bucket =
                        static_cast<uint8_t>(2u | (hi_sfpt ? 1u : 0u) | zbit);
                    const bool fill_l2 =
                        !sfpt_probe && (hi_sfpt ? (bp <= 1u || sfpt_prec >= 0.75) : (bp == 0u));
                    const uint8_t prio = (hi_sfpt && !sfpt_probe) ? 170u : 138u;
                    const bool fwd_dir = (ent->init_delta >= 0);

                    uint64_t above = (off < 63u) ? (pending & (~0ULL << (off + 1u))) : 0ULL;
                    uint64_t below = (off > 0u) ? (pending & ((uint64_t{1} << off) - 1ULL)) : 0ULL;

                    // Gentle Timeliness-Shifted Dense Replay: skip at most 1 nearest bit on very dense late pages
                    if (!sfpt_probe && sfpt_samples >= 16u && sfpt_late >= 0.60 &&
                        sfpt_prec >= 0.78 && bp <= 1u && ev.dram_bw < 9u && ent->popcnt >= 24u) {
                        if (__builtin_popcountll(pending) > 3) {
                            if (fwd_dir && (above & (above - 1ULL)) != 0ULL) {
                                above &= (above - 1ULL);
                            } else if (!fwd_dir && (below & (below - 1ULL)) != 0ULL) {
                                const uint8_t bit = static_cast<uint8_t>(63 - __builtin_clzll(below));
                                below &= ~(uint64_t{1} << bit);
                            }
                        }
                    }

                    uint8_t emitted = 0u;
                    auto emit_bit = [&](uint8_t bit) {
                        if (bit >= 64u || out.count >= MAX_PROPOSALS) return;
                        const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(bit);
                        if ((pf_cl >> 6) != page) return;  // STRICT 4KB page invariant
                        const bool pushed = out.push(pf_cl, SPEC_ID, bucket, fill_l2, prio);
                        if (pushed) {
                            ++emitted;
                            if (hi_sfpt && !sfpt_probe) ++hiconf_emitted;
                        } else if (hi_sfpt && !sfpt_probe) {
                            ++hiconf_emitted;
                        }
                    };

                    if (fwd_dir) {
                        while (above != 0ULL && emitted < max_replay && out.count < MAX_PROPOSALS) {
                            const uint8_t bit = static_cast<uint8_t>(__builtin_ctzll(above));
                            above &= (above - 1ULL);
                            emit_bit(bit);
                        }
                        while (below != 0ULL && emitted < max_replay && out.count < MAX_PROPOSALS) {
                            const uint8_t bit = static_cast<uint8_t>(63 - __builtin_clzll(below));
                            below &= ~(uint64_t{1} << bit);
                            emit_bit(bit);
                        }
                    } else {
                        while (below != 0ULL && emitted < max_replay && out.count < MAX_PROPOSALS) {
                            const uint8_t bit = static_cast<uint8_t>(63 - __builtin_clzll(below));
                            below &= ~(uint64_t{1} << bit);
                            emit_bit(bit);
                        }
                        while (above != 0ULL && emitted < max_replay && out.count < MAX_PROPOSALS) {
                            const uint8_t bit = static_cast<uint8_t>(__builtin_ctzll(above));
                            above &= (above - 1ULL);
                            emit_bit(bit);
                        }
                    }
                }
            }
        }

        return hiconf_emitted;
    }

    // Cache coherency & cross-specialist deduplication hooks (all O(1) 4-way probes)
    void mark_prefetched(uint64_t pf_cl) {
        if (pf_cl == 0u) return;
        const uint64_t page = pf_cl >> 6;
        const uint8_t off = static_cast<uint8_t>(pf_cl & 63u);
        const uint64_t h = hash_page(page);
        auto& set = apat_[static_cast<size_t>(h & (APAT_SETS - 1u))];
        const uint32_t ptag = make_page_tag(h);
        for (size_t w = 0; w < APAT_WAYS; ++w) {
            if (set[w].valid() && set[w].page_tag == ptag) {
                set[w].prefetched_mask |= (uint64_t{1} << off);
                return;
            }
        }
    }

    void on_evict_l2(uint64_t evicted_cl) {
        if (evicted_cl == 0u) return;
        const uint64_t page = evicted_cl >> 6;
        const uint8_t off = static_cast<uint8_t>(evicted_cl & 63u);
        const uint64_t h = hash_page(page);
        auto& set = apat_[static_cast<size_t>(h & (APAT_SETS - 1u))];
        const uint32_t ptag = make_page_tag(h);
        for (size_t w = 0; w < APAT_WAYS; ++w) {
            if (set[w].valid() && set[w].page_tag == ptag) {
                const uint64_t clear_bit = ~(uint64_t{1} << off);
                set[w].prefetched_mask &= clear_bit;
                set[w].demand_mask &= clear_bit;
                return;
            }
        }
    }

    bool is_recently_demanded(uint64_t pf_cl, uint64_t now_cycle) const {
        if (pf_cl == 0u) return false;
        const uint64_t page = pf_cl >> 6;
        const uint8_t off = static_cast<uint8_t>(pf_cl & 63u);
        const uint64_t h = hash_page(page);
        const auto& set = apat_[static_cast<size_t>(h & (APAT_SETS - 1u))];
        const uint32_t ptag = make_page_tag(h);
        const uint32_t now32 = static_cast<uint32_t>(now_cycle);
        for (size_t w = 0; w < APAT_WAYS; ++w) {
            if (set[w].valid() && set[w].page_tag == ptag) {
                if ((set[w].demand_mask & (uint64_t{1} << off)) != 0ULL &&
                    (now32 - set[w].last_cycle) < 2048u) {
                    return true;
                }
                return false;
            }
        }
        return false;
    }

private:
    static uint64_t hash_page(uint64_t page) {
        page ^= page >> 17;
        page *= 0xbf58476d1ce4e5b9ULL;
        page ^= page >> 31;
        return page;
    }

    static uint32_t make_page_tag(uint64_t h) {
        return static_cast<uint32_t>(h >> 6);
    }

    static uint8_t fold8(uint64_t ip) {
        if (ip == 0u) return 0u;
        ip ^= ip >> 33;
        ip *= 0xff51afd7ed558ccdULL;
        ip ^= ip >> 33;
        const uint8_t h = static_cast<uint8_t>(ip ^ (ip >> 8) ^ (ip >> 16));
        return (h == 0u) ? 1u : h;
    }

    static uint32_t mix32(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return x;
    }

    static uint32_t make_sfpt_key_pc(uint8_t pc_hash8, uint8_t entry_off) {
        const uint32_t raw = (static_cast<uint32_t>(pc_hash8) << 6) | (static_cast<uint32_t>(entry_off) & 63u);
        return mix32(raw ^ 0x13579BDFu);
    }

    static uint32_t make_sfpt_key_zero_pc(uint8_t entry_off, int8_t first_delta) {
        const uint32_t raw = (0x5A00u | (static_cast<uint32_t>(entry_off) & 63u)) |
                             (static_cast<uint32_t>(static_cast<uint8_t>(first_delta)) << 16);
        return mix32(raw);
    }

    static void init_active_page(ActivePage& ap, uint32_t ptag, uint8_t off,
                                 uint32_t now32, uint64_t ip, uint8_t keep_lru) {
        ap = ActivePage{};
        ap.demand_mask = (uint64_t{1} << off);
        ap.prefetched_mask = 0ULL;
        ap.page_tag = ptag;
        ap.last_cycle = now32;
        ap.ema_step_cycles = 64u;
        ap.first_off = static_cast<uint8_t>(0x80u | (off & 63u));
        ap.last_off = static_cast<uint8_t>((off & 63u) | ((ip == 0u) ? 0x40u : 0u));
        ap.dom_stride = 0;
        ap.set_stride_conf(0u);
        ap.set_lru(keep_lru);
        ap.first_delta = 0;
        ap.trig_pc_hash = fold8(ip);
    }

    static void touch_apat_lru(std::array<ActivePage, APAT_WAYS>& set, size_t hit_way) {
        const uint8_t old_age = set[hit_way].lru();
        for (size_t w = 0; w < APAT_WAYS; ++w) {
            if (w == hit_way) {
                set[w].set_lru(0u);
            } else if (set[w].lru() < old_age) {
                set[w].set_lru(static_cast<uint8_t>(set[w].lru() + 1u));
            }
        }
    }

    const FootprintEntry* lookup_sfpt(uint32_t key, bool is_zero_pc) const {
        const auto& set = sfpt_[static_cast<size_t>(key & (SFPT_SETS - 1u))];
        for (size_t w = 0; w < SFPT_WAYS; ++w) {
            if (set[w].valid() && set[w].zero_pc_key() == is_zero_pc && set[w].ctx_tag == key) {
                return &set[w];
            }
        }
        return nullptr;
    }

    void train_sfpt_on_evict(const ActivePage& vic) {
        const uint8_t pop = static_cast<uint8_t>(__builtin_popcountll(vic.demand_mask));
        ++stats_.evicted_pages;
        stats_.ema_popcnt_q4 = static_cast<uint16_t>(
            (15u * stats_.ema_popcnt_q4 + (static_cast<uint32_t>(pop) << 4)) >> 4);
        const bool has_fd = vic.has_first_delta();
        const bool is_dense_seq =
            (pop >= 32u && has_fd && (vic.first_delta == 1 || vic.first_delta == -1));
        stats_.ema_seq_q8 = static_cast<uint16_t>(
            (15u * stats_.ema_seq_q8 + (is_dense_seq ? 255u : 0u)) >> 4);

        if (pop < 3u) return;

        const bool is_zero_pc = vic.is_zero_pc();
        if (is_zero_pc && !has_fd) return;

        const uint32_t key = is_zero_pc
            ? make_sfpt_key_zero_pc(vic.entry_offset(), vic.first_delta)
            : make_sfpt_key_pc(vic.trig_pc_hash, vic.entry_offset());
        auto& set = sfpt_[static_cast<size_t>(key & (SFPT_SETS - 1u))];

        // Probe 2 ways for tag hit
        for (size_t w = 0; w < SFPT_WAYS; ++w) {
            auto& e = set[w];
            if (e.valid() && e.zero_pc_key() == is_zero_pc && e.ctx_tag == key) {
                const uint8_t ov = static_cast<uint8_t>(__builtin_popcountll(e.bitmask & vic.demand_mask));
                const uint8_t un = static_cast<uint8_t>(__builtin_popcountll(e.bitmask | vic.demand_mask));
                if (static_cast<uint32_t>(ov) * 3u >= static_cast<uint32_t>(un) * 2u) {
                    // Jaccard >= 0.67: confirm and refresh without noisy union bloat
                    if (e.conf < 15u) ++e.conf;
                    e.bitmask = (pop <= static_cast<uint8_t>(e.popcnt + 4u))
                        ? vic.demand_mask
                        : (e.bitmask & vic.demand_mask);
                    e.popcnt = static_cast<uint8_t>(__builtin_popcountll(e.bitmask));
                    if (has_fd) e.init_delta = vic.first_delta;
                } else if (static_cast<uint32_t>(ov) * 2u >= static_cast<uint32_t>(pop) && ov >= 2u) {
                    // Prune non-repeating noise bits without incrementing confidence
                    e.bitmask &= vic.demand_mask;
                    e.popcnt = static_cast<uint8_t>(__builtin_popcountll(e.bitmask));
                } else {
                    e.conf = (e.conf >= 2u) ? static_cast<uint8_t>(e.conf - 2u) : 0u;
                    if (e.conf == 0u) {
                        e.bitmask = vic.demand_mask;
                        e.popcnt = pop;
                        e.conf = 1u;
                        e.init_delta = has_fd ? vic.first_delta : 1;
                    }
                }
                e.set_lru(0u);
                set[1u - w].set_lru(1u);
                return;
            }
        }

        // Miss: allocate invalid way, else lowest-conf (tie-break by LRU)
        size_t vic_w = 0u;
        if (!set[0].valid()) {
            vic_w = 0u;
        } else if (!set[1].valid()) {
            vic_w = 1u;
        } else if (set[0].conf < set[1].conf) {
            vic_w = 0u;
        } else if (set[1].conf < set[0].conf) {
            vic_w = 1u;
        } else {
            vic_w = (set[0].lru() >= set[1].lru()) ? 0u : 1u;
        }

        auto& e = set[vic_w];
        e.bitmask = vic.demand_mask;
        e.ctx_tag = key;
        e.conf = 1u;
        e.popcnt = pop;
        e.init_delta = has_fd ? vic.first_delta : 1;
        e.lru_flags = static_cast<uint8_t>(0x01u | (is_zero_pc ? 0x02u : 0u));
        e.set_lru(0u);
        set[1u - vic_w].set_lru(1u);
    }

    std::array<std::array<ActivePage, APAT_WAYS>, APAT_SETS> apat_{};
    std::array<std::array<FootprintEntry, SFPT_WAYS>, SFPT_SETS> sfpt_{};
    GlobalDensityStats stats_{};
};

static_assert(sizeof(PageFootprintVelocitySpecialist) == PageFootprintVelocitySpecialist::STORAGE_BYTES,
              "PageFootprintVelocitySpecialist sizeof must match STORAGE_BYTES exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S5_PAGE_FOOTPRINT_VELOCITY_HPP
