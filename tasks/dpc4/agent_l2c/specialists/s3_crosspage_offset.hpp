#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "../types.hpp"

namespace agent_l2c_ns {

// Specialist 3: Cross-Page Stride Continuation (CPCB), Best-Offset Learning (BOP),
// and 2KB Spatial Footprint Region Table (SFRT).
// All structures are fixed-size std::array with strictly O(1) lookup/update and
// exact compile-time verified storage accounting (33,872 bytes = 33.08 KB).
class CrossPageOffsetSpecialist {
public:
    static constexpr const char* NAME = "crosspage_offset";

    static constexpr size_t CPCB_SIZE = 1024;
    static constexpr size_t SFRT_SIZE = 1024;
    static constexpr size_t SFRT_AGT_SIZE = 128;              // Active 2KB window table (slots 0..127)
    static constexpr size_t SFRT_PHT_SIZE = SFRT_SIZE - SFRT_AGT_SIZE;  // 896 pattern entries (slots 128..1023)
    static constexpr size_t BOP_RR_SIZE = 256;                // 128 sets x 2 ways
    static constexpr size_t BOP_RR_SETS = 128;
    static constexpr size_t BOP_NUM_OFFSETS = 32;

    static constexpr int32_t SFRT_MIN_DELTA = -8;
    static constexpr int32_t SFRT_MAX_DELTA = 23;
    static constexpr int32_t SFRT_ANCHOR_BIAS = 8;            // bit = delta + 8 (0..31)

    // 1. Cross-Page Stride Continuation Buffer entry (16 bytes)
    struct CrossPageStreamEntry {
        uint64_t last_cl = 0;        // Full cache-line address for exact cross-4KB deltas
        uint32_t pc_tag = 0;         // 32-bit hashed IP tag (0 = invalid)
        int8_t stride = 0;           // Active CL stride in [-63, +63]
        uint8_t conf = 0;            // Stride stability counter 0..15
        uint8_t cross_conf = 0;      // Clean 4KB boundary crossing confirmations 0..7
        uint8_t lookahead_mask = 0;  // Validated multi-step lookahead bitmask (+1..+4 * stride)
    };
    static_assert(sizeof(CrossPageStreamEntry) == 16, "CrossPageStreamEntry must be 16 bytes");

    // 2. Best-Offset Learning Scoreboard (1,104 bytes)
    struct BestOffsetTracker {
        static constexpr std::array<int8_t, BOP_NUM_OFFSETS> OFFSETS = {
            1, -1, 2, -2, 3, -3, 4, -4,
            5, -5, 6, -6, 8, -8, 10, -10,
            12, -12, 16, -16, 20, -20, 24, -24,
            32, -32, 7, -7, 9, -9, 15, -15
        };

        std::array<uint32_t, BOP_RR_SIZE> rr_table{};           // 1,024 B (128x2 recent-fill tag filter)
        std::array<uint16_t, BOP_NUM_OFFSETS> offset_scores{};  // 64 B
        uint32_t rr_head = 0;                                   // 4 B (way selector / fill counter)
        uint16_t round_cnt = 0;                                 // 2 B (rounds completed in epoch)
        uint8_t best_idx = 0;                                   // 1 B
        uint8_t phase = 0;                                      // 1 B (0..31 offset tested this access)
        uint8_t best_score = 0;                                 // 1 B
        uint8_t second_idx = 0;                                 // 1 B
        uint8_t second_score = 0;                               // 1 B
        uint8_t sfrt_epoch = 0;                                 // 1 B (wrapping epoch for AGT aging)
        uint8_t pad[4] = {};                                    // 4 B -> control state = 16 B
    };
    static_assert(sizeof(BestOffsetTracker) == 1104, "BestOffsetTracker must be 1104 bytes");

    // 3. 2KB Spatial Footprint Region Table entry (16 bytes)
    // Slots [0..127] act as Active Generation Table (AGT); slots [128..1023] act as Pattern History Table (PHT).
    struct SpatialFootprintEntry {
        uint32_t pc_region_tag = 0;  // AGT: PHT PC hash tag; PHT: hashed PC tag (0 = invalid)
        uint32_t bitmap = 0;         // AGT: active 32-CL relative footprint; PHT: 2-bit counter HI bits
        uint32_t last_cl_low = 0;    // AGT: low 32 bits of anchor CL; PHT: 2-bit counter LO bits
        uint16_t accum_hits = 0;     // AGT: touch count; PHT: saturating usefulness/confidence counter
        uint8_t trigger_off = 0;     // AGT: trigger offset 0..31; PHT: cross-page confirmation 0..7
        uint8_t epoch = 0;           // 8-bit age counter
    };
    static_assert(sizeof(SpatialFootprintEntry) == 16, "SpatialFootprintEntry must be 16 bytes");

    static constexpr size_t STORAGE_BYTES =
        CPCB_SIZE * sizeof(CrossPageStreamEntry) +
        sizeof(BestOffsetTracker) +
        SFRT_SIZE * sizeof(SpatialFootprintEntry);  // 16384 + 1104 + 16384 = 33,872 bytes

    static_assert(STORAGE_BYTES == 33872, "Exact hardware storage accounting check");

    void reset() {
        cpcb_.fill(CrossPageStreamEntry{});
        sfrt_.fill(SpatialFootprintEntry{});
        bop_ = BestOffsetTracker{};
    }

    // Called from prefetcher_cache_fill with byte address of filled cache line.
    void on_fill(uint64_t byte_addr) {
        if (byte_addr == 0) return;
        const uint64_t cl_addr = byte_addr >> 6;
        const size_t set = rr_set_index(cl_addr);
        const uint32_t tag = rr_tag(cl_addr);
        const size_t base = set * 2;
        if (bop_.rr_table[base] == tag || bop_.rr_table[base + 1] == tag) return;
        const size_t way = bop_.rr_head & 1u;
        bop_.rr_table[base + way] = tag;
        ++bop_.rr_head;
    }

    void observe(const AccessEvent& ev) {
        if (ev.cl_addr == 0) return;

        // 1. Cross-Page Stride Continuation Buffer update (O(1))
        if (ev.ip != 0) {
            observe_cpcb(ev);
        }

        // 2. Best-Offset Learning Scoreboard update on misses and useful prefetch hits (O(1))
        if (!ev.cache_hit || ev.useful_prefetch) {
            observe_bop(ev);
        }

        // 3. 2KB Spatial Footprint Region Table update (O(1))
        if (ev.ip != 0 && (!ev.cache_hit || ev.useful_prefetch)) {
            observe_sfrt(ev);
        }
    }

    void propose(const AccessEvent& ev, uint8_t spec_id, ProposalList& out) const {
        if (ev.cl_addr == 0) return;

        // Low DRAM utilization (< 8 of 0..15) => FullBW-like headroom; >= 8 => LimitBW/congested.
        const bool bw_headroom = (ev.dram_bw < 8);

        // 1. CPCB cross-page stride continuation proposals
        if (ev.ip != 0) {
            propose_cpcb(ev, spec_id, bw_headroom, out);
        }

        // 2. BOP learned offset proposals (prioritizing multi-step offsets missed by next-line)
        if (!ev.cache_hit || ev.useful_prefetch) {
            propose_bop(ev, spec_id, bw_headroom, out);
        }

        // 3. SFRT 2KB spatial footprint replay proposals
        if (ev.ip != 0 && (!ev.cache_hit || ev.useful_prefetch)) {
            propose_sfrt(ev, spec_id, bw_headroom, out);
        }
    }

private:
    // ROM replay order prioritizing multi-step lookahead (+2, +3, +4) before +1/-1
    static constexpr std::array<int8_t, 31> SFRT_REPLAY_ORDER = {
        2, 3, 4, 1, -1, 5, 6, -2, 7, 8, -3, -4, 9, 10, 12, 16,
        11, 13, 14, 15, -5, -6, -7, -8, 17, 18, 19, 20, 21, 22, 23
    };

    static constexpr uint16_t BOP_ROUND_MAX = 128;
    static constexpr uint16_t BOP_SCORE_EARLY_STOP = 32;

    static uint32_t hash_u64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    static uint32_t hash_pc_nonzero(uint64_t ip) {
        const uint32_t h = hash_u64(ip);
        return (h == 0) ? 1u : h;
    }

    static size_t rr_set_index(uint64_t cl_addr) {
        return static_cast<size_t>((cl_addr ^ (cl_addr >> 7) ^ (cl_addr >> 14)) & (BOP_RR_SETS - 1));
    }

    static uint32_t rr_tag(uint64_t cl_addr) {
        const uint32_t t = hash_u64(cl_addr ^ 0x9e3779b97f4a7c15ULL);
        return (t == 0) ? 1u : t;
    }

    static uint32_t popcount32(uint32_t x) {
        x = x - ((x >> 1) & 0x55555555u);
        x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
        return (((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
    }

    static int abs_i8(int8_t v) {
        return v < 0 ? -static_cast<int>(v) : static_cast<int>(v);
    }

    // ---- 1. CPCB ----
    void observe_cpcb(const AccessEvent& ev) {
        const uint32_t tag = hash_pc_nonzero(ev.ip);
        auto& e = cpcb_[tag & (CPCB_SIZE - 1)];

        if (e.pc_tag != tag || e.last_cl == 0) {
            // Light conflict protection for hot established streams
            if (e.last_cl != 0 && e.conf >= 6) {
                e.conf = static_cast<uint8_t>(e.conf - 2);
                return;
            }
            e.last_cl = ev.cl_addr;
            e.pc_tag = tag;
            e.stride = 0;
            e.conf = 0;
            e.cross_conf = 0;
            e.lookahead_mask = 0;
            return;
        }

        const int64_t delta = static_cast<int64_t>(ev.cl_addr) - static_cast<int64_t>(e.last_cl);
        if (delta == 0) return;

        const int64_t page_diff = static_cast<int64_t>(ev.cl_addr >> 6) - static_cast<int64_t>(e.last_cl >> 6);
        const bool crossed_page = (page_diff != 0);
        const bool adj_page = (page_diff == 1 || page_diff == -1);

        if (e.stride != 0 && delta == static_cast<int64_t>(e.stride)) {
            if (e.conf < 15) ++e.conf;
            if (adj_page && e.cross_conf < 7) ++e.cross_conf;
            e.lookahead_mask |= 0x01u;
            if (e.conf >= 3) e.lookahead_mask |= 0x02u;
            if (e.conf >= 5) e.lookahead_mask |= 0x04u;
            if (e.conf >= 7) e.lookahead_mask |= 0x08u;
        } else if (e.stride != 0 &&
                   (delta == static_cast<int64_t>(e.stride) * 2 ||
                    delta == static_cast<int64_t>(e.stride) * 3 ||
                    delta == static_cast<int64_t>(e.stride) * 4)) {
            // Multi-step skip along active stride (e.g., L1-filtered intermediate line)
            const int64_t mult = delta / static_cast<int64_t>(e.stride);
            e.lookahead_mask |= static_cast<uint8_t>(1u << (mult - 1));
            if (adj_page && e.cross_conf < 7) ++e.cross_conf;
            if (e.conf > 1) {
                --e.conf;
            } else if (delta >= -63 && delta <= 63) {
                e.stride = static_cast<int8_t>(delta);
                e.conf = 1;
                e.cross_conf = adj_page ? 1 : 0;
                e.lookahead_mask = 0x01u;
            }
        } else if (delta >= -63 && delta <= 63) {
            if (e.conf <= 1) {
                e.stride = static_cast<int8_t>(delta);
                e.conf = 1;
                e.cross_conf = 0;
                e.lookahead_mask = 0x01u;
            } else {
                e.conf = (e.conf >= 2) ? static_cast<uint8_t>(e.conf - 2) : 0;
                if (crossed_page && e.cross_conf > 0) --e.cross_conf;
            }
        } else {
            // Large / non-contiguous jump (> 63 CLs)
            if (crossed_page && !adj_page) {
                e.cross_conf = 0;  // Non-contiguous physical page transition
            }
            e.conf = (e.conf >= 2) ? static_cast<uint8_t>(e.conf - 2) : 0;
        }

        e.last_cl = ev.cl_addr;
    }

    void propose_cpcb(const AccessEvent& ev, uint8_t spec_id, bool bw_headroom, ProposalList& out) const {
        const uint32_t tag = hash_pc_nonzero(ev.ip);
        const auto& e = cpcb_[tag & (CPCB_SIZE - 1)];
        if (e.pc_tag != tag || e.stride == 0) return;

        const uint8_t min_conf = bw_headroom ? 3 : 5;
        if (e.conf < min_conf) return;

        const uint8_t max_k = bw_headroom ? (e.conf >= 5 ? 4 : 3) : 2;
        const uint8_t min_cross = bw_headroom ? 1 : 3;

        for (uint8_t k = 1; k <= max_k; ++k) {
            const int64_t cand_signed = static_cast<int64_t>(ev.cl_addr) + static_cast<int64_t>(e.stride) * k;
            if (cand_signed <= 0) break;
            const uint64_t cand = static_cast<uint64_t>(cand_signed);
            const int64_t pdiff = static_cast<int64_t>(cand >> 6) - static_cast<int64_t>(ev.page);

            if (pdiff == 0) {
                const uint8_t prio = static_cast<uint8_t>(195 - 8 * (k - 1));
                out.push(cand, spec_id, 0, true, prio);
            } else if (pdiff == 1 || pdiff == -1) {
                if (e.cross_conf < min_cross) break;
                const bool strong_cross = (e.cross_conf >= 3);
                const uint8_t bucket = strong_cross ? 2 : 1;
                const uint8_t base_prio = strong_cross ? 190 : 155;
                const uint8_t prio = static_cast<uint8_t>(base_prio - 8 * (k - 1));
                out.push(cand, spec_id, bucket, true, prio);
            } else {
                break;  // Never cross more than 1 adjacent 4KB page
            }
        }
    }

    // ---- 2. BOP ----
    void observe_bop(const AccessEvent& ev) {
        const uint8_t p = bop_.phase;
        const int64_t test_signed = static_cast<int64_t>(ev.cl_addr) - static_cast<int64_t>(BestOffsetTracker::OFFSETS[p]);
        if (test_signed > 0) {
            const uint64_t test_cl = static_cast<uint64_t>(test_signed);
            const size_t set = rr_set_index(test_cl);
            const uint32_t tag = rr_tag(test_cl);
            const size_t base = set * 2;
            if (bop_.rr_table[base] == tag || bop_.rr_table[base + 1] == tag) {
                if (bop_.offset_scores[p] < 255) ++bop_.offset_scores[p];
            }
        }

        bop_.phase = static_cast<uint8_t>((p + 1) & (BOP_NUM_OFFSETS - 1));
        if (bop_.phase == 0) {
            ++bop_.round_cnt;
            uint16_t max_sc = 0;
            for (size_t i = 0; i < BOP_NUM_OFFSETS; ++i) {
                if (bop_.offset_scores[i] > max_sc) max_sc = bop_.offset_scores[i];
            }

            if (bop_.round_cnt >= BOP_ROUND_MAX || max_sc >= BOP_SCORE_EARLY_STOP) {
                uint8_t best_i = 0;
                uint16_t best_sc = 0;
                uint8_t sec_i = 0;
                uint16_t sec_sc = 0;

                for (size_t i = 0; i < BOP_NUM_OFFSETS; ++i) {
                    const uint16_t sc = bop_.offset_scores[i];
                    const int8_t off = BestOffsetTracker::OFFSETS[i];
                    const bool better_best =
                        (sc > best_sc) ||
                        (sc == best_sc && sc > 0 && abs_i8(off) >= 2 && abs_i8(BestOffsetTracker::OFFSETS[best_i]) == 1);
                    if (better_best) {
                        sec_i = best_i;
                        sec_sc = best_sc;
                        best_i = static_cast<uint8_t>(i);
                        best_sc = sc;
                    } else if (sc > sec_sc ||
                               (sc == sec_sc && sc > 0 && abs_i8(off) >= 2 &&
                                abs_i8(BestOffsetTracker::OFFSETS[sec_i]) == 1)) {
                        sec_i = static_cast<uint8_t>(i);
                        sec_sc = sc;
                    }
                    bop_.offset_scores[i] = 0;
                }

                const uint32_t eff_rounds = std::max<uint32_t>(1u, bop_.round_cnt);
                const uint32_t norm_best = std::min<uint32_t>(64u, (static_cast<uint32_t>(best_sc) * 64u) / eff_rounds);
                const uint32_t norm_sec = std::min<uint32_t>(64u, (static_cast<uint32_t>(sec_sc) * 64u) / eff_rounds);

                bop_.best_idx = best_i;
                bop_.best_score = static_cast<uint8_t>(norm_best);
                bop_.second_idx = sec_i;
                bop_.second_score = static_cast<uint8_t>(norm_sec);
                bop_.round_cnt = 0;
            }
        }
    }

    void propose_bop(const AccessEvent& ev, uint8_t spec_id, bool bw_headroom, ProposalList& out) const {
        const uint8_t min_score = bw_headroom ? 8 : 16;
        if (bop_.best_score < min_score) return;

        auto emit_offset = [&](int8_t off, uint8_t bucket, uint8_t prio, bool allow_cross) {
            const int64_t cand_signed = static_cast<int64_t>(ev.cl_addr) + static_cast<int64_t>(off);
            if (cand_signed <= 0) return;
            const uint64_t cand = static_cast<uint64_t>(cand_signed);
            const int64_t pdiff = static_cast<int64_t>(cand >> 6) - static_cast<int64_t>(ev.page);
            if (pdiff == 0) {
                out.push(cand, spec_id, bucket, true, prio);
            } else if (allow_cross && (pdiff == 1 || pdiff == -1)) {
                out.push(cand, spec_id, bucket, true, static_cast<uint8_t>(prio - 15));
            }
        };

        const int8_t best_off = BestOffsetTracker::OFFSETS[bop_.best_idx];
        const bool high_conf = (bop_.best_score >= 16);
        const uint8_t primary_bucket = high_conf ? 3 : 4;
        const uint8_t primary_prio = high_conf ? 185 : 145;
        // Restrict cross-page BOP emissions strictly to FullBW headroom with strong normalized rate (>= 56%)
        emit_offset(best_off, primary_bucket, primary_prio, bw_headroom && bop_.best_score >= 36);

        if (bw_headroom && bop_.second_score >= 20 && bop_.second_idx != bop_.best_idx) {
            const int8_t sec_off = BestOffsetTracker::OFFSETS[bop_.second_idx];
            emit_offset(sec_off, 5, 140, bop_.second_score >= 40);
        }
    }

    // ---- 3. SFRT (128-entry AGT + 896-entry PHT inside sfrt_[1024]) ----
    static size_t agt_index(uint64_t region_2kb) {
        return static_cast<size_t>(region_2kb & (SFRT_AGT_SIZE - 1));
    }

    static size_t pht_index(uint32_t pc_tag) {
        return SFRT_AGT_SIZE + static_cast<size_t>(pc_tag % SFRT_PHT_SIZE);
    }

    void commit_agt_to_pht(const SpatialFootprintEntry& agt) {
        if (agt.pc_region_tag == 0) return;

        // Exclude trigger bit itself (bit SFRT_ANCHOR_BIAS)
        const uint32_t agt_mask = agt.bitmap & ~(1u << SFRT_ANCHOR_BIAS);
        auto& pht = sfrt_[pht_index(agt.pc_region_tag)];

        if (pht.pc_region_tag != agt.pc_region_tag) {
            if (agt_mask == 0) return;
            // Light conflict protection for confident learned footprints
            if (pht.pc_region_tag != 0 && pht.accum_hits >= 12) {
                pht.accum_hits = static_cast<uint16_t>(pht.accum_hits >> 1);
                return;
            }
            pht.pc_region_tag = agt.pc_region_tag;
            pht.bitmap = 0;             // 2-bit counter HI bits
            pht.last_cl_low = agt_mask; // 2-bit counter LO bits (seen once)
            pht.accum_hits = 0;
            pht.trigger_off = 0;        // cross-page confirmation counter 0..7
            pht.epoch = bop_.sfrt_epoch;
            return;
        }

        const uint32_t hi = pht.bitmap;
        const uint32_t lo = pht.last_cl_low;
        const uint32_t overlap = popcount32(agt_mask & (hi | lo));

        // Bit-parallel 2-bit saturating counter update across all 32 relative offsets
        pht.bitmap = (agt_mask & (hi | lo)) | (~agt_mask & (hi & lo));
        pht.last_cl_low = (agt_mask & (hi | ~lo)) | (~agt_mask & (hi & ~lo));

        if (overlap > 0) {
            const uint16_t inc = static_cast<uint16_t>(std::min<uint32_t>(4, overlap * 2));
            pht.accum_hits = static_cast<uint16_t>(std::min<uint32_t>(64, pht.accum_hits + inc));
        } else if (agt_mask != 0) {
            pht.accum_hits = static_cast<uint16_t>(pht.accum_hits >> 1);
        } else if (pht.accum_hits > 0) {
            --pht.accum_hits;
        }

        // Track whether observed touches in this 2KB window genuinely wrapped across a 4KB boundary
        if (agt_mask != 0) {
            const int32_t base_page_off = static_cast<int32_t>(agt.last_cl_low & 63u);
            bool crossed = false;
            uint32_t tmp = agt_mask;
            while (tmp != 0) {
                const uint32_t lsb = tmp & (~tmp + 1u);
                const int32_t bit = static_cast<int32_t>(popcount32(lsb - 1u));
                const int32_t tgt_off = base_page_off + (bit - SFRT_ANCHOR_BIAS);
                if (tgt_off < 0 || tgt_off >= 64) {
                    crossed = true;
                    break;
                }
                tmp &= (tmp - 1u);
            }
            if (crossed) {
                if (pht.trigger_off < 7) ++pht.trigger_off;
            } else if ((base_page_off <= 7 || base_page_off >= 41) && pht.trigger_off > 0) {
                --pht.trigger_off;
            }
        }
        pht.epoch = bop_.sfrt_epoch;
    }

    void observe_sfrt(const AccessEvent& ev) {
        const uint64_t r = ev.cl_addr >> 5;
        const uint32_t cur_low = static_cast<uint32_t>(ev.cl_addr);

        // Probe current and adjacent 2KB AGT slots (strictly O(1): 3 probes)
        const std::array<size_t, 3> cand_slots = {
            agt_index(r),
            agt_index(r - 1),
            agt_index(r + 1)
        };

        for (size_t slot : cand_slots) {
            auto& agt = sfrt_[slot];
            if (agt.pc_region_tag == 0) continue;
            const int32_t diff = static_cast<int32_t>(cur_low - agt.last_cl_low);
            if (diff >= SFRT_MIN_DELTA && diff <= SFRT_MAX_DELTA) {
                // If this AGT entry has aged significantly, commit & recycle it
                const uint8_t age = static_cast<uint8_t>(bop_.sfrt_epoch - agt.epoch);
                if (diff == 0 && age >= 24) {
                    commit_agt_to_pht(agt);
                    agt.pc_region_tag = hash_pc_nonzero(ev.ip);
                    agt.bitmap = (1u << SFRT_ANCHOR_BIAS);
                    agt.last_cl_low = cur_low;
                    agt.accum_hits = 1;
                    agt.trigger_off = static_cast<uint8_t>(ev.cl_addr & 31u);
                    agt.epoch = bop_.sfrt_epoch;
                    return;
                }
                const uint32_t bit = static_cast<uint32_t>(diff + SFRT_ANCHOR_BIAS);
                agt.bitmap |= (1u << bit);
                if (agt.accum_hits < 255) ++agt.accum_hits;
                return;
            }
        }

        // New 2KB spatial window trigger: commit evicted AGT slot to PHT, then open new window
        auto& agt = sfrt_[agt_index(r)];
        if (agt.pc_region_tag != 0) {
            commit_agt_to_pht(agt);
        }
        ++bop_.sfrt_epoch;
        agt.pc_region_tag = hash_pc_nonzero(ev.ip);
        agt.bitmap = (1u << SFRT_ANCHOR_BIAS);
        agt.last_cl_low = cur_low;
        agt.accum_hits = 1;
        agt.trigger_off = static_cast<uint8_t>(ev.cl_addr & 31u);
        agt.epoch = bop_.sfrt_epoch;
    }

    void propose_sfrt(const AccessEvent& ev, uint8_t spec_id, bool bw_headroom, ProposalList& out) const {
        const uint32_t pc_tag = hash_pc_nonzero(ev.ip);
        const auto& pht = sfrt_[pht_index(pc_tag)];
        if (pht.pc_region_tag != pc_tag || pht.bitmap == 0) return;

        const uint16_t min_hits = bw_headroom ? 4 : 8;
        if (pht.accum_hits < min_hits) return;

        // Only replay on window-anchor / trigger events (when AGT anchor matches current line)
        const auto& agt = sfrt_[agt_index(ev.cl_addr >> 5)];
        if (agt.last_cl_low != static_cast<uint32_t>(ev.cl_addr)) return;

        // Cross-page validation from PHT itself or CPCB for same PC
        const auto& cpcb_e = cpcb_[pc_tag & (CPCB_SIZE - 1)];
        const uint8_t cpcb_cross = (cpcb_e.pc_tag == pc_tag) ? cpcb_e.cross_conf : 0;
        const uint8_t min_cross = bw_headroom ? 1 : 3;
        const bool cross_ok = (pht.trigger_off >= min_cross) || (cpcb_cross >= min_cross);

        const uint8_t max_replay = bw_headroom ? 3 : 2;
        const uint32_t strong_mask = pht.bitmap & pht.last_cl_low;     // 2-bit counter == 3
        const uint32_t med_mask = pht.bitmap & ~pht.last_cl_low;       // 2-bit counter == 2

        uint8_t emitted = 0;
        auto emit_from_mask = [&](uint32_t mask, uint8_t prio_bonus) {
            if (mask == 0 || emitted >= max_replay) return;
            for (int8_t d : SFRT_REPLAY_ORDER) {
                if (emitted >= max_replay) break;
                const uint32_t bit = static_cast<uint32_t>(static_cast<int32_t>(d) + SFRT_ANCHOR_BIAS);
                if ((mask & (1u << bit)) == 0) continue;

                const int64_t cand_signed = static_cast<int64_t>(ev.cl_addr) + static_cast<int64_t>(d);
                if (cand_signed <= 0) continue;
                const uint64_t cand = static_cast<uint64_t>(cand_signed);
                const int64_t pdiff = static_cast<int64_t>(cand >> 6) - static_cast<int64_t>(ev.page);

                if (pdiff == 0) {
                    const uint8_t prio = static_cast<uint8_t>(165 + prio_bonus - 8 * emitted);
                    if (out.push(cand, spec_id, 6, true, prio)) ++emitted;
                } else if (cross_ok && (pdiff == 1 || pdiff == -1)) {
                    const uint8_t prio = static_cast<uint8_t>(135 + prio_bonus - 8 * emitted);
                    if (out.push(cand, spec_id, 7, true, prio)) ++emitted;
                }
            }
        };

        emit_from_mask(strong_mask, 10);
        emit_from_mask(med_mask, 0);
    }

    std::array<CrossPageStreamEntry, CPCB_SIZE> cpcb_{};
    std::array<SpatialFootprintEntry, SFRT_SIZE> sfrt_{};
    BestOffsetTracker bop_{};
};

static_assert(sizeof(CrossPageOffsetSpecialist) == CrossPageOffsetSpecialist::STORAGE_BYTES,
              "CrossPageOffsetSpecialist sizeof must match STORAGE_BYTES exactly!");

}  // namespace agent_l2c_ns
