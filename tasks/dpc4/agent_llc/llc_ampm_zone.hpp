#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "access_type.h"
#include "address.h"

namespace agent_llc_ns {

// Order-Invariant Multi-Stride & Density Access-Map Prefetcher (LLC-AMPM++).
// 100% PC-agnostic, strictly intra-4KB physical page, fixed-size hardware state,
// zero mutable static/global state, O(1) hot path.
// Observes both demand (LOAD/RFO) and upstream L1D/L2C PREFETCH requests arriving at LLC
// (ChampSim guarantees !prefetch_from_this), with anti-harmonic stride filtering,
// per-page adaptive lookahead ramp, per-page negative-feedback braking, and strict DRAM-BW gating.
class LlcAmpmZone {
public:
    static constexpr size_t kAmtSets = 512;
    static constexpr size_t kAmtWays = 4;
    static constexpr size_t kRpsatSets = 256;
    static constexpr size_t kRpsatWays = 4;
    static constexpr size_t kGspsEntries = 64;
    static constexpr uint8_t kDensityStrideIdx = 63u;

    struct AmtEntry {
        uint64_t access_mask; // 8 B: bit i = 1 iff accessed by upstream LOAD/RFO/PREFETCH
        uint64_t pf_mask;     // 8 B: bit i = 1 iff prefetched by LLC-AMPM (PREFETCH or SUCCESS)
        uint32_t page_tag;    // 4 B: static_cast<uint32_t>(page >> 9)
        uint8_t page_useful;  // 1 B: saturating useful hits on this page (0..63)
        uint8_t page_issued;  // 1 B: saturating prefetches issued on this page (0..63)
        uint8_t meta;         // 1 B: bits[1:0]=4-way LRU, bit[2]=valid
        uint8_t pad;          // 1 B
    };
    static_assert(sizeof(AmtEntry) == 24, "AmtEntry must be exactly 24 bytes");

    struct StrideScore {
        uint16_t issued; // 2 B (halves when >= 256)
        uint16_t useful; // 2 B
    };
    static_assert(sizeof(StrideScore) == 4, "StrideScore must be exactly 4 bytes");

    LlcAmpmZone() { initialize(); }

    void initialize() {
        for (size_t s = 0; s < kAmtSets; ++s) {
            for (size_t w = 0; w < kAmtWays; ++w) {
                AmtEntry& e = amt_[s][w];
                e.access_mask = 0;
                e.pf_mask = 0;
                e.page_tag = 0;
                e.page_useful = 0;
                e.page_issued = 0;
                e.meta = static_cast<uint8_t>(w); // valid=0, lru=w
                e.pad = 0;
            }
        }
        for (size_t s = 0; s < kRpsatSets; ++s) {
            for (size_t w = 0; w < kRpsatWays; ++w) {
                rpsat_[s][w] = static_cast<uint32_t>(w) << 1; // valid=0, lru=w
            }
        }
        for (auto& sc : gsps_) {
            sc.issued = 0;
            sc.useful = 0;
        }
        epoch_issued_ = 0;
        epoch_useful_ = 0;
        total_ops_ = 0;
    }

    template <typename CacheT>
    void on_operate(CacheT* intern, uint64_t addr, uint8_t cache_hit,
                    bool useful_prefetch, access_type type, uint8_t bw) {
        // Observe both demand accesses (LOAD/RFO) and upstream L1D/L2C prefetches (PREFETCH).
        // ChampSim already filters out LLC's own prefetches (!pkt.prefetch_from_this).
        const bool is_demand = (type == access_type::LOAD || type == access_type::RFO);
        const bool is_up_pf = (type == access_type::PREFETCH);
        if (!is_demand && !is_up_pf) return;

        ++total_ops_;
        // Periodic anti-lockout decay over GSPS for smooth phase transitions
        if ((total_ops_ & 0x3FFFu) == 0u) {
            for (auto& sc : gsps_) {
                if (sc.issued >= 24u &&
                    static_cast<uint32_t>(sc.useful) * 4u < static_cast<uint32_t>(sc.issued)) {
                    sc.issued >>= 1;
                    sc.useful >>= 1;
                }
            }
        }

        const uint64_t cl_addr = addr >> 6;
        const uint64_t page = cl_addr >> 6;
        const int offset = static_cast<int>(cl_addr & 63u);
        const uint64_t bit = 1ULL << offset;

        // 1. AMT lookup / 4-way LRU allocation
        auto& set = amt_[page & (kAmtSets - 1u)];
        const uint32_t tag = static_cast<uint32_t>(page >> 9);
        size_t way = kAmtWays;
        for (size_t w = 0; w < kAmtWays; ++w) {
            if ((set[w].meta & 0x04u) != 0u && set[w].page_tag == tag) {
                way = w;
                break;
            }
        }
        if (way == kAmtWays) {
            size_t victim = 0;
            uint8_t max_lru = 0;
            for (size_t w = 0; w < kAmtWays; ++w) {
                if ((set[w].meta & 0x04u) == 0u) {
                    victim = w;
                    break;
                }
                const uint8_t l = set[w].meta & 0x03u;
                if (l >= max_lru) {
                    max_lru = l;
                    victim = w;
                }
            }
            way = victim;
            AmtEntry& v = set[way];
            v.access_mask = 0;
            v.pf_mask = 0;
            v.page_tag = tag;
            v.page_useful = 0;
            v.page_issued = 0;
            v.meta = static_cast<uint8_t>((v.meta & 0x03u) | 0x04u);
        }
        touch_amt_lru(set, way);
        AmtEntry& entry = set[way];

        // 2. Exact PREFETCH -> SUCCESS detection & GSPS attribution (for both demand and upstream PF hits)
        bool became_useful = false;
        if (((entry.pf_mask & bit) != 0ULL) && ((entry.access_mask & bit) == 0ULL)) {
            became_useful = true;
            if (entry.page_useful < 63u) ++entry.page_useful;
            if (epoch_useful_ < epoch_issued_) ++epoch_useful_;
            uint8_t sidx = 0;
            if (lookup_and_clear_rpsat(cl_addr, sidx)) {
                auto& sc = gsps_[sidx];
                if (sc.useful < sc.issued) {
                    ++sc.useful;
                }
            }
        }
        entry.access_mask |= bit;

        // 3. Emit ONLY on miss, useful prefetch hit, or exact AMT PREFETCH->SUCCESS
        if (cache_hit && !useful_prefetch && !became_useful) return;

        // Strict DRAM-BW halt thresholds (tighter for upstream PF triggers to protect LimitBW & 4C MC)
        if (bw >= 10u) return;
        if (is_up_pf && bw >= 8u) return;

        // Per-page negative-feedback brake (8-issue grace avoids braking on an active lookahead window)
        if (entry.page_issued >= 8u &&
            static_cast<uint32_t>(entry.page_useful) * 4u < static_cast<uint32_t>(entry.page_issued)) {
            return;
        }

        const uint32_t acc = (epoch_issued_ >= 64u)
                                 ? std::min<uint32_t>(100u, (100u * epoch_useful_) / epoch_issued_)
                                 : 60u;

        uint8_t max_deg = 0;
        uint8_t base_lookahead = 1;
        uint32_t min_stride_acc = 40u;

        if (is_up_pf) {
            if (bw <= 5u) {
                max_deg = (bw <= 3u && acc >= 75u) ? 3u : 2u;
                base_lookahead = 2u;
                min_stride_acc = 60u;
            } else { // bw 6..7
                max_deg = 1u;
                base_lookahead = 2u;
                min_stride_acc = 75u;
            }
        } else {
            if (bw <= 5u) {
                max_deg = (bw <= 3u && acc >= 75u) ? 4u : 3u;
                base_lookahead = (acc >= 60u) ? 2u : 1u;
                min_stride_acc = 40u;
            } else if (bw <= 7u) {
                max_deg = 2u;
                base_lookahead = 1u;
                min_stride_acc = 60u;
            } else { // bw 8..9
                max_deg = 1u;
                base_lookahead = 1u;
                min_stride_acc = 75u;
            }
        }

        if (acc < 30u) {
            if (is_up_pf || bw >= 6u) return;
            max_deg = 1u;
            base_lookahead = 1u;
            min_stride_acc = 80u;
        } else if (acc < 50u) {
            if (is_up_pf && bw >= 6u) return;
            max_deg = std::min<uint8_t>(max_deg, is_demand && bw <= 4u ? 2u : 1u);
            base_lookahead = 1u;
            min_stride_acc = std::min<uint32_t>(90u, min_stride_acc + 15u);
        }

        if (max_deg == 0u || intern == nullptr) return;

        // Lazy PQ occupancy query (at most once per operate, only if a candidate triggers)
        bool pq_queried = false;
        size_t pq_cap = 0;
        size_t pq_occ_cur = 0;
        const size_t pq_reserve = (bw >= 6u) ? 2u : 0u;

        auto try_emit = [&](int pf_off, uint8_t sidx) -> bool {
            if (pf_off < 0 || pf_off >= 64) return false;
            const uint64_t pf_bit = 1ULL << pf_off;
            if (((entry.access_mask | entry.pf_mask) & pf_bit) != 0ULL) return false;

            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
            if ((pf_cl >> 6) != page) return false; // Strict intra-4KB physical page invariant

            if (!pq_queried) {
                const auto pq_sz = intern->get_pq_size();
                const auto pq_occ = intern->get_pq_occupancy();
                pq_cap = pq_sz.empty() ? 0u : pq_sz.back();
                pq_occ_cur = pq_occ.empty() ? pq_cap : pq_occ.back();
                pq_queried = true;
            }
            if (pq_cap == 0u || pq_occ_cur + pq_reserve >= pq_cap) return false;

            if (intern->prefetch_line(champsim::address{pf_cl << 6}, true, 0)) {
                ++pq_occ_cur;
                entry.pf_mask |= pf_bit;
                if (entry.page_issued < 63u) ++entry.page_issued;

                ++epoch_issued_;
                if (epoch_issued_ >= 1024u) {
                    epoch_issued_ >>= 1;
                    epoch_useful_ >>= 1;
                }

                auto& sc = gsps_[sidx];
                ++sc.issued;
                if (sc.issued >= 256u) {
                    sc.issued >>= 1;
                    sc.useful >>= 1;
                }

                insert_rpsat(pf_cl, sidx);
                return true;
            }
            return false;
        };

        // Stage A: Order-Invariant Bidirectional Multi-Stride Scan (d = 1..31, k = +d then -d)
        // with anti-harmonic filtering and per-page adaptive lookahead ramp.
        uint8_t emitted = 0;
        int matched_pos_base = 0;
        int matched_neg_base = 0;

        auto has_acc = [&](int idx) -> bool {
            return (idx >= 0 && idx < 64) && (((entry.access_mask >> idx) & 1ULL) != 0ULL);
        };

        for (int d = 1; d <= 31 && emitted < max_deg; ++d) {
            const int ks[2] = {d, -d};
            for (int k : ks) {
                if (emitted >= max_deg) break;

                // Anti-harmonic filter: prevent multiples of an already-matched dense base stride
                // from spraying spurious prefetches while preserving independent stencil strides.
                const int base = (k > 0) ? matched_pos_base : matched_neg_base;
                if (base != 0 && (d % base) == 0) {
                    const int step = (k > 0) ? base : -base;
                    if (has_acc(offset - k + step) || has_acc(offset - k - step)) {
                        continue;
                    }
                }

                const uint8_t sidx = stride_to_idx(k);
                const auto& sc = gsps_[sidx];
                if (sc.issued >= 24u &&
                    100u * static_cast<uint32_t>(sc.useful) < min_stride_acc * static_cast<uint32_t>(sc.issued)) {
                    continue;
                }

                const bool m1 = has_acc(offset - k);
                const bool m2 = has_acc(offset - 2 * k);
                const bool m3 = has_acc(offset - 3 * k);

                bool matched = false;
                if (is_up_pf) {
                    matched = (bw >= 6u || acc < 55u) ? (m1 && m2 && m3) : (m1 && m2);
                } else {
                    const bool bracket = m1 && has_acc(offset + 2 * k);
                    const bool hot_small = (d <= 3) && m1 && (bw <= 4u) && (epoch_issued_ >= 32u) && (acc >= 55u) &&
                                           (sc.issued >= 16u) &&
                                           (100u * static_cast<uint32_t>(sc.useful) >= 65u * static_cast<uint32_t>(sc.issued));
                    if (bw >= 8u || (bw >= 6u && acc < 55u)) {
                        matched = (m1 && m2 && m3);
                    } else if (bw >= 6u) {
                        matched = (m1 && m2);
                    } else {
                        matched = (m1 && m2) || bracket || hot_small;
                    }
                }

                if (matched) {
                    if (m1 && m2) {
                        if (k > 0 && matched_pos_base == 0) matched_pos_base = d;
                        else if (k < 0 && matched_neg_base == 0) matched_neg_base = d;
                    }

                    uint8_t steps = (m1 && m2) ? base_lookahead : 1u;
                    if (m1 && m2 && m3 && acc >= 60u) {
                        const bool stride_good = (sc.issued < 16u)
                                                     ? (acc >= 65u)
                                                     : (100u * static_cast<uint32_t>(sc.useful) >=
                                                        70u * static_cast<uint32_t>(sc.issued));
                        if (stride_good) {
                            if (bw <= 3u && entry.page_useful >= 3u) {
                                steps = std::max<uint8_t>(steps, 6u);
                            } else if (bw <= 5u && entry.page_useful >= 1u) {
                                steps = std::max<uint8_t>(steps, 4u);
                            } else if (bw <= 5u) {
                                steps = std::max<uint8_t>(steps, 3u);
                            } else if (bw <= 7u && entry.page_useful >= 2u) {
                                steps = std::max<uint8_t>(steps, 2u);
                            }
                        }
                    }

                    for (uint8_t s = 1; s <= steps && emitted < max_deg; ++s) {
                        const int pf_off = offset + static_cast<int>(s) * k;
                        if (try_emit(pf_off, sidx)) {
                            ++emitted;
                        }
                    }
                }
            }
        }

        // Stage B: Strictly Low-BW Demand Dense Spatial Cluster Fill (fallback only when Stage A found no stride)
        if (is_demand && emitted == 0u && max_deg > 0u && bw <= 4u && epoch_issued_ >= 32u && acc >= 60u) {
            const auto& dsc = gsps_[kDensityStrideIdx];
            if (dsc.issued >= 32u &&
                100u * static_cast<uint32_t>(dsc.useful) < 55u * static_cast<uint32_t>(dsc.issued)) {
                return;
            }
            const int lo = std::max(0, offset - 4);
            const int hi = std::min(63, offset + 4);
            const int width = hi - lo + 1;
            const uint64_t win_mask = (width >= 64) ? ~0ULL : (((1ULL << width) - 1ULL) << lo);
            const int local_pop = __builtin_popcountll(entry.access_mask & win_mask);
            const int page_pop = __builtin_popcountll(entry.access_mask);
            if (local_pop >= 4 || (page_pop >= 10 && local_pop >= 3)) {
                const int cands[3] = {offset + 1, offset - 1, offset + 2};
                uint8_t cluster_emitted = 0;
                for (int cand : cands) {
                    if (emitted >= max_deg || cluster_emitted >= 2u) break;
                    if (try_emit(cand, kDensityStrideIdx)) {
                        ++emitted;
                        ++cluster_emitted;
                    }
                }
            }
        }
    }

private:
    // Maps signed stride k in [-31, +31] to [0, 62] (k=0 unused at 31);
    // index 63 is exclusively reserved for Stage-B Density Cluster.
    static constexpr uint8_t stride_to_idx(int k) {
        return static_cast<uint8_t>(k + 31);
    }

    static void touch_amt_lru(std::array<AmtEntry, kAmtWays>& set, size_t hit_w) {
        const uint8_t old_lru = set[hit_w].meta & 0x03u;
        for (size_t w = 0; w < kAmtWays; ++w) {
            const uint8_t l = set[w].meta & 0x03u;
            if (l < old_lru) {
                set[w].meta = static_cast<uint8_t>((set[w].meta & ~0x03u) | (l + 1u));
            }
        }
        set[hit_w].meta = static_cast<uint8_t>(set[hit_w].meta & ~0x03u);
    }

    static void touch_rpsat_lru(std::array<uint32_t, kRpsatWays>& set, size_t hit_w) {
        const uint32_t old_lru = (set[hit_w] >> 1) & 0x03u;
        for (size_t w = 0; w < kRpsatWays; ++w) {
            const uint32_t l = (set[w] >> 1) & 0x03u;
            if (l < old_lru) {
                set[w] = (set[w] & ~0x06u) | ((l + 1u) << 1);
            }
        }
        set[hit_w] &= ~0x06u;
    }

    bool lookup_and_clear_rpsat(uint64_t cl_addr, uint8_t& out_sidx) {
        auto& set = rpsat_[cl_addr & (kRpsatSets - 1u)];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & 0x7FFFFFu);
        for (size_t w = 0; w < kRpsatWays; ++w) {
            const uint32_t slot = set[w];
            if ((slot & 0x01u) != 0u && ((slot >> 9) == tag)) {
                out_sidx = static_cast<uint8_t>((slot >> 3) & 0x3Fu);
                set[w] = slot & ~0x01u; // clear valid, keep LRU permutation intact
                return true;
            }
        }
        return false;
    }

    void insert_rpsat(uint64_t pf_cl, uint8_t sidx) {
        auto& set = rpsat_[pf_cl & (kRpsatSets - 1u)];
        const uint32_t tag = static_cast<uint32_t>((pf_cl >> 8) & 0x7FFFFFu);
        size_t victim = kRpsatWays;
        for (size_t w = 0; w < kRpsatWays; ++w) {
            if ((set[w] & 0x01u) != 0u && ((set[w] >> 9) == tag)) {
                victim = w;
                break;
            }
        }
        if (victim == kRpsatWays) {
            uint32_t max_lru = 0;
            victim = 0;
            for (size_t w = 0; w < kRpsatWays; ++w) {
                if ((set[w] & 0x01u) == 0u) {
                    victim = w;
                    break;
                }
                const uint32_t l = (set[w] >> 1) & 0x03u;
                if (l >= max_lru) {
                    max_lru = l;
                    victim = w;
                }
            }
        }
        touch_rpsat_lru(set, victim);
        set[victim] = (tag << 9) | (static_cast<uint32_t>(sidx & 0x3Fu) << 3) | 0x01u;
    }

    std::array<std::array<AmtEntry, kAmtWays>, kAmtSets> amt_{};       // 49,152 B
    std::array<std::array<uint32_t, kRpsatWays>, kRpsatSets> rpsat_{}; //  4,096 B
    std::array<StrideScore, kGspsEntries> gsps_{};                     //    256 B
    uint32_t epoch_issued_ = 0;                                        //      4 B
    uint32_t epoch_useful_ = 0;                                        //      4 B
    uint32_t total_ops_ = 0;                                           //      4 B
};

static_assert(sizeof(LlcAmpmZone) == 53520, "LlcAmpmZone exact size check");
static_assert(sizeof(LlcAmpmZone) <= 60 * 1024, "LlcAmpmZone exceeds 60 KB budget");

} // namespace agent_llc_ns
