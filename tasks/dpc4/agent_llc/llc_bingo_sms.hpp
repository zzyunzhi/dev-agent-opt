#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "access_type.h"
#include "address.h"
#include "llc_core_guard_cluster.hpp"

namespace agent_llc_ns {

// Probabilistic Multi-Level Spatial Footprint Prefetcher (LLC-Bingo-SMS).
// Fixed-size hardware tables (~69.8 KB), O(1) hot path, zero heap allocations,
// zero mutable static/global state (4C multi-core clean), strictly intra-4KB physical page.
//
// Key mechanisms:
// - 512-page Accumulation Table (AT), allocated strictly on LLC misses so LLC-resident
//   pages never pollute AT or suppress emission on partially-resident pages.
// - Incremental immediate +1 confidence update on AT new-offset touch (zero 512-page
//   learning lag on sparse 2..5 line pages) paired with exact -1 negative decay on AT
//   eviction (including existing PHT decay on single-line evictions to learn true P(off|trig)).
// - Cooperative L2C/L1D useful_prefetch verification so timely LLC prefetches consumed by
//   upper-level prefetchers receive proper PVT credit and AT footprint reinforcement.
// - Dual-level Bingo PHT: PHT_EXACT (PC, trigger_offset) + PHT_REL (PC-relative [-32,+31])
//   + PHT_OFF (ip == 0 fallback), gated by get_dram_bw() (halting at bw >= 11) and PVT accuracy.
class LlcBingoSms {
public:
    static constexpr size_t kAtSets = 128;
    static constexpr size_t kAtWays = 4;
    static constexpr size_t kPhtSets = 256;
    static constexpr size_t kPhtWays = 4;
    static constexpr size_t kPhtOffEntries = 64;
    static constexpr size_t kPvtSets = 256;
    static constexpr size_t kPvtWays = 4;
    static constexpr size_t kMaxDegCap = 6;

    // 16 B exact: tracks active 4 KB physical page demand footprint
    struct AtEntry {
        uint64_t footprint = 0;       // 8 B: 64-bit demand access bitmap within 4 KB page
        uint32_t page_tag = 0;        // 4 B: static_cast<uint32_t>(page >> 7)
        uint16_t trigger_pc_sig = 0;  // 2 B: folded 16-bit PC hash (0 if ip == 0)
        uint8_t trigger_offset = 0;   // 1 B: [5:0]=offset, [6]=valid, [7]=reserved
        uint8_t meta = 0;             // 1 B: [1:0]=4-way LRU, [5:2]=touch_count (0..15), [7:6]=core_id (0..3)

        uint8_t offset() const noexcept { return trigger_offset & 0x3Fu; }
        bool valid() const noexcept { return (trigger_offset & 0x40u) != 0u; }

        uint8_t lru() const noexcept { return meta & 0x03u; }
        void set_lru(uint8_t r) noexcept {
            meta = static_cast<uint8_t>((meta & 0xFCu) | (r & 0x03u));
        }
        uint8_t touch_count() const noexcept { return static_cast<uint8_t>((meta >> 2) & 0x0Fu); }
        void set_touch_count(uint8_t tc) noexcept {
            const uint32_t clamped = tc > 15u ? 15u : static_cast<uint32_t>(tc);
            meta = static_cast<uint8_t>((static_cast<uint32_t>(meta) & 0xC3u) | (clamped << 2));
        }
        uint8_t core_id() const noexcept { return static_cast<uint8_t>((meta >> 6) & 0x03u); }
        void set_core_id(uint8_t cid) noexcept {
            meta = static_cast<uint8_t>((static_cast<uint32_t>(meta) & 0x3Fu) |
                                        ((static_cast<uint32_t>(cid) & 0x03u) << 6));
        }
    };
    static_assert(sizeof(AtEntry) == 16, "AtEntry must be exactly 16 bytes");

    // 28 B exact: bit-packed 64 x 3-bit saturating confidence counters (0..7)
    struct PhtEntry {
        std::array<uint8_t, 24> conf3{};  // 24 B: 192 bits = 64 * 3 bits
        uint16_t tag = 0;                 // 2 B: folded 16-bit event tag
        uint8_t train_cnt = 0;            // 1 B: saturating page commit count (0..255)
        uint8_t meta = 0;                 // 1 B: [1:0]=4-way LRU, [2]=valid

        uint8_t lru() const noexcept { return meta & 0x03u; }
        void set_lru(uint8_t r) noexcept {
            meta = static_cast<uint8_t>((meta & 0xFCu) | (r & 0x03u));
        }
        bool valid() const noexcept { return (meta & 0x04u) != 0u; }
        void set_valid(bool v) noexcept {
            if (v) {
                meta |= 0x04u;
            } else {
                meta &= static_cast<uint8_t>(~0x04u);
            }
        }

        uint8_t get_conf(uint8_t slot) const noexcept {
            const uint32_t bit = static_cast<uint32_t>(slot & 63u) * 3u;
            const uint32_t byte_idx = bit >> 3;
            const uint32_t bit_off = bit & 7u;
            if (bit_off <= 5u) {
                return static_cast<uint8_t>((static_cast<uint32_t>(conf3[byte_idx]) >> bit_off) &
                                            0x7u);
            }
            const uint32_t w = static_cast<uint32_t>(conf3[byte_idx]) |
                               (static_cast<uint32_t>(conf3[byte_idx + 1u]) << 8);
            return static_cast<uint8_t>((w >> bit_off) & 0x7u);
        }

        void set_conf(uint8_t slot, uint8_t val) noexcept {
            const uint32_t bit = static_cast<uint32_t>(slot & 63u) * 3u;
            const uint32_t byte_idx = bit >> 3;
            const uint32_t bit_off = bit & 7u;
            const uint32_t v = static_cast<uint32_t>(val & 0x7u);
            if (bit_off <= 5u) {
                const uint32_t b =
                    (static_cast<uint32_t>(conf3[byte_idx]) & ~(0x7u << bit_off)) | (v << bit_off);
                conf3[byte_idx] = static_cast<uint8_t>(b);
                return;
            }
            uint32_t w = static_cast<uint32_t>(conf3[byte_idx]) |
                         (static_cast<uint32_t>(conf3[byte_idx + 1u]) << 8);
            w = (w & ~(0x7u << bit_off)) | (v << bit_off);
            conf3[byte_idx] = static_cast<uint8_t>(w & 0xFFu);
            conf3[byte_idx + 1u] = static_cast<uint8_t>((w >> 8) & 0xFFu);
        }
    };
    static_assert(sizeof(PhtEntry) == 28, "PhtEntry must be exactly 28 bytes");

    LlcBingoSms() noexcept { initialize(); }

    void initialize() noexcept {
        for (auto& set : at_) {
            for (size_t w = 0; w < kAtWays; ++w) {
                set[w] = AtEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& set : pht_exact_) {
            for (size_t w = 0; w < kPhtWays; ++w) {
                set[w] = PhtEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& set : pht_rel_) {
            for (size_t w = 0; w < kPhtWays; ++w) {
                set[w] = PhtEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& e : pht_off_) {
            e = PhtEntry{};
        }
        for (auto& set : pvt_) {
            for (size_t w = 0; w < kPvtWays; ++w) {
                set[w] = static_cast<uint32_t>(w << 1);  // valid=0, lru=w
            }
        }
        epoch_issued_ = 0;
        epoch_useful_ = 0;
        rel_issued_ = 0;
        rel_useful_ = 0;
        off_issued_ = 0;
        off_useful_ = 0;
    }

    template <typename CacheT>
    uint8_t on_operate(CacheT* intern, uint64_t addr, uint64_t ip, uint8_t cache_hit,
                       bool useful_prefetch, access_type type, uint8_t eff_bw,
                       LlcCoreGuardCluster& guard, uint8_t core_id, uint8_t pc_idx,
                       bool l2_congested) {
        const bool is_demand = (type == access_type::LOAD || type == access_type::RFO);
        const bool is_coop_pf_hit = (type == access_type::PREFETCH && useful_prefetch);
        if (!is_demand && !is_coop_pf_hit) {
            return 0u;
        }

        const uint64_t cl_addr = addr >> 6;
        const uint64_t page = cl_addr >> 6;
        const uint8_t offset = static_cast<uint8_t>(cl_addr & 63u);

        // 1. Closed-loop PVT verification check (catches demand timely/late hits AND
        //    timely upper-level useful_prefetch hits on lines filled by LLC)
        pvt_check_hit(cl_addr);

        // 2. Accumulation Table (AT) lookup
        const size_t at_set_idx = static_cast<size_t>(page & (kAtSets - 1u));
        const uint32_t at_tag = static_cast<uint32_t>(page >> 7);
        auto& at_set = at_[at_set_idx];

        size_t hit_way = kAtWays;
        for (size_t w = 0; w < kAtWays; ++w) {
            if (at_set[w].valid() && at_set[w].page_tag == at_tag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way < kAtWays) {
            // AT hit: update LRU and immediately reinforce newly touched offset (+1) in PHT
            at_touch_lru(at_set, hit_way);
            AtEntry& e = at_set[hit_way];
            const uint64_t bit = 1ULL << offset;
            if ((e.footprint & bit) == 0ULL) {
                e.footprint |= bit;
                uint8_t tc = e.touch_count();
                const bool is_second_touch = (tc == 1u);
                if (tc < 15u) {
                    ++tc;
                    e.set_touch_count(tc);
                }
                on_at_new_touch(e, offset, is_second_touch);
            }
            return 0u;  // No re-emission on already-active pages
        }

        // Only allocate a new AT entry and trigger prefetching on demand LLC MISSES.
        // Pages hitting in LLC never pollute AT or block emission on partially-resident pages.
        if (!is_demand || cache_hit != 0u) {
            return 0u;
        }

        const uint16_t pc_sig = fold_pc(ip);

        // Select invalid or LRU victim in AT.
        // In 4C multi-core, enforce a 50% soft-quota so an over-quota core evicts its own LRU entry first.
        constexpr uint16_t kAtSoftQuota = static_cast<uint16_t>((kAtSets * kAtWays) / 2);
        const bool mc_mode = guard.is_multicore();
        size_t victim = 0;
        size_t invalid_way = kAtWays;
        size_t over_quota_way = kAtWays;
        uint8_t over_quota_max_lru = 0;
        size_t lru_way = 0;
        uint8_t max_lru = 0;
        for (size_t w = 0; w < kAtWays; ++w) {
            if (!at_set[w].valid()) {
                invalid_way = w;
                break;
            }
            const uint8_t r = at_set[w].lru();
            if (r >= max_lru) {
                max_lru = r;
                lru_way = w;
            }
            if (mc_mode && guard.at_resident(at_set[w].core_id()) > kAtSoftQuota) {
                if (over_quota_way == kAtWays || r >= over_quota_max_lru) {
                    over_quota_max_lru = r;
                    over_quota_way = w;
                }
            }
        }
        victim = (invalid_way < kAtWays) ? invalid_way
                                         : ((over_quota_way < kAtWays) ? over_quota_way : lru_way);

        if (at_set[victim].valid()) {
            guard.on_at_evict_core(at_set[victim].core_id());
            on_at_evict(at_set[victim]);
        }

        // Initialize new AT entry (preserve LRU permutation via at_touch_lru)
        at_touch_lru(at_set, victim);
        AtEntry& ne = at_set[victim];
        ne.footprint = (1ULL << offset);
        ne.page_tag = at_tag;
        ne.trigger_pc_sig = pc_sig;
        ne.trigger_offset = static_cast<uint8_t>(0x40u | offset);
        ne.set_touch_count(1u);
        ne.set_core_id(core_id);
        guard.on_at_insert_core(core_id);

        // 3. Core-aware fairness, PC-pollution & BW-gated prefetch emission (AT miss AND !cache_hit)
        if (intern == nullptr) {
            return 0u;
        }
        const uint8_t guard_deg_cap =
            guard.allow_bingo_degree(core_id, pc_idx, eff_bw, l2_congested);
        if (guard_deg_cap == 0u) {
            return 0u;
        }

        const uint32_t global_acc =
            (epoch_issued_ >= 64u)
                ? std::min<uint32_t>(100u, (100u * epoch_useful_) / epoch_issued_)
                : 75u;
        // In 4C multi-core, isolate per-core accuracy so a noisy neighbor never degrades a good core
        const uint32_t acc = mc_mode ? guard.core_acc_pct(core_id) : global_acc;
        const uint32_t rel_acc = (rel_issued_ >= 64u)
                                     ? std::min<uint32_t>(100u, (100u * rel_useful_) / rel_issued_)
                                     : 70u;

        uint8_t min_conf = 3u;
        uint8_t max_deg = 6u;
        uint8_t rel_min_conf = 4u;
        uint8_t rel_train_req = 3u;
        uint8_t rel_cap = 4u;

        if (eff_bw <= 4u) {
            min_conf = (acc >= 60u) ? 2u : 3u;
            max_deg = 6u;
            rel_min_conf = (rel_acc >= 60u) ? min_conf : static_cast<uint8_t>(min_conf + 1u);
            rel_train_req = (rel_acc >= 60u) ? 2u : 3u;
            rel_cap = 4u;
        } else if (eff_bw <= 6u) {
            min_conf = 3u;
            max_deg = 4u;
            rel_min_conf = (rel_acc >= 65u) ? 3u : 4u;
            rel_train_req = 3u;
            rel_cap = 3u;
        } else if (eff_bw <= 8u) {
            min_conf = 5u;
            max_deg = 2u;
            rel_min_conf = 6u;
            rel_train_req = 3u;
            rel_cap = 2u;
        } else {
            // eff_bw 9..11 (eff_bw==11 only reaches here if core_acc>=75% && !l2_congested)
            min_conf = 6u;
            max_deg = 1u;
            rel_min_conf = 7u;
            rel_train_req = 4u;
            rel_cap = 1u;
        }

        // Closed-loop accuracy throttle
        if (acc < 35u) {
            if (eff_bw >= 7u) {
                return 0u;
            }
            min_conf = 7u;
            max_deg = 1u;
            rel_min_conf = 7u;
            rel_cap = 1u;
        } else if (acc < 50u) {
            min_conf = std::min<uint8_t>(7u, static_cast<uint8_t>(min_conf + 1u));
            max_deg = std::min<uint8_t>(max_deg, 2u);
            rel_min_conf = std::min<uint8_t>(7u, static_cast<uint8_t>(rel_min_conf + 1u));
            rel_cap = std::min<uint8_t>(rel_cap, 2u);
        }

        max_deg = std::min<uint8_t>(max_deg, guard_deg_cap);
        rel_cap = std::min<uint8_t>(rel_cap, guard_deg_cap);

        std::array<uint8_t, kMaxDegCap> cand_off{};
        std::array<uint8_t, kMaxDegCap> cand_conf{};
        std::array<uint8_t, kMaxDegCap> cand_dist{};
        size_t cand_cnt = 0;

        auto push_cand = [&](uint8_t pf_off, uint8_t conf, uint8_t cap) noexcept {
            const uint8_t dist = (pf_off >= offset) ? static_cast<uint8_t>(pf_off - offset)
                                                    : static_cast<uint8_t>(offset - pf_off);
            size_t pos = cand_cnt;
            while (pos > 0u) {
                const uint8_t prev_c = cand_conf[pos - 1u];
                const uint8_t prev_d = cand_dist[pos - 1u];
                const uint8_t prev_o = cand_off[pos - 1u];
                const bool better = (conf > prev_c) ||
                                    (conf == prev_c && dist < prev_d) ||
                                    (conf == prev_c && dist == prev_d && pf_off > prev_o);
                if (!better) {
                    break;
                }
                if (pos < cap) {
                    cand_off[pos] = prev_o;
                    cand_conf[pos] = prev_c;
                    cand_dist[pos] = prev_d;
                }
                --pos;
            }
            if (pos < cap) {
                cand_off[pos] = pf_off;
                cand_conf[pos] = conf;
                cand_dist[pos] = dist;
                if (cand_cnt < cap) {
                    ++cand_cnt;
                }
            }
        };

        bool src_is_rel = false;
        bool src_is_off = false;
        bool exact_authoritative = false;

        // Tier 1: PHT_EXACT (PC, trigger_offset)
        if (pc_sig != 0u) {
            if (PhtEntry* ex = pht_find(pht_exact_, exact_key(pc_sig, offset), /*touch_lru=*/true)) {
                if (ex->train_cnt >= 2u) {
                    if (ex->train_cnt >= 4u) {
                        exact_authoritative = true;
                    }
                    for (uint8_t pf_off = 0; pf_off < 64u; ++pf_off) {
                        if (pf_off == offset) continue;
                        const uint8_t c = ex->get_conf(pf_off);
                        if (c >= min_conf) {
                            push_cand(pf_off, c, max_deg);
                        }
                    }
                }
            }
        }

        // Tier 2: PHT_REL (PC-relative deltas in [-32, +31]) when exact has no authoritative prediction
        if (cand_cnt == 0u && !exact_authoritative && pc_sig != 0u && rel_acc >= 45u) {
            if (PhtEntry* rl = pht_find(pht_rel_, rel_key(pc_sig), /*touch_lru=*/true)) {
                if (rl->train_cnt >= rel_train_req) {
                    const uint8_t cap = std::min<uint8_t>(max_deg, rel_cap);
                    for (int d = -32; d <= 31; ++d) {
                        if (d == 0) continue;
                        const int pf_off_i = static_cast<int>(offset) + d;
                        if (pf_off_i < 0 || pf_off_i >= 64) continue;
                        const uint8_t c = rl->get_conf(static_cast<uint8_t>(d + 32));
                        if (c >= rel_min_conf) {
                            push_cand(static_cast<uint8_t>(pf_off_i), c, cap);
                        }
                    }
                    if (cand_cnt > 0u) {
                        src_is_rel = true;
                    }
                }
            }
        }

        // Tier 3: PHT_OFF direct-mapped fallback (ONLY when ip == 0 and eff_bw <= 6)
        if (cand_cnt == 0u && pc_sig == 0u && eff_bw <= 6u) {
            const PhtEntry& oe = pht_off_[offset];
            if (oe.valid() && oe.train_cnt >= 4u) {
                const uint8_t off_min_conf = std::max<uint8_t>(5u, min_conf);
                const uint8_t off_cap = std::min<uint8_t>(max_deg, 2u);
                for (uint8_t pf_off = 0; pf_off < 64u; ++pf_off) {
                    if (pf_off == offset) continue;
                    const uint8_t c = oe.get_conf(pf_off);
                    if (c >= off_min_conf) {
                        push_cand(pf_off, c, off_cap);
                    }
                }
                if (cand_cnt > 0u) {
                    src_is_off = true;
                }
            }
        }

        // Emit selected candidates strictly within the same 4 KB physical page
        uint8_t issued_cnt = 0;
        for (size_t i = 0; i < cand_cnt; ++i) {
            const uint8_t pf_off = cand_off[i];
            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
            if ((pf_cl >> 6) != page) {
                continue;  // Hardware invariant: never cross 4 KB physical page
            }
            if (pvt_contains(pf_cl) || guard.pvt_contains(pf_cl)) {
                continue;
            }
            const auto pq_sz = intern->get_pq_size();
            const auto pq_occ = intern->get_pq_occupancy();
            const size_t reserve = (eff_bw >= 7u) ? 2u : 0u;
            if (pq_sz.empty() || pq_occ.empty() || pq_occ.back() + reserve >= pq_sz.back()) {
                break;
            }
            if (intern->prefetch_line(champsim::address{pf_cl << 6}, true, 0)) {
                pvt_insert(pf_cl, src_is_rel);
                guard.pvt_insert(pf_cl, core_id, pc_idx, /*is_cluster=*/false);
                ++issued_cnt;
                ++epoch_issued_;
                if (epoch_issued_ >= 1024u) {
                    epoch_issued_ >>= 1;
                    epoch_useful_ >>= 1;
                }
                if (src_is_rel) {
                    ++rel_issued_;
                    if (rel_issued_ >= 512u) {
                        rel_issued_ >>= 1;
                        rel_useful_ >>= 1;
                    }
                }
                if (src_is_off) {
                    ++off_issued_;
                    if (off_issued_ >= 512u) {
                        off_issued_ >>= 1;
                        off_useful_ >>= 1;
                    }
                }
            }
        }
        return issued_cnt;
    }

    bool pvt_contains(uint64_t cl_addr) const noexcept {
        const auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & 0x07FFFFFFu);
        for (size_t w = 0; w < kPvtWays; ++w) {
            if ((set[w] & kPvtValidMask) != 0u && (set[w] >> 5) == tag) {
                return true;
            }
        }
        return false;
    }

private:
    static constexpr uint32_t kPvtValidMask = 0x10u;
    static constexpr uint32_t kPvtHitCountedMask = 0x08u;
    static constexpr uint32_t kPvtLruMask = 0x06u;
    static constexpr uint32_t kPvtSrcRelMask = 0x01u;

    static uint16_t fold_pc(uint64_t ip) noexcept {
        if (ip == 0ULL) {
            return 0u;
        }
        uint64_t x = ip ^ (ip >> 16) ^ (ip >> 32);
        x ^= (x >> 11);
        const uint16_t folded = static_cast<uint16_t>(x & 0xFFFFu);
        return folded ? folded : static_cast<uint16_t>(1u);
    }

    static uint32_t exact_key(uint16_t pc_sig, uint8_t offset) noexcept {
        return (static_cast<uint32_t>(pc_sig) * 2654435761u) ^
               (static_cast<uint32_t>(offset) * 40503u);
    }

    static uint32_t rel_key(uint16_t pc_sig) noexcept {
        return static_cast<uint32_t>(pc_sig) * 2246822519u;
    }

    static void at_touch_lru(std::array<AtEntry, kAtWays>& set, size_t hit_way) noexcept {
        const uint8_t old_lru = set[hit_way].lru();
        for (size_t w = 0; w < kAtWays; ++w) {
            if (w == hit_way) {
                set[w].set_lru(0u);
            } else {
                const uint8_t r = set[w].lru();
                if (r < old_lru) {
                    set[w].set_lru(static_cast<uint8_t>(r + 1u));
                }
            }
        }
    }

    static void pht_touch_lru(std::array<PhtEntry, kPhtWays>& set, size_t hit_way) noexcept {
        const uint8_t old_lru = set[hit_way].lru();
        for (size_t w = 0; w < kPhtWays; ++w) {
            if (w == hit_way) {
                set[w].set_lru(0u);
            } else {
                const uint8_t r = set[w].lru();
                if (r < old_lru) {
                    set[w].set_lru(static_cast<uint8_t>(r + 1u));
                }
            }
        }
    }

    static PhtEntry* pht_find(std::array<std::array<PhtEntry, kPhtWays>, kPhtSets>& table,
                              uint32_t key, bool touch_lru) noexcept {
        const size_t set_idx = static_cast<size_t>(key & (kPhtSets - 1u));
        const uint16_t tag = static_cast<uint16_t>((key >> 8) & 0xFFFFu);
        auto& set = table[set_idx];
        for (size_t w = 0; w < kPhtWays; ++w) {
            if (set[w].valid() && set[w].tag == tag) {
                if (touch_lru) {
                    pht_touch_lru(set, w);
                }
                return &set[w];
            }
        }
        return nullptr;
    }

    static PhtEntry& pht_find_or_alloc(std::array<std::array<PhtEntry, kPhtWays>, kPhtSets>& table,
                                       uint32_t key) noexcept {
        if (PhtEntry* hit = pht_find(table, key, /*touch_lru=*/true)) {
            return *hit;
        }
        const size_t set_idx = static_cast<size_t>(key & (kPhtSets - 1u));
        const uint16_t tag = static_cast<uint16_t>((key >> 8) & 0xFFFFu);
        auto& set = table[set_idx];

        size_t victim = 0;
        uint8_t max_lru = 0;
        for (size_t w = 0; w < kPhtWays; ++w) {
            if (!set[w].valid()) {
                victim = w;
                break;
            }
            const uint8_t r = set[w].lru();
            if (r >= max_lru) {
                max_lru = r;
                victim = w;
            }
        }

        pht_touch_lru(set, victim);
        PhtEntry& e = set[victim];
        e.conf3.fill(0u);
        e.tag = tag;
        e.train_cnt = 0u;
        e.set_valid(true);
        return e;
    }

    // Immediate O(1) positive reinforcement when a new offset is touched in an active page
    void on_at_new_touch(const AtEntry& entry, uint8_t new_off, bool is_second_touch) noexcept {
        const uint8_t trig_off = entry.offset();
        if (new_off == trig_off) {
            return;
        }

        if (entry.trigger_pc_sig != 0u) {
            // Update PHT_EXACT
            PhtEntry* ex = is_second_touch
                               ? &pht_find_or_alloc(pht_exact_,
                                                    exact_key(entry.trigger_pc_sig, trig_off))
                               : pht_find(pht_exact_, exact_key(entry.trigger_pc_sig, trig_off),
                                          /*touch_lru=*/true);
            if (ex != nullptr) {
                if (is_second_touch && ex->train_cnt < 255u) {
                    ++ex->train_cnt;
                }
                const uint8_t c = ex->get_conf(new_off);
                if (c < 7u) {
                    ex->set_conf(new_off, static_cast<uint8_t>(c + 1u));
                }
            }

            // Update PHT_REL (strictly for relative deltas in [-32, +31])
            const int d = static_cast<int>(new_off) - static_cast<int>(trig_off);
            PhtEntry* rl = is_second_touch
                               ? &pht_find_or_alloc(pht_rel_, rel_key(entry.trigger_pc_sig))
                               : pht_find(pht_rel_, rel_key(entry.trigger_pc_sig),
                                          /*touch_lru=*/true);
            if (rl != nullptr) {
                if (is_second_touch && rl->train_cnt < 255u) {
                    ++rl->train_cnt;
                }
                if (d >= -32 && d <= 31) {
                    const uint8_t slot = static_cast<uint8_t>(d + 32);
                    const uint8_t c = rl->get_conf(slot);
                    if (c < 7u) {
                        rl->set_conf(slot, static_cast<uint8_t>(c + 1u));
                    }
                }
            }
        } else {
            // Update PHT_OFF fallback for ip == 0
            PhtEntry& oe = pht_off_[trig_off];
            oe.set_valid(true);
            if (is_second_touch && oe.train_cnt < 255u) {
                ++oe.train_cnt;
            }
            const uint8_t c = oe.get_conf(new_off);
            if (c < 7u) {
                oe.set_conf(new_off, static_cast<uint8_t>(c + 1u));
            }
        }
    }

    // Exact negative decay of untouched offsets upon AT eviction (without allocating new entries,
    // so single-line pages never pollute PHT yet still decay over-optimistic existing entries).
    void on_at_evict(const AtEntry& victim) noexcept {
        const uint8_t trig_off = victim.offset();
        const uint64_t fp = victim.footprint;

        if (victim.trigger_pc_sig != 0u) {
            if (PhtEntry* ex = pht_find(pht_exact_, exact_key(victim.trigger_pc_sig, trig_off),
                                        /*touch_lru=*/false)) {
                for (uint8_t off = 0; off < 64u; ++off) {
                    if (off == trig_off) continue;
                    if (((fp >> off) & 1ULL) == 0ULL) {
                        const uint8_t c = ex->get_conf(off);
                        if (c > 0u) {
                            ex->set_conf(off, static_cast<uint8_t>(c - 1u));
                        }
                    }
                }
            }

            if (PhtEntry* rl =
                    pht_find(pht_rel_, rel_key(victim.trigger_pc_sig), /*touch_lru=*/false)) {
                for (int d = -32; d <= 31; ++d) {
                    if (d == 0) continue;
                    const int off = static_cast<int>(trig_off) + d;
                    if (off < 0 || off >= 64) continue;
                    if (((fp >> off) & 1ULL) == 0ULL) {
                        const uint8_t slot = static_cast<uint8_t>(d + 32);
                        const uint8_t c = rl->get_conf(slot);
                        if (c > 0u) {
                            rl->set_conf(slot, static_cast<uint8_t>(c - 1u));
                        }
                    }
                }
            }
        } else {
            PhtEntry& oe = pht_off_[trig_off];
            if (oe.valid()) {
                for (uint8_t off = 0; off < 64u; ++off) {
                    if (off == trig_off) continue;
                    if (((fp >> off) & 1ULL) == 0ULL) {
                        const uint8_t c = oe.get_conf(off);
                        if (c > 0u) {
                            oe.set_conf(off, static_cast<uint8_t>(c - 1u));
                        }
                    }
                }
            }
        }
    }

    static uint8_t pvt_get_lru(uint32_t entry) noexcept {
        return static_cast<uint8_t>((entry & kPvtLruMask) >> 1);
    }

    static void pvt_set_lru(uint32_t& entry, uint8_t r) noexcept {
        entry = (entry & ~kPvtLruMask) | (static_cast<uint32_t>(r & 0x3u) << 1);
    }

    void pvt_check_hit(uint64_t cl_addr) noexcept {
        auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & 0x07FFFFFFu);
        for (size_t w = 0; w < kPvtWays; ++w) {
            if ((set[w] & kPvtValidMask) != 0u && (set[w] >> 5) == tag) {
                if ((set[w] & kPvtHitCountedMask) == 0u) {
                    set[w] |= kPvtHitCountedMask;
                    ++epoch_useful_;
                    if ((set[w] & kPvtSrcRelMask) != 0u) {
                        ++rel_useful_;
                    }
                }
                return;
            }
        }
    }

    void pvt_insert(uint64_t cl_addr, bool src_is_rel) noexcept {
        auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & 0x07FFFFFFu);

        size_t victim = 0;
        uint8_t max_lru = 0;
        for (size_t w = 0; w < kPvtWays; ++w) {
            if ((set[w] & kPvtValidMask) == 0u) {
                victim = w;
                break;
            }
            const uint8_t r = pvt_get_lru(set[w]);
            if (r >= max_lru) {
                max_lru = r;
                victim = w;
            }
        }

        const uint8_t old_lru = pvt_get_lru(set[victim]);
        set[victim] = (tag << 5) | kPvtValidMask | (src_is_rel ? kPvtSrcRelMask : 0u);  // lru = 0
        for (size_t w = 0; w < kPvtWays; ++w) {
            if (w == victim) continue;
            const uint8_t r = pvt_get_lru(set[w]);
            if (r < old_lru) {
                pvt_set_lru(set[w], static_cast<uint8_t>(r + 1u));
            }
        }
    }

    // Fixed-size hardware state (ordered by descending alignment for zero padding)
    std::array<std::array<AtEntry, kAtWays>, kAtSets> at_{};           // 8,192 B (align 8)
    std::array<std::array<uint32_t, kPvtWays>, kPvtSets> pvt_{};       // 4,096 B (align 4)
    uint32_t epoch_issued_ = 0;                                        // 4 B
    uint32_t epoch_useful_ = 0;                                        // 4 B
    uint32_t rel_issued_ = 0;                                          // 4 B
    uint32_t rel_useful_ = 0;                                          // 4 B
    uint32_t off_issued_ = 0;                                          // 4 B
    uint32_t off_useful_ = 0;                                          // 4 B
    std::array<std::array<PhtEntry, kPhtWays>, kPhtSets> pht_exact_{}; // 28,672 B (align 2)
    std::array<std::array<PhtEntry, kPhtWays>, kPhtSets> pht_rel_{};   // 28,672 B (align 2)
    std::array<PhtEntry, kPhtOffEntries> pht_off_{};                   // 1,792 B (align 2)
};

static_assert(sizeof(LlcBingoSms) == 71448,
              "LlcBingoSms storage size mismatch (expected 71,448 B)");

}  // namespace agent_llc_ns
