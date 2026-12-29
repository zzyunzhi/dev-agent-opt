#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "access_type.h"
#include "address.h"

namespace agent_llc_ns {

// 180 KB Core-Partitioned LLC Bingo-SMS & Active-Page Bidirectional Delta/Cluster Engine.
// Fixed-size hardware tables (exact 180,368 B = 176.14 KB <= 262,144 B DPC-4 LLC cap),
// O(1) hot path, zero heap allocations, zero mutable static/global state (4C multi-core clean),
// strictly physical intra-4KB-page ONLY ((pf_cl >> 6) == page).
//
// Components:
// 1. Core-Aware Accumulation Table (AT: 256 sets x 8 ways = 2,048 active 4 KB pages, 32,768 B
//    + 1,024 B packed 3-bit exact LRU), with 4C soft per-core way cap (<= 4/8 ways).
// 2. Core-Salted Expanded Bingo PHTs (121,856 B):
//    - PHT_EXACT: 512 sets x 4 ways (57,344 B), key salted with core_id
//    - PHT_REL:   512 sets x 4 ways (57,344 B), key salted with core_id
//    - PHT_OFF:   4 cores x 64 offsets (7,168 B), strictly private per core (ip == 0)
//    - Long-horizon periodic PHT aging every 64 AT evictions (full sweep every 32,768 evictions).
// 3. 4x Core-Aware Prefetch Verification Table (PVT: 512 sets x 8 ways = 4,096 entries, 16,384 B)
//    tracking per-core, per-engine (EXACT, REL, OFF, DELTA_CLUSTER) accuracy independently.
// 4. Upstream L1D/L2C Prefetch Deduplication Filter (256 sets x 4 ways = 1,024 entries, 4,096 B)
//    suppressing duplicate LLC-to-DRAM prefetches for lines already missed at LLC by upper levels.
// 5. Active-Page Bidirectional Short-Delta Markov (4 cores x 128 states x 8 B = 4,096 B) &
//    Dense-Cluster Continuation Engine (0 extra table bytes), guarded by per-core cross-page
//    scatter EWMA gate, DRAM BW <= 8 cap, and independent per-core PVT accuracy gating.
class LlcMultiCoreSpatialEngine {
public:
    static constexpr size_t kMaxCores = 4;
    static constexpr size_t kAtSets = 256;
    static constexpr size_t kAtWays = 8;
    static constexpr size_t kAtSoftCoreCap = 4;
    static constexpr size_t kPhtSets = 512;
    static constexpr size_t kPhtWays = 4;
    static constexpr size_t kPhtOffEntries = 64;
    static constexpr size_t kPvtSets = 512;
    static constexpr size_t kPvtWays = 8;
    static constexpr size_t kDedupSets = 256;
    static constexpr size_t kDedupWays = 4;
    static constexpr size_t kMarkovStates = 128;
    static constexpr size_t kGlobalMarkovBase = 72;
    static constexpr size_t kMaxDegCap = 8;

    enum SrcEngine : uint8_t {
        kEngExact = 0,
        kEngRel = 1,
        kEngOff = 2,
        kEngDeltaCluster = 3,
    };

    // 16 B exact: tracks active 4 KB physical page demand footprint and per-page delta state
    struct AtEntry {
        uint64_t footprint = 0;        // 8 B: 64-bit demand access bitmap within 4 KB page
        uint32_t page_tag_delta = 0;   // 4 B: [26:0]=(page >> 8) & 0x07FFFFFFu, [31:27]=prev_delta_enc
        uint16_t trigger_pc_sig = 0;   // 2 B: folded 16-bit PC hash (0 if ip == 0)
        uint8_t trigger_off_flags = 0; // 1 B: [5:0]=trigger_offset, [6]=valid, [7]=cluster_emitted
        uint8_t last_off_core = 0;     // 1 B: [5:0]=last_offset, [7:6]=core_id (0..3)

        static constexpr uint32_t kPageTagMask = 0x07FFFFFFu;
        static constexpr uint32_t kPrevDeltaShift = 27u;

        uint32_t page_tag() const noexcept { return page_tag_delta & kPageTagMask; }
        uint8_t prev_delta_enc() const noexcept {
            return static_cast<uint8_t>((page_tag_delta >> kPrevDeltaShift) & 0x1Fu);
        }
        void set_page_tag_and_delta(uint32_t tag27, uint8_t d_enc) noexcept {
            page_tag_delta = (tag27 & kPageTagMask) |
                             (static_cast<uint32_t>(d_enc & 0x1Fu) << kPrevDeltaShift);
        }
        void set_prev_delta_enc(uint8_t d_enc) noexcept {
            page_tag_delta = (page_tag_delta & kPageTagMask) |
                             (static_cast<uint32_t>(d_enc & 0x1Fu) << kPrevDeltaShift);
        }

        uint8_t trigger_offset() const noexcept { return trigger_off_flags & 0x3Fu; }
        bool valid() const noexcept { return (trigger_off_flags & 0x40u) != 0u; }
        bool cluster_emitted() const noexcept { return (trigger_off_flags & 0x80u) != 0u; }
        void set_cluster_emitted(bool v) noexcept {
            if (v) {
                trigger_off_flags |= 0x80u;
            } else {
                trigger_off_flags &= static_cast<uint8_t>(~0x80u);
            }
        }

        uint8_t last_offset() const noexcept { return last_off_core & 0x3Fu; }
        uint8_t core_id() const noexcept {
            return static_cast<uint8_t>((last_off_core >> 6) & 0x03u);
        }
        void set_last_offset(uint8_t off) noexcept {
            last_off_core = static_cast<uint8_t>((last_off_core & 0xC0u) | (off & 0x3Fu));
        }
        void set_last_off_core(uint8_t off, uint8_t core) noexcept {
            last_off_core = static_cast<uint8_t>(((core & 0x03u) << 6) | (off & 0x3Fu));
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

    // 8 B exact: top-3 signed short deltas [-8..+8] per (prev_delta, page_quadrant) state
    struct DeltaMarkovEntry {
        int8_t d1 = 0;
        int8_t d2 = 0;
        int8_t d3 = 0;
        uint8_t c1 = 0;
        uint8_t c2 = 0;
        uint8_t c3 = 0;
        uint8_t total = 0;
        uint8_t flags = 0;
    };
    static_assert(sizeof(DeltaMarkovEntry) == 8, "DeltaMarkovEntry must be exactly 8 bytes");

    // 32 B exact per core (4 cores x 32 B = 128 B): isolated accuracy & scatter telemetry
    struct CoreStats {
        std::array<uint16_t, 4> issued{};   // 8 B: per-engine issued (halved at >= 256)
        std::array<uint16_t, 4> useful{};   // 8 B: per-engine useful
        uint16_t sms_issued = 0;            // 2 B: aggregate SMS (EXACT+REL+OFF) issued
        uint16_t sms_useful = 0;            // 2 B: aggregate SMS useful
        uint16_t multi_touch_ema_q8 = 128;  // 2 B: Q0.8 EWMA of multi-touch pages (0..255)
        uint16_t markov_access_cnt = 0;     // 2 B: counter for periodic 1-entry Markov aging
        uint16_t evict_cnt = 0;             // 2 B: per-core AT eviction counter
        uint16_t reserved16 = 0;            // 2 B: reserved
        uint8_t markov_age_cursor = 0;      // 1 B: 0..127 sweep cursor for delta_markov_
        std::array<uint8_t, 3> reserved8{}; // 3 B: reserved
    };
    static_assert(sizeof(CoreStats) == 32, "CoreStats must be exactly 32 bytes");

    LlcMultiCoreSpatialEngine() noexcept { initialize(); }

    void initialize() noexcept {
        for (size_t s = 0; s < kAtSets; ++s) {
            uint32_t lru_pack = 0u;
            for (size_t w = 0; w < kAtWays; ++w) {
                at_[s][w] = AtEntry{};
                at_set_lru(lru_pack, w, static_cast<uint8_t>(w));
            }
            at_lru_packed_[s] = lru_pack;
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
        for (auto& core_tbl : pht_off_) {
            for (auto& e : core_tbl) {
                e = PhtEntry{};
            }
        }
        for (auto& set : pvt_) {
            for (size_t w = 0; w < kPvtWays; ++w) {
                set[w] = static_cast<uint32_t>(w);  // valid=0, lru=w
            }
        }
        for (auto& set : upper_pf_dedup_) {
            for (size_t w = 0; w < kDedupWays; ++w) {
                set[w] = static_cast<uint32_t>(w);  // valid=0, lru=w
            }
        }
        for (auto& cs : core_stats_) {
            cs = CoreStats{};
            cs.multi_touch_ema_q8 = 128u;
        }
        for (auto& core_m : delta_markov_) {
            for (auto& e : core_m) {
                e = DeltaMarkovEntry{};
            }
        }
        at_evict_cnt_ = 0u;
        pht_age_cursor_ = 0u;
        total_ops_ = 0u;
        markov_age_seq_ = 0u;
    }

    // Called from agent_llc::prefetcher_cache_fill when a valid line is evicted from LLC.
    // Keeps upper_pf_dedup_ and PVT coherent with actual LLC residency.
    void on_evict(uint64_t evicted_addr) noexcept {
        if (evicted_addr == 0ULL) {
            return;
        }
        const uint64_t ev_cl = evicted_addr >> 6;
        upper_dedup_invalidate(ev_cl);
        pvt_invalidate(ev_cl);
    }

    template <typename CacheT>
    void on_operate(CacheT* intern, uint64_t addr, uint64_t ip, uint8_t cache_hit,
                    bool useful_prefetch, access_type type, uint8_t bw, uint8_t cpu_raw,
                    bool multi_core) {
        ++total_ops_;
        const uint8_t cpu = cpu_raw & 0x03u;
        const uint64_t cl_addr = addr >> 6;

        const bool is_demand = (type == access_type::LOAD || type == access_type::RFO);
        const bool is_upper_pf = (type == access_type::PREFETCH);

        // Upstream L1D/L2C Prefetch Deduplication Filter tracking:
        // - Upper-level prefetch missing LLC is already heading to DRAM -> record in dedup filter.
        // - Demand access to cl_addr invalidates dedup entry.
        if (is_upper_pf) {
            if (cache_hit == 0u) {
                // If LLC already issued a prefetch for cl_addr (inflight in PQ/MSHR), an
                // upstream L1D/L2C prefetch miss merges in MSHR and will consume it in L2C/L1D
                // without sending a demand to LLC -> credit PVT cooperatively!
                // Otherwise record in upper_pf_dedup_ so LLC skips duplicate DRAM prefetches.
                if (!pvt_check_hit(cl_addr)) {
                    upper_dedup_insert(cl_addr);
                }
                return;
            }
            if (!useful_prefetch) {
                return;
            }
        } else if (is_demand) {
            upper_dedup_invalidate(cl_addr);
        } else {
            return;
        }

        const uint64_t page = cl_addr >> 6;
        const uint8_t offset = static_cast<uint8_t>(cl_addr & 63u);

        // 1. Closed-loop core-aware PVT verification check (catches demand timely/late hits AND
        //    timely upper-level useful_prefetch hits on lines filled by LLC).
        pvt_check_hit(cl_addr);

        // 2. Core-Aware Accumulation Table (AT) lookup
        const size_t at_set_idx = static_cast<size_t>(page & (kAtSets - 1u));
        const uint32_t at_tag = static_cast<uint32_t>((page >> 8) & AtEntry::kPageTagMask);
        auto& at_set = at_[at_set_idx];
        uint32_t& lru_packed = at_lru_packed_[at_set_idx];

        size_t hit_way = kAtWays;
        for (size_t w = 0; w < kAtWays; ++w) {
            if (at_set[w].valid() && at_set[w].page_tag() == at_tag &&
                at_set[w].core_id() == cpu) {
                hit_way = w;
                break;
            }
        }

        if (hit_way < kAtWays) {
            // AT HIT: update exact 8-way LRU and immediately reinforce newly touched offset (+1)
            at_touch_lru(lru_packed, hit_way);
            AtEntry& e = at_set[hit_way];

            const uint8_t old_last_off = e.last_offset();
            const uint8_t old_prev_delta_enc = e.prev_delta_enc();

            const uint64_t bit = 1ULL << offset;
            if ((e.footprint & bit) == 0ULL) {
                const int prev_pop = __builtin_popcountll(e.footprint);
                e.footprint |= bit;
                const bool is_second_touch = (prev_pop == 1);
                on_at_new_touch(e, offset, is_second_touch);
            }

            // Cooperative prefetch hits only reinforce footprint/PHT; demand drives delta/cluster.
            if (!is_demand) {
                return;
            }

            const int delta = static_cast<int>(offset) - static_cast<int>(old_last_off);
            if (delta == 0) {
                return;
            }

            e.set_last_offset(offset);
            const int abs_delta = (delta >= 0) ? delta : -delta;

            auto& cs = core_stats_[cpu];
            ++cs.markov_access_cnt;
            if ((cs.markov_access_cnt & 255u) == 0u) {
                periodic_age_markov(cpu);
            }

            // Train Active-Page Short-Delta Markov on EVERY AT hit with 1 <= |delta| <= 8:
            // - Quadrant-specific table [0..71] captures page-region/boundary behavior
            // - Quadrant-agnostic table [72..89] (unused slots of delta_markov_[4][128]) learns
            //   translation-invariant bidirectional deltas 4x faster across 1 KB boundaries.
            if (abs_delta >= 1 && abs_delta <= 8) {
                const size_t train_state = markov_state(old_prev_delta_enc, old_last_off);
                markov_train(delta_markov_[cpu][train_state], static_cast<int8_t>(delta));
                if (old_prev_delta_enc <= kLargeDeltaEnc) {
                    const size_t g_state = kGlobalMarkovBase + static_cast<size_t>(old_prev_delta_enc);
                    markov_train(delta_markov_[cpu][g_state], static_cast<int8_t>(delta));
                }
                e.set_prev_delta_enc(encode_delta17(delta));
            } else {
                e.set_prev_delta_enc(kLargeDeltaEnc);
            }

            // Active-Page Emission: trigger on demand LLC miss OR useful_prefetch hit (prevents
            // sawtooth stall on active streams while staying 100% silent on natural LLC hits).
            if (intern == nullptr || (cache_hit != 0u && !useful_prefetch) || bw > 8u) {
                return;
            }
            if (cs.multi_touch_ema_q8 < 20u) {
                return;  // Cross-page scatter core (<8% multi-touch pages) -> suppress
            }

            const uint32_t dc_issued = cs.issued[kEngDeltaCluster];
            const uint32_t dc_useful = cs.useful[kEngDeltaCluster];
            const uint32_t dc_acc = (dc_issued >= 48u)
                                        ? std::min<uint32_t>(100u, (100u * dc_useful) / dc_issued)
                                        : 65u;
            if ((bw <= 4u && dc_acc < 45u) || (bw >= 5u && dc_acc < 60u)) {
                return;
            }

            size_t pq_avail = compute_pq_avail(intern, bw);
            if (pq_avail == 0u) {
                return;
            }

            const uint8_t hit_cap = (bw <= 4u) ? 3u : ((bw <= 6u) ? 2u : 1u);
            uint8_t hit_emitted = 0u;

            // Sub-mode 5A: Bidirectional Short-Delta Markov (quadrant-specific with global backoff)
            const uint8_t curr_enc = e.prev_delta_enc();
            const DeltaMarkovEntry& m_q = delta_markov_[cpu][markov_state(curr_enc, offset)];
            const DeltaMarkovEntry& m_g =
                delta_markov_[cpu][kGlobalMarkovBase +
                                   static_cast<size_t>(std::min<uint8_t>(curr_enc, kLargeDeltaEnc))];
            const DeltaMarkovEntry& m =
                (m_q.total >= 4u) ? m_q : ((m_g.total >= 3u) ? m_g : m_q);

            if (m.total >= 2u && m.c1 > 0u && m.d1 != 0) {
                const uint32_t prob_req = (bw <= 4u) ? 50u : ((bw <= 6u) ? 62u : 75u);
                const uint32_t prob1 =
                    (100u * static_cast<uint32_t>(m.c1)) / (static_cast<uint32_t>(m.total) + 1u);
                if (prob1 >= prob_req) {
                    const int pf_off1 = static_cast<int>(offset) + static_cast<int>(m.d1);
                    const bool emitted1 = try_emit_active_line(intern, page, pf_off1, e.footprint,
                                                               cpu, pq_avail);
                    if (emitted1) {
                        ++hit_emitted;
                    }

                    // Top-2 bimodal emission OR depth-2 pipelined lead at low BW & high accuracy
                    if (bw <= 4u && dc_acc >= 60u && hit_emitted < hit_cap && pq_avail > 0u) {
                        bool emitted2 = false;
                        if (m.c2 >= 2u && m.d2 != 0) {
                            const uint32_t prob2 = (100u * static_cast<uint32_t>(m.c2)) /
                                                   (static_cast<uint32_t>(m.total) + 1u);
                            if (prob2 >= 30u && (prob1 + prob2) >= 75u) {
                                const int pf_off2 =
                                    static_cast<int>(offset) + static_cast<int>(m.d2);
                                emitted2 = try_emit_active_line(intern, page, pf_off2, e.footprint,
                                                                cpu, pq_avail);
                                if (emitted2) {
                                    ++hit_emitted;
                                }
                            }
                        }
                        if (!emitted2 && pq_avail > 0u && hit_emitted < hit_cap &&
                            ((!emitted1 && prob1 >= 70u) || (dc_acc >= 65u && prob1 >= 75u))) {
                            const int pf_off_next =
                                static_cast<int>(offset) + 2 * static_cast<int>(m.d1);
                            if (try_emit_active_line(intern, page, pf_off_next, e.footprint, cpu,
                                                     pq_avail)) {
                                ++hit_emitted;
                            }
                        }
                    }
                }
            }

            // Sub-mode 5B: Active-Page Dense Cluster Continuation (0 extra table bytes)
            // Requires directional momentum (2 same-sign short deltas) or >=4/8 local density
            // to avoid bursts on non-monotonic scatter (GAP/bc, GAP/sssp, mcf_s).
            if (hit_emitted < hit_cap && pq_avail > 0u && !e.cluster_emitted() &&
                abs_delta >= 1 && abs_delta <= 4 &&
                (bw <= 6u || (bw <= 8u && dc_acc >= 70u))) {
                const int page_pop = __builtin_popcountll(e.footprint);
                if (page_pop >= 3) {
                    const int lo = std::clamp(static_cast<int>(offset) - 3, 0, 56);
                    const uint64_t win8 = (e.footprint >> static_cast<uint32_t>(lo)) & 0xFFULL;
                    const int win_pop = __builtin_popcountll(win8);
                    const bool same_dir_momentum =
                        (delta > 0 && old_prev_delta_enc > kZeroDeltaEnc &&
                         old_prev_delta_enc <= 16u) ||
                        (delta < 0 && old_prev_delta_enc < kZeroDeltaEnc);
                    if (win_pop >= 4 || (win_pop >= 3 && same_dir_momentum)) {
                        const uint8_t cluster_deg =
                            (bw <= 4u && dc_acc >= 65u) ? 3u : ((bw <= 6u) ? 2u : 1u);
                        const uint8_t rem_cap = static_cast<uint8_t>(hit_cap - hit_emitted);
                        const uint8_t limit = std::min<uint8_t>(cluster_deg, rem_cap);
                        const int step = (abs_delta <= 2) ? delta : (delta > 0 ? 1 : -1);
                        uint8_t cluster_sent = 0u;
                        for (int k = 1; k <= static_cast<int>(cluster_deg) && cluster_sent < limit &&
                                        pq_avail > 0u;
                             ++k) {
                            const int pf_off = static_cast<int>(offset) + k * step;
                            if (try_emit_active_line(intern, page, pf_off, e.footprint, cpu,
                                                     pq_avail)) {
                                ++cluster_sent;
                                ++hit_emitted;
                            }
                        }
                        if (cluster_sent > 0u) {
                            e.set_cluster_emitted(true);
                        }
                    }
                }
            }
            return;
        }

        // Only allocate a new AT entry and trigger Bingo SMS emission on demand LLC MISSES.
        if (!is_demand || cache_hit != 0u) {
            return;
        }

        const uint16_t pc_sig = fold_pc(ip);

        // Select AT victim with 4C Soft Per-Core Way Cap (<= 4 of 8 ways per core when NUM_CPUS > 1)
        size_t invalid_way = kAtWays;
        size_t global_lru_way = 0u;
        uint8_t global_max_lru = 0u;
        size_t own_lru_way = kAtWays;
        uint8_t own_max_lru = 0u;
        size_t cpu_owned = 0u;

        for (size_t w = 0; w < kAtWays; ++w) {
            if (!at_set[w].valid()) {
                if (invalid_way == kAtWays) {
                    invalid_way = w;
                }
                continue;
            }
            const uint8_t r = at_get_lru(lru_packed, w);
            if (r >= global_max_lru) {
                global_max_lru = r;
                global_lru_way = w;
            }
            if (at_set[w].core_id() == cpu) {
                ++cpu_owned;
                if (own_lru_way == kAtWays || r >= own_max_lru) {
                    own_max_lru = r;
                    own_lru_way = w;
                }
            }
        }

        size_t victim = global_lru_way;
        if (invalid_way < kAtWays) {
            victim = invalid_way;
        } else if (multi_core && cpu_owned >= kAtSoftCoreCap && own_lru_way < kAtWays) {
            victim = own_lru_way;
        }

        if (at_set[victim].valid()) {
            on_at_evict(at_set[victim]);
        }

        // Initialize new AT entry and move victim to MRU
        at_touch_lru(lru_packed, victim);
        AtEntry& ne = at_set[victim];
        ne.footprint = (1ULL << offset);
        ne.set_page_tag_and_delta(at_tag, kZeroDeltaEnc);
        ne.trigger_pc_sig = pc_sig;
        ne.trigger_off_flags = static_cast<uint8_t>(0x40u | offset);  // valid=1, cluster_emitted=0
        ne.set_last_off_core(offset, cpu);

        // 3. BW-gated & per-core accuracy-gated Bingo SMS prefetch emission (AT miss & !cache_hit)
        if (intern == nullptr || bw >= 11u) {
            return;  // HALT under DRAM saturation
        }

        auto& cs = core_stats_[cpu];
        const uint32_t acc = (cs.sms_issued >= 64u)
                                 ? std::min<uint32_t>(100u, (100u * cs.sms_useful) / cs.sms_issued)
                                 : 75u;
        const uint32_t rel_acc =
            (cs.issued[kEngRel] >= 48u)
                ? std::min<uint32_t>(100u, (100u * cs.useful[kEngRel]) / cs.issued[kEngRel])
                : 70u;
        const uint32_t off_acc =
            (cs.issued[kEngOff] >= 48u)
                ? std::min<uint32_t>(100u, (100u * cs.useful[kEngOff]) / cs.issued[kEngOff])
                : 65u;

        uint8_t min_conf = 3u;
        uint8_t max_deg = 6u;
        uint8_t rel_min_conf = 4u;
        uint8_t rel_train_req = 3u;
        uint8_t rel_cap = 4u;

        if (bw <= 4u) {
            min_conf = (acc >= 60u) ? 2u : 3u;
            max_deg = (bw <= 3u && acc >= 75u) ? 8u : 6u;
            rel_min_conf = (rel_acc >= 60u) ? min_conf : static_cast<uint8_t>(min_conf + 1u);
            rel_train_req = (rel_acc >= 60u) ? 2u : 3u;
            rel_cap = (bw <= 3u && rel_acc >= 75u) ? 5u : 4u;
        } else if (bw <= 6u) {
            min_conf = 3u;
            max_deg = 4u;
            rel_min_conf = (rel_acc >= 65u) ? 3u : 4u;
            rel_train_req = 3u;
            rel_cap = 3u;
        } else if (bw <= 8u) {
            min_conf = 5u;
            max_deg = 2u;
            rel_min_conf = 6u;
            rel_train_req = 3u;
            rel_cap = 2u;
        } else {
            // bw 9..10
            min_conf = 6u;
            max_deg = 1u;
            rel_min_conf = 7u;
            rel_train_req = 4u;
            rel_cap = 1u;
        }

        // Closed-loop per-core SMS accuracy throttle
        if (acc < 35u) {
            if (bw >= 7u || (bw >= 5u && acc < 30u)) {
                return;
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

        SrcEngine src_eng = kEngExact;
        bool exact_authoritative = false;

        // Tier 1: Core-salted PHT_EXACT (core_id, PC, trigger_offset)
        if (pc_sig != 0u) {
            if (PhtEntry* ex =
                    pht_find(pht_exact_, exact_key(cpu, pc_sig, offset), /*touch_lru=*/true)) {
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

        // Tier 2: Core-salted PHT_REL (core_id, PC -> relative deltas in [-32, +31])
        if (cand_cnt == 0u && !exact_authoritative && pc_sig != 0u && rel_acc >= 45u) {
            if (PhtEntry* rl = pht_find(pht_rel_, rel_key(cpu, pc_sig), /*touch_lru=*/true)) {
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
                        src_eng = kEngRel;
                    }
                }
            }
        }

        // Tier 3: Strictly private per-core PHT_OFF fallback (ONLY when ip == 0 and bw <= 6)
        if (cand_cnt == 0u && pc_sig == 0u && bw <= 6u && off_acc >= 40u) {
            const PhtEntry& oe = pht_off_[cpu][offset];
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
                    src_eng = kEngOff;
                }
            }
        }

        if (cand_cnt == 0u) {
            return;
        }

        size_t pq_avail = compute_pq_avail(intern, bw);
        if (pq_avail == 0u) {
            return;
        }

        // Emit selected candidates strictly within the same 4 KB physical page
        for (size_t i = 0; i < cand_cnt && pq_avail > 0u; ++i) {
            const uint8_t pf_off = cand_off[i];
            if (pf_off >= 64u) {
                continue;
            }
            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
            if ((pf_cl >> 6) != page) {
                continue;  // Hardware invariant: strictly intra-4KB physical page
            }
            if (pvt_contains(pf_cl) || upper_dedup_contains(pf_cl)) {
                continue;
            }
            if (intern->prefetch_line(champsim::address{pf_cl << 6}, true, 0)) {
                --pq_avail;
                record_issue(pf_cl, cpu, src_eng);
            }
        }
    }

private:
    // PVT 32-bit packing: [31:9]=tag(23b), [8]=valid, [7]=hit_counted, [6:5]=core_id, [4:3]=eng, [2:0]=lru
    static constexpr uint32_t kPvtTagShift = 9u;
    static constexpr uint32_t kPvtTagMask = 0x7FFFFFu;
    static constexpr uint32_t kPvtValidMask = 1u << 8;
    static constexpr uint32_t kPvtHitCountedMask = 1u << 7;
    static constexpr uint32_t kPvtCoreShift = 5u;
    static constexpr uint32_t kPvtCoreMask = 0x3u << 5;
    static constexpr uint32_t kPvtEngShift = 3u;
    static constexpr uint32_t kPvtEngMask = 0x3u << 3;
    static constexpr uint32_t kPvtLruMask = 0x7u;

    // Upstream L1D/L2C dedup 32-bit packing: [31:3]=tag(29b), [2]=valid, [1:0]=lru
    static constexpr uint32_t kDedupTagShift = 3u;
    static constexpr uint32_t kDedupTagMask = 0x1FFFFFFFu;
    static constexpr uint32_t kDedupValidMask = 1u << 2;
    static constexpr uint32_t kDedupLruMask = 0x3u;

    // Signed delta encoding for [-8..+8] -> 0..16 (zero = 8), out-of-range = 17
    static constexpr uint8_t kZeroDeltaEnc = 8u;
    static constexpr uint8_t kLargeDeltaEnc = 17u;

    static uint8_t encode_delta17(int d) noexcept {
        if (d >= -8 && d <= 8) {
            return static_cast<uint8_t>(d + 8);
        }
        return kLargeDeltaEnc;
    }

    static size_t markov_state(uint8_t prev_delta_enc, uint8_t offset) noexcept {
        const size_t s =
            ((static_cast<size_t>(prev_delta_enc) & 0x1Fu) << 2) |
            ((static_cast<size_t>(offset) >> 4) & 0x3u);
        return s & (kMarkovStates - 1u);
    }

    static uint16_t fold_pc(uint64_t ip) noexcept {
        if (ip == 0ULL) {
            return 0u;
        }
        uint64_t x = ip ^ (ip >> 16) ^ (ip >> 32);
        x ^= (x >> 11);
        const uint16_t folded = static_cast<uint16_t>(x & 0xFFFFu);
        return folded ? folded : static_cast<uint16_t>(1u);
    }

    static uint32_t exact_key(uint8_t core_id, uint16_t pc_sig, uint8_t offset) noexcept {
        uint32_t h = (static_cast<uint32_t>(pc_sig) * 2654435761u) ^
                     (static_cast<uint32_t>(offset) * 40503u) ^
                     (static_cast<uint32_t>(core_id & 3u) * 1597334677u);
        h ^= (h >> 16);
        return h;
    }

    static uint32_t rel_key(uint8_t core_id, uint16_t pc_sig) noexcept {
        uint32_t h = (static_cast<uint32_t>(pc_sig) * 2246822519u) ^
                     (static_cast<uint32_t>(core_id & 3u) * 3266489917u);
        h ^= (h >> 16);
        return h;
    }

    template <typename CacheT>
    static size_t compute_pq_avail(CacheT* intern, uint8_t bw) noexcept {
        const auto pq_sz = intern->get_pq_size();
        const auto pq_occ = intern->get_pq_occupancy();
        const size_t reserve = (bw >= 7u) ? 2u : 0u;
        if (pq_sz.empty() || pq_occ.empty()) {
            return 0u;
        }
        const size_t sz = pq_sz.back();
        const size_t occ = pq_occ.back();
        return (occ + reserve < sz) ? (sz - occ - reserve) : 0u;
    }

    template <typename CacheT>
    bool try_emit_active_line(CacheT* intern, uint64_t page, int pf_off_i, uint64_t footprint,
                              uint8_t cpu, size_t& pq_avail) {
        if (pq_avail == 0u || pf_off_i < 0 || pf_off_i >= 64) {
            return false;
        }
        const uint8_t pf_off = static_cast<uint8_t>(pf_off_i);
        if (((footprint >> pf_off) & 1ULL) != 0ULL) {
            return false;
        }
        const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
        if ((pf_cl >> 6) != page) {
            return false;  // Hardware invariant: strictly intra-4KB physical page
        }
        if (pvt_contains(pf_cl) || upper_dedup_contains(pf_cl)) {
            return false;
        }
        if (intern->prefetch_line(champsim::address{pf_cl << 6}, true, 0)) {
            --pq_avail;
            record_issue(pf_cl, cpu, kEngDeltaCluster);
            return true;
        }
        return false;
    }

    void record_issue(uint64_t pf_cl, uint8_t cpu, SrcEngine eng) noexcept {
        pvt_insert(pf_cl, cpu, static_cast<uint8_t>(eng));
        auto& cs = core_stats_[cpu];
        const size_t eidx = static_cast<size_t>(eng) & 3u;
        ++cs.issued[eidx];
        if (cs.issued[eidx] >= 256u) {
            cs.issued[eidx] >>= 1;
            cs.useful[eidx] >>= 1;
        }
        if (eng != kEngDeltaCluster) {
            ++cs.sms_issued;
            if (cs.sms_issued >= 512u) {
                cs.sms_issued >>= 1;
                cs.sms_useful >>= 1;
            }
        }
    }

    // 8-way exact LRU packed in 24 bits of uint32_t (3 bits per way)
    static uint8_t at_get_lru(uint32_t packed, size_t w) noexcept {
        return static_cast<uint8_t>((packed >> (w * 3u)) & 0x7u);
    }

    static void at_set_lru(uint32_t& packed, size_t w, uint8_t r) noexcept {
        const uint32_t shift = static_cast<uint32_t>(w * 3u);
        packed = (packed & ~(0x7u << shift)) | (static_cast<uint32_t>(r & 0x7u) << shift);
    }

    static void at_touch_lru(uint32_t& packed, size_t hit_way) noexcept {
        const uint8_t old_lru = at_get_lru(packed, hit_way);
        if (old_lru == 0u) {
            return;
        }
        for (size_t w = 0; w < kAtWays; ++w) {
            if (w == hit_way) {
                at_set_lru(packed, w, 0u);
            } else {
                const uint8_t r = at_get_lru(packed, w);
                if (r < old_lru) {
                    at_set_lru(packed, w, static_cast<uint8_t>(r + 1u));
                }
            }
        }
    }

    static void pht_touch_lru(std::array<PhtEntry, kPhtWays>& set, size_t hit_way) noexcept {
        const uint8_t old_lru = set[hit_way].lru();
        if (old_lru == 0u) {
            return;
        }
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
        const uint16_t tag = static_cast<uint16_t>((key >> 9) & 0xFFFFu);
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
        const uint16_t tag = static_cast<uint16_t>((key >> 9) & 0xFFFFu);
        auto& set = table[set_idx];

        size_t victim = 0u;
        uint8_t max_lru = 0u;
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

    static void markov_train(DeltaMarkovEntry& m, int8_t delta) noexcept {
        if (m.total >= 30u) {
            m.c1 >>= 1;
            m.c2 >>= 1;
            m.c3 >>= 1;
            m.total >>= 1;
            const uint8_t sum = static_cast<uint8_t>(m.c1 + m.c2 + m.c3);
            if (m.total < sum) {
                m.total = sum;
            }
            if (m.c1 == 0u) m.d1 = 0;
            if (m.c2 == 0u) m.d2 = 0;
            if (m.c3 == 0u) m.d3 = 0;
        }

        if (m.total < 255u) {
            ++m.total;
        }

        if (m.c1 > 0u && m.d1 == delta) {
            ++m.c1;
        } else if (m.c2 > 0u && m.d2 == delta) {
            ++m.c2;
        } else if (m.c3 > 0u && m.d3 == delta) {
            ++m.c3;
        } else if (m.c1 == 0u) {
            m.d1 = delta;
            m.c1 = 1u;
        } else if (m.c2 == 0u) {
            m.d2 = delta;
            m.c2 = 1u;
        } else if (m.c3 == 0u) {
            m.d3 = delta;
            m.c3 = 1u;
        } else {
            if (m.c3 > 1u) {
                --m.c3;
            } else {
                m.d3 = delta;
                m.c3 = 1u;
            }
        }

        if (m.c3 > m.c2) {
            std::swap(m.c2, m.c3);
            std::swap(m.d2, m.d3);
        }
        if (m.c2 > m.c1) {
            std::swap(m.c1, m.c2);
            std::swap(m.d1, m.d2);
        }
    }

    void periodic_age_markov(uint8_t cpu) noexcept {
        ++markov_age_seq_;
        auto& cs = core_stats_[cpu];
        const size_t idx = static_cast<size_t>(cs.markov_age_cursor & (kMarkovStates - 1u));
        cs.markov_age_cursor = static_cast<uint8_t>((idx + 1u) & (kMarkovStates - 1u));
        auto& m = delta_markov_[cpu][idx];
        if (m.total >= 8u) {
            m.c1 >>= 1;
            m.c2 >>= 1;
            m.c3 >>= 1;
            m.total >>= 1;
            const uint8_t sum = static_cast<uint8_t>(m.c1 + m.c2 + m.c3);
            if (m.total < sum) {
                m.total = sum;
            }
            if (m.c1 == 0u) m.d1 = 0;
            if (m.c2 == 0u) m.d2 = 0;
            if (m.c3 == 0u) m.d3 = 0;
        }
        // Long-horizon phase recovery: once per full 128-entry sweep (32,768 delta updates),
        // gently halve Delta/Cluster accuracy counters so a noisy phase never permanently
        // locks out a subsequent predictable phase on 20M-200M traces.
        if (cs.markov_age_cursor == 0u && cs.issued[kEngDeltaCluster] >= 32u) {
            cs.issued[kEngDeltaCluster] >>= 1;
            cs.useful[kEngDeltaCluster] >>= 1;
        }
    }

    static void age_pht_entry(PhtEntry& e) noexcept {
        if (!e.valid() || e.train_cnt < 16u) {
            return;
        }
        e.train_cnt = static_cast<uint8_t>((e.train_cnt >> 1) + 2u);
        for (uint8_t slot = 0; slot < 64u; ++slot) {
            const uint8_t c = e.get_conf(slot);
            if (c > 1u) {
                e.set_conf(slot, static_cast<uint8_t>(c - 1u));
            }
        }
    }

    void periodic_age_pht() noexcept {
        const size_t s = static_cast<size_t>(pht_age_cursor_ & (kPhtSets - 1u));
        pht_age_cursor_ = (pht_age_cursor_ + 1u) & static_cast<uint32_t>(kPhtSets - 1u);
        for (size_t w = 0; w < kPhtWays; ++w) {
            age_pht_entry(pht_exact_[s][w]);
            age_pht_entry(pht_rel_[s][w]);
        }
        if (s < kMaxCores * kPhtOffEntries) {
            age_pht_entry(pht_off_[s >> 6][s & 63u]);
        }
        // On full 512-set sweep (32,768 AT evictions), gently decay per-core SMS counters
        // so long-horizon phase shifts can recover cleanly.
        if (pht_age_cursor_ == 0u) {
            for (auto& cs : core_stats_) {
                if (cs.sms_issued >= 64u) {
                    cs.sms_issued >>= 1;
                    cs.sms_useful >>= 1;
                }
            }
        }
    }

    // Immediate O(1) positive reinforcement when a new offset is touched in an active page
    void on_at_new_touch(const AtEntry& entry, uint8_t new_off, bool is_second_touch) noexcept {
        const uint8_t trig_off = entry.trigger_offset();
        if (new_off == trig_off) {
            return;
        }
        const uint8_t ecore = entry.core_id();

        if (entry.trigger_pc_sig != 0u) {
            const uint32_t ek = exact_key(ecore, entry.trigger_pc_sig, trig_off);
            PhtEntry* ex = is_second_touch
                               ? &pht_find_or_alloc(pht_exact_, ek)
                               : pht_find(pht_exact_, ek, /*touch_lru=*/true);
            if (ex != nullptr) {
                if (is_second_touch && ex->train_cnt < 255u) {
                    ++ex->train_cnt;
                }
                const uint8_t c = ex->get_conf(new_off);
                if (c < 7u) {
                    ex->set_conf(new_off, static_cast<uint8_t>(c + 1u));
                }
            }

            const int d = static_cast<int>(new_off) - static_cast<int>(trig_off);
            const uint32_t rk = rel_key(ecore, entry.trigger_pc_sig);
            PhtEntry* rl = is_second_touch
                               ? &pht_find_or_alloc(pht_rel_, rk)
                               : pht_find(pht_rel_, rk, /*touch_lru=*/true);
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
            PhtEntry& oe = pht_off_[ecore][trig_off];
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

    // Exact negative decay of untouched offsets upon AT eviction + per-core scatter EWMA + PHT aging
    void on_at_evict(const AtEntry& victim) noexcept {
        const uint8_t vcore = victim.core_id();
        const uint8_t trig_off = victim.trigger_offset();
        const uint64_t fp = victim.footprint;

        // Update per-core cross-page scatter gate EWMA (Q0.8)
        const int popcnt = __builtin_popcountll(fp);
        auto& vcs = core_stats_[vcore];
        const uint32_t sample = (popcnt >= 2) ? 255u : 0u;
        vcs.multi_touch_ema_q8 =
            static_cast<uint16_t>((15u * static_cast<uint32_t>(vcs.multi_touch_ema_q8) + sample) >>
                                  4);
        ++vcs.evict_cnt;

        if (victim.trigger_pc_sig != 0u) {
            if (PhtEntry* ex = pht_find(pht_exact_, exact_key(vcore, victim.trigger_pc_sig, trig_off),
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
                    pht_find(pht_rel_, rel_key(vcore, victim.trigger_pc_sig), /*touch_lru=*/false)) {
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
            PhtEntry& oe = pht_off_[vcore][trig_off];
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

        // Long-horizon periodic PHT aging: sweep 1 of 512 sets every 64 AT evictions
        ++at_evict_cnt_;
        if ((at_evict_cnt_ & 63u) == 0u) {
            periodic_age_pht();
        }
    }

    // Core-Aware 8-way PVT helpers
    bool pvt_contains(uint64_t cl_addr) const noexcept {
        const auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 9) & kPvtTagMask);
        for (size_t w = 0; w < kPvtWays; ++w) {
            if ((set[w] & kPvtValidMask) != 0u && (set[w] >> kPvtTagShift) == tag) {
                return true;
            }
        }
        return false;
    }

    void pvt_invalidate(uint64_t cl_addr) noexcept {
        auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 9) & kPvtTagMask);
        for (size_t w = 0; w < kPvtWays; ++w) {
            if ((set[w] & kPvtValidMask) != 0u && (set[w] >> kPvtTagShift) == tag) {
                set[w] &= ~kPvtValidMask;
                return;
            }
        }
    }

    bool pvt_check_hit(uint64_t cl_addr) noexcept {
        auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 9) & kPvtTagMask);
        for (size_t w = 0; w < kPvtWays; ++w) {
            if ((set[w] & kPvtValidMask) != 0u && (set[w] >> kPvtTagShift) == tag) {
                if ((set[w] & kPvtHitCountedMask) == 0u) {
                    set[w] |= kPvtHitCountedMask;
                    const uint8_t pcore =
                        static_cast<uint8_t>((set[w] & kPvtCoreMask) >> kPvtCoreShift);
                    const uint8_t peng =
                        static_cast<uint8_t>((set[w] & kPvtEngMask) >> kPvtEngShift);
                    auto& cs = core_stats_[pcore];
                    ++cs.useful[peng];
                    if (peng != static_cast<uint8_t>(kEngDeltaCluster)) {
                        ++cs.sms_useful;
                    }
                }
                return true;
            }
        }
        return false;
    }

    void pvt_insert(uint64_t cl_addr, uint8_t core_id, uint8_t src_eng) noexcept {
        auto& set = pvt_[static_cast<size_t>(cl_addr & (kPvtSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 9) & kPvtTagMask);

        size_t victim = kPvtWays;
        size_t invalid_way = kPvtWays;
        size_t lru_way = 0u;
        uint8_t max_lru = 0u;
        for (size_t w = 0; w < kPvtWays; ++w) {
            const uint32_t e = set[w];
            if ((e & kPvtValidMask) == 0u) {
                if (invalid_way == kPvtWays) {
                    invalid_way = w;
                }
                continue;
            }
            if ((e >> kPvtTagShift) == tag) {
                victim = w;
                break;
            }
            const uint8_t r = static_cast<uint8_t>(e & kPvtLruMask);
            if (r >= max_lru) {
                max_lru = r;
                lru_way = w;
            }
        }
        if (victim == kPvtWays) {
            victim = (invalid_way < kPvtWays) ? invalid_way : lru_way;
        }

        const uint8_t old_lru = static_cast<uint8_t>(set[victim] & kPvtLruMask);
        set[victim] = (tag << kPvtTagShift) | kPvtValidMask |
                      (static_cast<uint32_t>(core_id & 0x3u) << kPvtCoreShift) |
                      (static_cast<uint32_t>(src_eng & 0x3u) << kPvtEngShift);  // lru = 0
        for (size_t w = 0; w < kPvtWays; ++w) {
            if (w == victim) continue;
            const uint8_t r = static_cast<uint8_t>(set[w] & kPvtLruMask);
            if (r < old_lru) {
                set[w] = (set[w] & ~kPvtLruMask) | static_cast<uint32_t>(r + 1u);
            }
        }
    }

    // Upstream L1D/L2C Prefetch Deduplication Filter (4-way LRU)
    bool upper_dedup_contains(uint64_t cl_addr) const noexcept {
        const auto& set = upper_pf_dedup_[static_cast<size_t>(cl_addr & (kDedupSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & kDedupTagMask);
        for (size_t w = 0; w < kDedupWays; ++w) {
            if ((set[w] & kDedupValidMask) != 0u && (set[w] >> kDedupTagShift) == tag) {
                return true;
            }
        }
        return false;
    }

    void upper_dedup_invalidate(uint64_t cl_addr) noexcept {
        auto& set = upper_pf_dedup_[static_cast<size_t>(cl_addr & (kDedupSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & kDedupTagMask);
        for (size_t w = 0; w < kDedupWays; ++w) {
            if ((set[w] & kDedupValidMask) != 0u && (set[w] >> kDedupTagShift) == tag) {
                set[w] &= ~kDedupValidMask;
                return;
            }
        }
    }

    void upper_dedup_insert(uint64_t cl_addr) noexcept {
        auto& set = upper_pf_dedup_[static_cast<size_t>(cl_addr & (kDedupSets - 1u))];
        const uint32_t tag = static_cast<uint32_t>((cl_addr >> 8) & kDedupTagMask);

        size_t victim = kDedupWays;
        size_t invalid_way = kDedupWays;
        size_t lru_way = 0u;
        uint8_t max_lru = 0u;
        for (size_t w = 0; w < kDedupWays; ++w) {
            const uint32_t e = set[w];
            if ((e & kDedupValidMask) == 0u) {
                if (invalid_way == kDedupWays) {
                    invalid_way = w;
                }
                continue;
            }
            if ((e >> kDedupTagShift) == tag) {
                victim = w;
                break;
            }
            const uint8_t r = static_cast<uint8_t>(e & kDedupLruMask);
            if (r >= max_lru) {
                max_lru = r;
                lru_way = w;
            }
        }
        if (victim == kDedupWays) {
            victim = (invalid_way < kDedupWays) ? invalid_way : lru_way;
        }

        const uint8_t old_lru = static_cast<uint8_t>(set[victim] & kDedupLruMask);
        set[victim] = (tag << kDedupTagShift) | kDedupValidMask;  // lru = 0
        for (size_t w = 0; w < kDedupWays; ++w) {
            if (w == victim) continue;
            const uint8_t r = static_cast<uint8_t>(set[w] & kDedupLruMask);
            if (r < old_lru) {
                set[w] = (set[w] & ~kDedupLruMask) | static_cast<uint32_t>(r + 1u);
            }
        }
    }

    // Fixed-size hardware state (strict descending alignment 8 -> 4 -> 2 -> 1 for zero padding)
    std::array<std::array<AtEntry, kAtWays>, kAtSets> at_{};                         // 32,768 B (align 8)
    std::array<std::array<uint32_t, kPvtWays>, kPvtSets> pvt_{};                     // 16,384 B (align 4)
    std::array<std::array<uint32_t, kDedupWays>, kDedupSets> upper_pf_dedup_{};      //  4,096 B (align 4)
    std::array<uint32_t, kAtSets> at_lru_packed_{};                                  //  1,024 B (align 4)
    uint32_t at_evict_cnt_ = 0;                                                      //      4 B (align 4)
    uint32_t pht_age_cursor_ = 0;                                                    //      4 B (align 4)
    uint32_t total_ops_ = 0;                                                         //      4 B (align 4)
    uint32_t markov_age_seq_ = 0;                                                    //      4 B (align 4)
    std::array<std::array<PhtEntry, kPhtWays>, kPhtSets> pht_exact_{};               // 57,344 B (align 2)
    std::array<std::array<PhtEntry, kPhtWays>, kPhtSets> pht_rel_{};                 // 57,344 B (align 2)
    std::array<std::array<PhtEntry, kPhtOffEntries>, kMaxCores> pht_off_{};          //  7,168 B (align 2)
    std::array<CoreStats, kMaxCores> core_stats_{};                                  //    128 B (align 2)
    std::array<std::array<DeltaMarkovEntry, kMarkovStates>, kMaxCores> delta_markov_{}; // 4,096 B (align 1)
};

static_assert(sizeof(LlcMultiCoreSpatialEngine) == 180368,
              "LlcMultiCoreSpatialEngine storage size mismatch (expected 180,368 B)");

}  // namespace agent_llc_ns
