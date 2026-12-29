#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "address.h"
#include "champsim.h"

namespace agent_llc_ns {

// Lightweight (3,712 B) LLC Core-Aware Fairness / PC-Pollution Guard &
// High-Precision Intra-4KB Confirmed-Delta Spatial Cluster Predictor.
// Fixed-size std::array tables only, O(1) hot path, zero heap, zero static/global state,
// 100% 4C multi-core clean, strictly physical intra-4KB-page ((pf_cl >> 6) == page).
struct LlcCoreGuardCluster {
    static constexpr size_t kNumCores = 4;
    static constexpr size_t kPcAccEntries = 256;
    static constexpr size_t kPvtSets = 64;
    static constexpr size_t kPvtWays = 4;
    static constexpr size_t kPvtEntries = kPvtSets * kPvtWays;  // 256
    static constexpr size_t kPageSets = 64;
    static constexpr size_t kPageWays = 4;
    static constexpr size_t kPageEntries = kPageSets * kPageWays;  // 256
    static constexpr uint8_t kMaxBingoDeg = 6;
    static constexpr uint16_t kAtSoftQuota = 256;  // 50% of 512-entry AT

    static constexpr uint32_t kMetaValidBit = (1u << 31);
    static constexpr uint32_t kMetaMask = 0xF0000000u;

    struct alignas(4) CoreStats {
        uint16_t useful_win = 8;        // Jeffreys prior 8/16 = 0.50
        uint16_t unused_win = 8;
        uint16_t demand_win = 0;
        uint16_t issued_win = 0;
        uint16_t single_touch_win = 4;
        uint16_t multi_touch_win = 4;
        uint32_t probe_ctr = 0;
        uint32_t throttled_cnt = 0;
        uint16_t at_resident = 0;       // Live AT entries owned by this core
        uint8_t throttle_tier = 0;      // 0=open, 1=cautious, 2=strict
        uint8_t l2_cong_ttl = 0;        // Decaying TTL of L2 MSHR congestion hint from L2C relay
    };
    static_assert(sizeof(CoreStats) == 24, "CoreStats must be exactly 24 bytes");

    struct PcAccEntry {
        uint8_t acc_nibbles = 0x22;     // [7:4] useful (0..15), [3:0] unused (0..15)
        uint8_t touch_nibbles = 0x22;   // [7:4] multi_touch (0..15), [3:0] single_touch (0..15)
    };
    static_assert(sizeof(PcAccEntry) == 2, "PcAccEntry must be exactly 2 bytes");

    struct alignas(4) PvtEntry {
        uint16_t line_tag = 0;          // 16-bit mixed tag of (pf_cl >> 6) and (pf_cl & 63)
        uint8_t pc_idx = 0;             // 0..255 index into pc_acc_
        uint8_t meta = 0;               // [7]=valid, [6]=hit, [5:4]=core_id, [3]=is_cluster, [2]=res, [1:0]=lru

        bool valid() const noexcept { return (meta & 0x80u) != 0u; }
        bool hit() const noexcept { return (meta & 0x40u) != 0u; }
        uint8_t core_id() const noexcept { return static_cast<uint8_t>((meta >> 4) & 0x03u); }
        bool is_cluster() const noexcept { return (meta & 0x08u) != 0u; }
        uint8_t lru() const noexcept { return meta & 0x03u; }

        void set_valid(bool v) noexcept {
            if (v) meta |= 0x80u;
            else meta &= static_cast<uint8_t>(~0x80u);
        }
        void set_hit(bool h) noexcept {
            if (h) meta |= 0x40u;
            else meta &= static_cast<uint8_t>(~0x40u);
        }
        void set_lru(uint8_t r) noexcept {
            meta = static_cast<uint8_t>((meta & 0xFCu) | (r & 0x03u));
        }
    };
    static_assert(sizeof(PvtEntry) == 4, "PvtEntry must be exactly 4 bytes");

    struct alignas(4) PageDeltaEntry {
        uint32_t page_tag = 0;          // [31]=valid, [30:0]=31-bit physical page tag
        uint8_t off_core = 0;           // [7:6]=core_id, [5:0]=last_off (0..63)
        int8_t last_delta = 0;          // Signed intra-4KB delta in [-32, +32]
        uint8_t conf_lru = 0;           // [7:5]=delta_conf (0..7), [4:2]=touch_cnt (0..7), [1:0]=lru (0..3)
        uint8_t pc_idx_hint = 0;        // First-touch pc_idx for single-vs-multi-touch attribution

        bool valid() const noexcept { return (page_tag & 0x80000000u) != 0u; }
        uint32_t tag31() const noexcept { return page_tag & 0x7FFFFFFFu; }
        uint8_t core_id() const noexcept { return static_cast<uint8_t>((off_core >> 6) & 0x03u); }
        uint8_t last_off() const noexcept { return off_core & 0x3Fu; }
        uint8_t delta_conf() const noexcept { return static_cast<uint8_t>((conf_lru >> 5) & 0x07u); }
        uint8_t touch_cnt() const noexcept { return static_cast<uint8_t>((conf_lru >> 2) & 0x07u); }
        uint8_t lru() const noexcept { return conf_lru & 0x03u; }

        void set_off_core(uint8_t cid, uint8_t off) noexcept {
            off_core = static_cast<uint8_t>(((cid & 0x03u) << 6) | (off & 0x3Fu));
        }
        void set_delta_conf(uint8_t dc) noexcept {
            const uint32_t c = dc > 7u ? 7u : static_cast<uint32_t>(dc);
            conf_lru = static_cast<uint8_t>((static_cast<uint32_t>(conf_lru) & 0x1Fu) | (c << 5));
        }
        void set_touch_cnt(uint8_t tc) noexcept {
            const uint32_t t = tc > 7u ? 7u : static_cast<uint32_t>(tc);
            conf_lru = static_cast<uint8_t>((static_cast<uint32_t>(conf_lru) & 0xE3u) | (t << 2));
        }
        void set_lru(uint8_t r) noexcept {
            conf_lru = static_cast<uint8_t>((conf_lru & 0xFCu) | (r & 0x03u));
        }
    };
    static_assert(sizeof(PageDeltaEntry) == 8, "PageDeltaEntry must be exactly 8 bytes");

    struct PageDeltaResult {
        bool confirmed_step = false;
        int8_t delta = 0;
        uint8_t delta_conf = 0;
    };

    static constexpr size_t STORAGE_BYTES = 3712;

    LlcCoreGuardCluster() noexcept { initialize(); }

    void initialize() noexcept {
        for (auto& c : cores_) {
            c = CoreStats{};
        }
        for (auto& p : pc_acc_) {
            p = PcAccEntry{};
        }
        for (size_t s = 0; s < kPvtSets; ++s) {
            for (size_t w = 0; w < kPvtWays; ++w) {
                PvtEntry& e = pvt_[s * kPvtWays + w];
                e = PvtEntry{};
                e.set_lru(static_cast<uint8_t>(w));
            }
        }
        for (size_t s = 0; s < kPageSets; ++s) {
            for (size_t w = 0; w < kPageWays; ++w) {
                PageDeltaEntry& e = page_delta_[s * kPageWays + w];
                e = PageDeltaEntry{};
                e.set_lru(static_cast<uint8_t>(w));
            }
        }
        cluster_issued_cnt_ = 0;
        pc_blocked_cnt_ = 0;
        core_blocked_cnt_ = 0;
        cluster_useful_win_ = 12;
        cluster_unused_win_ = 8;
        bw_ema_q4_ = 0;
        active_epoch_ctr_ = 0;
        active_core_mask_ = 1;
        prev_active_core_mask_ = 1;
        lost_race_div_.fill(0);
        pad_.fill(0);
    }

    static inline uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    static inline uint8_t pc_index(uint8_t core_id, uint64_t ip) noexcept {
        const uint8_t cid = core_id & 0x03u;
        if (ip == 0ULL) {
            return cid;
        }
        const uint64_t h = mix64(ip ^ (static_cast<uint64_t>(cid) * 0x9e3779b97f4a7c15ULL));
        return static_cast<uint8_t>(4u + (h % 252u));
    }

    bool is_multicore() const noexcept {
        const uint32_t mask = static_cast<uint32_t>(active_core_mask_ | prev_active_core_mask_);
        return __builtin_popcount(mask) >= 2;
    }

    void on_l2_meta(uint8_t core_id, bool l2_congested) noexcept {
        auto& c = cores_[core_id & 0x03u];
        c.l2_cong_ttl = l2_congested ? 16u : 0u;
    }

    bool is_l2_congested(uint8_t core_id) const noexcept {
        return cores_[core_id & 0x03u].l2_cong_ttl > 0u;
    }

    // Called on every LLC demand access (LOAD / RFO). Returns smoothed effective DRAM BW (0..15).
    uint8_t on_demand_observe(uint8_t core_id, uint8_t dram_bw,
                              bool meta_valid, bool meta_l2_congested) noexcept {
        const uint8_t cid = core_id & 0x03u;
        const uint8_t clamped_bw = dram_bw > 15u ? 15u : dram_bw;
        bw_ema_q4_ = static_cast<uint16_t>(
            (3u * static_cast<uint32_t>(bw_ema_q4_) + (static_cast<uint32_t>(clamped_bw) << 4)) >> 2);

        active_core_mask_ = static_cast<uint8_t>(active_core_mask_ | (1u << cid));
        auto& c = cores_[cid];
        ++c.demand_win;
        if (c.demand_win >= 32768u) {
            c.demand_win >>= 1;
            c.issued_win >>= 1;
        }

        if (meta_valid) {
            c.l2_cong_ttl = meta_l2_congested ? 16u : 0u;
        } else if (c.l2_cong_ttl > 0u) {
            --c.l2_cong_ttl;
        }

        ++active_epoch_ctr_;
        if (active_epoch_ctr_ >= 2048u) {
            active_epoch_ctr_ = 0u;
            prev_active_core_mask_ = active_core_mask_;
            active_core_mask_ = static_cast<uint8_t>(1u << cid);
        }

        return std::max<uint8_t>(clamped_bw, static_cast<uint8_t>(bw_ema_q4_ >> 4));
    }

    uint8_t current_eff_bw(uint8_t dram_bw) const noexcept {
        const uint8_t clamped_bw = dram_bw > 15u ? 15u : dram_bw;
        return std::max<uint8_t>(clamped_bw, static_cast<uint8_t>(bw_ema_q4_ >> 4));
    }

    // Closed-loop PVT (64 sets x 4 ways, zero double-counting)
    bool pvt_contains(uint64_t cl_addr) const noexcept {
        const size_t base = pvt_set(cl_addr) * kPvtWays;
        const uint16_t tag = pvt_tag16(cl_addr);
        for (size_t w = 0; w < kPvtWays; ++w) {
            const auto& e = pvt_[base + w];
            if (e.valid() && e.line_tag == tag) {
                return true;
            }
        }
        return false;
    }

    // Exact closed-loop PVT accounting across LOAD, RFO, and PREFETCH (zero double-counting).
    // Credits useful ONLY on verified timely LLC hits (cache_hit && useful_prefetch).
    // On lost-race misses (cache_hit == 0), clears valid immediately and applies a 1-in-8
    // lost-race penalty (catches 99%-redundant MSHR-merge spammers like Ligra/CF & rwkv while
    // keeping genuinely useful workloads well above throttle thresholds).
    // Returns true iff cl_addr was a timely useful hit on a cluster-prefetched line.
    bool pvt_on_access(uint64_t cl_addr, uint8_t cache_hit, bool useful_prefetch) noexcept {
        const size_t base = pvt_set(cl_addr) * kPvtWays;
        const uint16_t tag = pvt_tag16(cl_addr);
        for (size_t w = 0; w < kPvtWays; ++w) {
            auto& e = pvt_[base + w];
            if (e.valid() && e.line_tag == tag) {
                if (!e.hit()) {
                    const uint8_t owner = e.core_id();
                    const uint8_t pidx = e.pc_idx;
                    const bool is_cl = e.is_cluster();
                    if (cache_hit != 0u && useful_prefetch) {
                        e.set_hit(true);
                        record_core_outcome(owner, true);
                        record_pc_acc(pidx, true);
                        if (is_cl) {
                            record_cluster_outcome(true);
                        }
                        return is_cl;
                    }
                    // Lost-race miss (cache_hit == 0) or already-resident redundant line
                    e.set_valid(false);
                    if (cache_hit != 0u) {
                        record_core_outcome(owner, false);
                        record_pc_acc(pidx, false);
                        if (is_cl) {
                            record_cluster_outcome(false);
                        }
                    } else {
                        const uint8_t div = static_cast<uint8_t>((lost_race_div_[owner] + 1u) & 7u);
                        lost_race_div_[owner] = div;
                        if (div == 0u) {
                            record_core_outcome(owner, false);
                            record_pc_acc(pidx, false);
                            if (is_cl) {
                                record_cluster_outcome(false);
                            }
                        }
                    }
                }
                return false;
            }
        }
        return false;
    }

    void pvt_on_llc_evict(uint64_t evicted_cl) noexcept {
        if (evicted_cl == 0ULL) return;
        const size_t base = pvt_set(evicted_cl) * kPvtWays;
        const uint16_t tag = pvt_tag16(evicted_cl);
        for (size_t w = 0; w < kPvtWays; ++w) {
            auto& e = pvt_[base + w];
            if (e.valid() && e.line_tag == tag) {
                if (!e.hit()) {
                    record_core_outcome(e.core_id(), false);
                    record_pc_acc(e.pc_idx, false);
                    if (e.is_cluster()) {
                        record_cluster_outcome(false);
                    }
                }
                e.set_valid(false);  // Prevent any double-charging on later PVT eviction
                return;
            }
        }
    }

    void pvt_insert(uint64_t pf_cl, uint8_t core_id, uint8_t pc_idx, bool is_cluster) noexcept {
        const uint8_t cid = core_id & 0x03u;
        const size_t base = pvt_set(pf_cl) * kPvtWays;
        const uint16_t tag = pvt_tag16(pf_cl);

        // If already tracked, just refresh LRU without double-inserting
        for (size_t w = 0; w < kPvtWays; ++w) {
            if (pvt_[base + w].valid() && pvt_[base + w].line_tag == tag) {
                pvt_touch_lru(base, w);
                return;
            }
        }

        // Victim priority: (1) invalid way, (2) LRU among already-hit ways, (3) LRU among unhit ways
        size_t inv_way = kPvtWays;
        size_t hit_way = kPvtWays;
        uint8_t hit_max_lru = 0;
        size_t unhit_way = 0;
        uint8_t unhit_max_lru = 0;

        for (size_t w = 0; w < kPvtWays; ++w) {
            const auto& e = pvt_[base + w];
            if (!e.valid()) {
                inv_way = w;
                break;
            }
            const uint8_t r = e.lru();
            if (e.hit()) {
                if (hit_way == kPvtWays || r >= hit_max_lru) {
                    hit_max_lru = r;
                    hit_way = w;
                }
            } else {
                if (r >= unhit_max_lru) {
                    unhit_max_lru = r;
                    unhit_way = w;
                }
            }
        }

        const size_t victim_w =
            (inv_way < kPvtWays) ? inv_way : ((hit_way < kPvtWays) ? hit_way : unhit_way);

        auto& victim = pvt_[base + victim_w];
        if (victim.valid() && !victim.hit()) {
            record_core_outcome(victim.core_id(), false);
            record_pc_acc(victim.pc_idx, false);
            if (victim.is_cluster()) {
                record_cluster_outcome(false);
            }
        }

        const uint8_t old_lru = victim.lru();
        victim.line_tag = tag;
        victim.pc_idx = pc_idx;
        victim.meta = static_cast<uint8_t>(0x80u | ((cid & 0x03u) << 4) |
                                           (is_cluster ? 0x08u : 0x00u) | (old_lru & 0x03u));
        pvt_touch_lru(base, victim_w);

        auto& c = cores_[cid];
        if (c.issued_win < 65535u) {
            ++c.issued_win;
        }
    }

    // Cooperative L2C/L1D useful_prefetch hit on an LLC-prefetched line proves multi-touch page utility
    void on_coop_pf_page_touch(uint64_t page, uint8_t off) noexcept {
        const size_t base = page_set(page) * kPageWays;
        const uint32_t tag31 = page_tag31(page);
        for (size_t w = 0; w < kPageWays; ++w) {
            auto& e = page_delta_[base + w];
            if (e.valid() && e.tag31() == tag31) {
                if (off != e.last_off()) {
                    const uint8_t tc = e.touch_cnt();
                    if (tc < 7u) {
                        e.set_touch_cnt(static_cast<uint8_t>(tc + 1u));
                    }
                }
                return;
            }
        }
    }

    // Update page_delta_ (64 sets x 4 ways) on every LLC demand (LOAD/RFO).
    PageDeltaResult update_page_delta(uint64_t page, uint8_t off,
                                      uint8_t core_id, uint8_t pc_idx) noexcept {
        const uint8_t cid = core_id & 0x03u;
        const size_t base = page_set(page) * kPageWays;
        const uint32_t tag31 = page_tag31(page);

        for (size_t w = 0; w < kPageWays; ++w) {
            auto& e = page_delta_[base + w];
            if (e.valid() && e.tag31() == tag31) {
                page_touch_lru(base, w);
                PageDeltaResult res{};
                const uint8_t prev_off = e.last_off();
                if (off != prev_off) {
                    const uint8_t tc = e.touch_cnt();
                    if (tc < 7u) {
                        e.set_touch_cnt(static_cast<uint8_t>(tc + 1u));
                    }
                    const int d = static_cast<int>(off) - static_cast<int>(prev_off);
                    if (d != 0 && d >= -16 && d <= 16) {
                        if (d == static_cast<int>(e.last_delta)) {
                            uint8_t dc = e.delta_conf();
                            if (dc < 7u) ++dc;
                            e.set_delta_conf(dc);
                            if (dc >= 2u) {
                                res.confirmed_step = true;
                                res.delta = e.last_delta;
                                res.delta_conf = dc;
                            }
                        } else {
                            e.last_delta = static_cast<int8_t>(d);
                            e.set_delta_conf(1u);
                        }
                    } else {
                        // Large jump breaks consecutive intra-4KB delta run
                        e.last_delta = 0;
                        e.set_delta_conf(0u);
                    }
                    e.set_off_core(cid, off);
                }
                return res;
            }
        }

        // Miss: select invalid or LRU victim and attribute single-touch vs multi-touch page
        size_t victim_w = 0;
        uint8_t max_lru = 0;
        for (size_t w = 0; w < kPageWays; ++w) {
            const auto& e = page_delta_[base + w];
            if (!e.valid()) {
                victim_w = w;
                break;
            }
            const uint8_t r = e.lru();
            if (r >= max_lru) {
                max_lru = r;
                victim_w = w;
            }
        }

        auto& victim = page_delta_[base + victim_w];
        if (victim.valid()) {
            const bool is_multi = (victim.touch_cnt() > 1u);
            record_core_touch(victim.core_id(), is_multi);
            record_pc_touch(victim.pc_idx_hint, is_multi);
        }

        const uint8_t old_lru = victim.lru();
        victim.page_tag = 0x80000000u | tag31;
        victim.set_off_core(cid, off);
        victim.last_delta = 0;
        victim.conf_lru = static_cast<uint8_t>((1u << 2) | (old_lru & 0x03u));  // delta_conf=0, touch_cnt=1
        victim.pc_idx_hint = pc_idx;
        page_touch_lru(base, victim_w);
        return PageDeltaResult{};
    }

    // Per-core AT soft-quota helpers
    uint16_t at_resident(uint8_t core_id) const noexcept {
        return cores_[core_id & 0x03u].at_resident;
    }
    void on_at_insert_core(uint8_t core_id) noexcept {
        ++cores_[core_id & 0x03u].at_resident;
    }
    void on_at_evict_core(uint8_t core_id) noexcept {
        auto& r = cores_[core_id & 0x03u].at_resident;
        if (r > 0u) --r;
    }

    uint8_t core_tier(uint8_t core_id) const noexcept {
        return cores_[core_id & 0x03u].throttle_tier;
    }

    uint32_t core_acc_pct(uint8_t core_id) const noexcept {
        const auto& c = cores_[core_id & 0x03u];
        const uint32_t tot = static_cast<uint32_t>(c.useful_win) + static_cast<uint32_t>(c.unused_win);
        if (tot < 24u) return 75u;
        return std::min<uint32_t>(100u, (100u * static_cast<uint32_t>(c.useful_win)) / tot);
    }

    bool is_pc_bad_acc(uint8_t pc_idx) const noexcept {
        const auto& pe = pc_acc_[pc_idx];
        const uint32_t u = (pe.acc_nibbles >> 4) & 0x0Fu;
        const uint32_t w = pe.acc_nibbles & 0x0Fu;
        return (u + w >= 6u) && (u * 4u < (u + w));
    }

    bool is_pc_single_touch(uint8_t pc_idx) const noexcept {
        const auto& pe = pc_acc_[pc_idx];
        const uint32_t u = (pe.acc_nibbles >> 4) & 0x0Fu;
        const uint32_t w = pe.acc_nibbles & 0x0Fu;
        // If verified LLC prefetch accuracy for this PC is already >= 50%, never override it
        if ((u + w >= 6u) && (u * 2u >= (u + w))) {
            return false;
        }
        const uint32_t mt = (pe.touch_nibbles >> 4) & 0x0Fu;
        const uint32_t st = pe.touch_nibbles & 0x0Fu;
        return (mt + st >= 8u) && (mt * 5u < (mt + st));
    }

    // Core-aware fairness, BW ceiling & PC-pollution gate for LlcBingoSms
    uint8_t allow_bingo_degree(uint8_t core_id, uint8_t pc_idx,
                               uint8_t eff_bw, bool l2_congested) noexcept {
        const uint8_t cid = core_id & 0x03u;
        auto& c = cores_[cid];
        update_core_tier(cid);

        // 1. Strict universal LLC BW ceiling: HALT under DRAM saturation (bw >= 11)
        if (eff_bw >= 11u) {
            return 0u;
        }

        // 2. Per-PC pollution block (accuracy < 25% OR > 80% single-touch 4KB pages)
        if (is_pc_bad_acc(pc_idx) || is_pc_single_touch(pc_idx)) {
            ++pc_blocked_cnt_;
            ++c.throttled_cnt;
            const uint32_t p = c.probe_ctr++;
            if (eff_bw <= 5u && (p & 31u) == 0u) {
                return 1u;  // 1-in-32 low-BW recovery probe
            }
            return 0u;
        }

        // 3. Per-Core accuracy fairness
        if (c.throttle_tier == 2u) {
            ++core_blocked_cnt_;
            ++c.throttled_cnt;
            const uint32_t p = c.probe_ctr++;
            if (eff_bw <= 6u && (p & 15u) == 0u) {
                return 1u;  // 1-in-16 recovery probe
            }
            return 0u;
        }
        if (c.throttle_tier == 1u) {
            if (eff_bw >= 8u) {
                ++core_blocked_cnt_;
                ++c.throttled_cnt;
                return 0u;
            }
            return 1u;
        }

        // throttle_tier == 0 (open)
        if (eff_bw >= 9u || (l2_congested && (is_multicore() || eff_bw >= 6u))) {
            return 1u;
        }
        if (l2_congested) {
            return 2u;
        }
        return kMaxBingoDeg;
    }

    // Additive high-precision intra-4KB confirmed-delta spatial cluster predictor.
    // Runs ONLY when LlcBingoSms issued 0 prefetches on this demand!
    template <typename CacheT, typename ExtraDedupFn>
    uint8_t emit_cluster_prefetches(CacheT* intern, uint64_t page, uint8_t off,
                                    uint8_t core_id, uint8_t pc_idx,
                                    uint8_t eff_bw, bool l2_congested,
                                    const PageDeltaResult& pdr,
                                    ExtraDedupFn&& extra_dedup) {
        if (intern == nullptr || !pdr.confirmed_step || pdr.delta_conf < 2u || pdr.delta == 0) {
            return 0u;
        }

        const uint8_t cid = core_id & 0x03u;
        auto& c = cores_[cid];
        if (c.throttle_tier >= 2u) {
            return 0u;
        }
        if (is_pc_bad_acc(pc_idx) || is_pc_single_touch(pc_idx)) {
            return 0u;
        }

        const uint32_t cl_u = static_cast<uint32_t>(cluster_useful_win_);
        const uint32_t cl_tot = cl_u + static_cast<uint32_t>(cluster_unused_win_);
        const bool cluster_acc_ok = (cl_tot == 0u) || (cl_u * 5u >= cl_tot * 2u);  // >= 40%
        const bool cluster_hi_acc = (cl_tot > 0u) && (cl_u * 5u >= cl_tot * 3u);  // >= 60%

        const bool mc = is_multicore();
        if (mc) {
            // In 4C multi-core, never compete with saturated DRAM or congested L2 MSHRs
            if (eff_bw > 6u || l2_congested || c.throttle_tier != 0u) {
                return 0u;
            }
        } else {
            if (eff_bw > 8u) {
                return 0u;
            }
            if (eff_bw == 8u &&
                (l2_congested || c.throttle_tier != 0u || pdr.delta_conf < 3u || !cluster_hi_acc)) {
                return 0u;
            }
        }

        if (!cluster_acc_ok) {
            const uint32_t p = c.probe_ctr++;
            if (!(eff_bw <= 5u && !l2_congested && (p & 15u) == 0u)) {
                return 0u;
            }
        }

        const int deg =
            (cluster_acc_ok && pdr.delta_conf >= 3u && cluster_hi_acc && !l2_congested &&
             c.throttle_tier == 0u && (mc ? (eff_bw <= 4u) : (eff_bw <= 6u)))
                ? 2
                : 1;

        // Lead ahead of L1D/L2C on |delta| == 1 so LLC beats the 35-cycle LLC hit latency
        // instead of colliding in MSHR with L2C's +1 sequential prefetcher.
        const int abs_d = (pdr.delta < 0) ? -static_cast<int>(pdr.delta) : static_cast<int>(pdr.delta);
        const int start_k = (abs_d == 1) ? 2 : 1;

        uint8_t issued = 0;
        for (int i = 0; i < deg; ++i) {
            const int k = start_k + i;
            const int next_off = static_cast<int>(off) + k * static_cast<int>(pdr.delta);
            if (next_off < 0 || next_off >= 64) {
                break;  // Strictly intra-4KB physical page: (pf_cl >> 6) == page
            }
            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(next_off);
            if ((pf_cl >> 6) != page) {
                break;
            }
            if (pvt_contains(pf_cl) || extra_dedup(pf_cl)) {
                continue;
            }
            const auto pq_sz = intern->get_pq_size();
            const auto pq_occ = intern->get_pq_occupancy();
            const size_t reserve = (eff_bw >= 6u || mc) ? 2u : 0u;
            if (pq_sz.empty() || pq_occ.empty() || pq_occ.back() + reserve >= pq_sz.back()) {
                break;
            }
            if (intern->prefetch_line(champsim::address{pf_cl << LOG2_BLOCK_SIZE}, true, 0)) {
                pvt_insert(pf_cl, cid, pc_idx, /*is_cluster=*/true);
                ++cluster_issued_cnt_;
                ++issued;
            } else {
                break;
            }
        }
        return issued;
    }

private:
    static inline size_t pvt_set(uint64_t cl_addr) noexcept {
        return static_cast<size_t>(mix64(cl_addr) & (kPvtSets - 1u));
    }

    static inline uint16_t pvt_tag16(uint64_t cl_addr) noexcept {
        const uint64_t h = mix64(cl_addr);
        const uint16_t t = static_cast<uint16_t>((h >> 16) ^ (h >> 32));
        return t ? t : static_cast<uint16_t>(1u);
    }

    static inline size_t page_set(uint64_t page) noexcept {
        return static_cast<size_t>(mix64(page) & (kPageSets - 1u));
    }

    static inline uint32_t page_tag31(uint64_t page) noexcept {
        return static_cast<uint32_t>((page ^ (page >> 31)) & 0x7FFFFFFFu);
    }

    void pvt_touch_lru(size_t base, size_t hit_w) noexcept {
        const uint8_t old_lru = pvt_[base + hit_w].lru();
        if (old_lru == 0u) return;
        for (size_t w = 0; w < kPvtWays; ++w) {
            const uint8_t r = pvt_[base + w].lru();
            if (r < old_lru) {
                pvt_[base + w].set_lru(static_cast<uint8_t>(r + 1u));
            }
        }
        pvt_[base + hit_w].set_lru(0u);
    }

    void page_touch_lru(size_t base, size_t hit_w) noexcept {
        const uint8_t old_lru = page_delta_[base + hit_w].lru();
        if (old_lru == 0u) return;
        for (size_t w = 0; w < kPageWays; ++w) {
            const uint8_t r = page_delta_[base + w].lru();
            if (r < old_lru) {
                page_delta_[base + w].set_lru(static_cast<uint8_t>(r + 1u));
            }
        }
        page_delta_[base + hit_w].set_lru(0u);
    }

    void update_core_tier(uint8_t cid) noexcept {
        auto& c = cores_[cid & 0x03u];
        const uint32_t tot = static_cast<uint32_t>(c.useful_win) + static_cast<uint32_t>(c.unused_win);
        if (tot >= 24u) {
            const uint32_t u = static_cast<uint32_t>(c.useful_win);
            if (u * 4u < tot) {
                c.throttle_tier = 2u;  // < 25% -> strict
            } else if (u * 20u < tot * 9u) {
                c.throttle_tier = 1u;  // < 45% -> cautious
            } else if (u * 25u >= tot * 13u) {
                c.throttle_tier = 0u;  // >= 52% -> open
            } else if (c.throttle_tier == 2u) {
                c.throttle_tier = 1u;  // Recover from strict -> cautious at 45%..52%
            }
        }
    }

    void record_core_outcome(uint8_t cid, bool useful) noexcept {
        auto& c = cores_[cid & 0x03u];
        if (useful) ++c.useful_win;
        else ++c.unused_win;
        if (static_cast<uint32_t>(c.useful_win) + static_cast<uint32_t>(c.unused_win) >= 256u) {
            c.useful_win >>= 1;
            c.unused_win >>= 1;
        }
        update_core_tier(cid);
    }

    void record_core_touch(uint8_t cid, bool multi_touch) noexcept {
        auto& c = cores_[cid & 0x03u];
        if (multi_touch) ++c.multi_touch_win;
        else ++c.single_touch_win;
        if (static_cast<uint32_t>(c.multi_touch_win) + static_cast<uint32_t>(c.single_touch_win) >= 256u) {
            c.multi_touch_win >>= 1;
            c.single_touch_win >>= 1;
        }
    }

    void record_pc_acc(uint8_t pc_idx, bool useful) noexcept {
        auto& pe = pc_acc_[pc_idx];
        uint32_t u = (static_cast<uint32_t>(pe.acc_nibbles) >> 4) & 0x0Fu;
        uint32_t w = static_cast<uint32_t>(pe.acc_nibbles) & 0x0Fu;
        if (u >= 15u || w >= 15u) {
            u >>= 1;
            w >>= 1;
        }
        if (useful) ++u;
        else ++w;
        pe.acc_nibbles = static_cast<uint8_t>((u << 4) | (w & 0x0Fu));
    }

    void record_pc_touch(uint8_t pc_idx, bool multi_touch) noexcept {
        auto& pe = pc_acc_[pc_idx];
        uint32_t mt = (static_cast<uint32_t>(pe.touch_nibbles) >> 4) & 0x0Fu;
        uint32_t st = static_cast<uint32_t>(pe.touch_nibbles) & 0x0Fu;
        if (mt >= 15u || st >= 15u) {
            mt >>= 1;
            st >>= 1;
        }
        if (multi_touch) ++mt;
        else ++st;
        pe.touch_nibbles = static_cast<uint8_t>((mt << 4) | (st & 0x0Fu));
    }

    void record_cluster_outcome(bool useful) noexcept {
        if (useful) ++cluster_useful_win_;
        else ++cluster_unused_win_;
        if (static_cast<uint32_t>(cluster_useful_win_) + static_cast<uint32_t>(cluster_unused_win_) >= 256u) {
            cluster_useful_win_ >>= 1;
            cluster_unused_win_ >>= 1;
        }
    }

    // Ordered by descending alignment for zero compiler padding (3,712 B exact)
    std::array<CoreStats, kNumCores> cores_{};          //   96 B (align 4)
    std::array<PvtEntry, kPvtEntries> pvt_{};           // 1024 B (align 4)
    std::array<PageDeltaEntry, kPageEntries> page_delta_{};  // 2048 B (align 4)
    uint32_t cluster_issued_cnt_ = 0;                   //    4 B
    uint32_t pc_blocked_cnt_ = 0;                       //    4 B
    uint32_t core_blocked_cnt_ = 0;                     //    4 B
    uint16_t cluster_useful_win_ = 12;                  //    2 B
    uint16_t cluster_unused_win_ = 8;                   //    2 B
    uint16_t bw_ema_q4_ = 0;                            //    2 B
    uint16_t active_epoch_ctr_ = 0;                     //    2 B
    std::array<PcAccEntry, kPcAccEntries> pc_acc_{};    //  512 B (align 1)
    uint8_t active_core_mask_ = 1;                      //    1 B
    uint8_t prev_active_core_mask_ = 1;                 //    1 B
    std::array<uint8_t, kNumCores> lost_race_div_{};    //    4 B
    std::array<uint8_t, 6> pad_{};                      //    6 B
};

static_assert(sizeof(LlcCoreGuardCluster) == LlcCoreGuardCluster::STORAGE_BYTES,
              "LlcCoreGuardCluster storage size mismatch (expected 3,712 B)");

}  // namespace agent_llc_ns
