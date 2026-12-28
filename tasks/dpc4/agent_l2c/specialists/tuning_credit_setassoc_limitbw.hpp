#ifndef AGENT_L2C_TUNING_CREDIT_SETASSOC_LIMITBW_HPP
#define AGENT_L2C_TUNING_CREDIT_SETASSOC_LIMITBW_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "tuning_bw_timeliness.hpp"

namespace agent_l2c_ns {

// Strictly dram_bw >= 11 per-specialist fast-window LimitBW admission & degree governor (256 bytes).
// Guaranteed 100% transparent on FullBW (!is_active(bw)).
class LimitBwWasteGovernor {
public:
    static constexpr const char* NAME = "limit_bw_waste_governor";
    static constexpr size_t MAX_SPECS = 8;

    struct SpecWindow {
        uint16_t hi_hits = 1;       // Fast LimitBW window; halves at hi_total >= 64
        uint16_t hi_total = 2;
        uint16_t hi_late = 1;       // Fast LimitBW lateness; halves at hi_useful >= 64
        uint16_t hi_useful = 2;
        uint16_t all_hits = 1;      // Overall fast window; halves at all_total >= 128
        uint16_t all_total = 2;
        uint16_t throttle_ctr = 0;
        uint16_t reserved = 0;
    };
    static_assert(sizeof(SpecWindow) == 16, "SpecWindow must be exactly 16 bytes");

    static constexpr size_t STORAGE_BYTES = 256;

    void reset() {
        for (auto& w : spec_win_) w = SpecWindow{};
        global_hi_hits_ = 2;
        global_hi_total_ = 4;
        bw_ewma_q4_ = 0;
        bw_hi_streak_ = 0;
        young_wrap_skips_ = 0;
        pad_.fill(0);
    }

    // Called on every demand access with instantaneous get_dram_bw() in [0..15]
    void on_access(uint8_t bw) {
        const uint32_t bw_q4 = static_cast<uint32_t>(bw) << 4;
        bw_ewma_q4_ = static_cast<uint16_t>((3u * static_cast<uint32_t>(bw_ewma_q4_) + bw_q4) >> 2);
        if (bw >= 11u) {
            if (bw_hi_streak_ < 0xFFFFu) ++bw_hi_streak_;
        } else {
            bw_hi_streak_ = static_cast<uint16_t>(bw_hi_streak_ >> 1);
        }
    }

    void record_young_wrap_skip() {
        ++young_wrap_skips_;
    }

    uint32_t young_wrap_skips() const { return young_wrap_skips_; }

    void record_outcome(uint8_t spec_id, bool bw_hi_true, bool useful, bool is_late) {
        if (spec_id >= MAX_SPECS) return;
        auto& w = spec_win_[spec_id];

        if (w.all_total >= 128u) {
            w.all_hits = static_cast<uint16_t>((w.all_hits + 1u) >> 1);
            w.all_total = static_cast<uint16_t>(std::max<uint16_t>(2u, (w.all_total + 1u) >> 1));
        }
        ++w.all_total;
        if (useful) ++w.all_hits;

        if (bw_hi_true) {
            if (w.hi_total >= 64u) {
                w.hi_hits = static_cast<uint16_t>((w.hi_hits + 1u) >> 1);
                w.hi_total = static_cast<uint16_t>(std::max<uint16_t>(2u, (w.hi_total + 1u) >> 1));
            }
            ++w.hi_total;
            if (useful) ++w.hi_hits;

            if (useful) {
                if (w.hi_useful >= 64u) {
                    w.hi_late = static_cast<uint16_t>((w.hi_late + 1u) >> 1);
                    w.hi_useful = static_cast<uint16_t>(std::max<uint16_t>(2u, (w.hi_useful + 1u) >> 1));
                }
                ++w.hi_useful;
                if (is_late) ++w.hi_late;
            }

            if (global_hi_total_ >= 128u) {
                global_hi_hits_ = static_cast<uint16_t>((global_hi_hits_ + 1u) >> 1);
                global_hi_total_ = static_cast<uint16_t>(std::max<uint16_t>(2u, (global_hi_total_ + 1u) >> 1));
            }
            ++global_hi_total_;
            if (useful) ++global_hi_hits_;
        }
    }

    // Strictly inactive below dram_bw == 11 (and requires sustained high BW at dram_bw == 11)
    bool is_active(uint8_t bw) const {
        return (bw >= 12u) || (bw >= 11u && (bw_ewma_q4_ >> 4) >= 10u);
    }

    bool allow_issue(uint8_t spec_id, double bucket_prec, uint16_t bucket_samples, uint8_t bw) {
        if (!is_active(bw) || spec_id >= MAX_SPECS) return true;

        auto& win = spec_win_[spec_id];
        const bool has_samples =
            (win.hi_total >= 16u) || (win.all_total >= 16u) || (bucket_samples >= 16u);
        if (!has_samples) return true;

        const double eff_acc = compute_eff_acc(win, bucket_prec, bucket_samples);
        const double global_acc =
            (global_hi_total_ >= 32u)
                ? (static_cast<double>(global_hi_hits_) / static_cast<double>(global_hi_total_))
                : 0.60;

        double floor = 0.38;
        if (bw >= 14u) {
            floor = (global_acc < 0.55) ? 0.58 : 0.50;
        } else if (bw >= 13u) {
            floor = (global_acc < 0.50) ? 0.52 : 0.45;
        } else {
            floor = (global_acc < 0.45) ? 0.45 : 0.38;
        }

        if (eff_acc < 0.32) {
            return ((++win.throttle_ctr) & 31u) == 0u;
        }
        if (eff_acc < floor) {
            const uint16_t mask = (bw >= 14u) ? 15u : ((bw >= 13u) ? 7u : 3u);
            return ((++win.throttle_ctr) & mask) == 0u;
        }
        return true;
    }

    bool prefer_fill_llc(uint8_t spec_id, double bucket_prec, uint16_t bucket_samples,
                         uint8_t bw) const {
        if (!is_active(bw) || spec_id >= MAX_SPECS) return false;
        const auto& win = spec_win_[spec_id];
        const bool has_samples =
            (win.hi_total >= 16u) || (win.all_total >= 16u) || (bucket_samples >= 16u);
        if (!has_samples) return false;
        return compute_eff_acc(win, bucket_prec, bucket_samples) < 0.60;
    }

    uint8_t adjust_degree(uint8_t spec_id, uint8_t base_deg, double bucket_prec,
                          uint16_t bucket_samples, uint8_t bw) const {
        if (!is_active(bw) || base_deg == 0u || spec_id >= MAX_SPECS) return base_deg;

        const auto& win = spec_win_[spec_id];
        const double eff_acc = compute_eff_acc(win, bucket_prec, bucket_samples);

        if (eff_acc >= 0.85) {
            // Ultra-clean star streams: preserve degree 2 even under saturated LimitBW
            return std::max<uint8_t>(base_deg, 2u);
        }
        if (eff_acc >= 0.72) {
            return (bw >= 14u) ? std::min<uint8_t>(base_deg, 2u)
                               : std::max<uint8_t>(base_deg, 2u);
        }
        if (eff_acc >= 0.55) {
            return std::min<uint8_t>(base_deg, (bw >= 13u) ? 1u : 2u);
        }
        return std::min<uint8_t>(base_deg, 1u);
    }

private:
    static double compute_eff_acc(const SpecWindow& win, double bucket_prec,
                                  uint16_t bucket_samples) {
        double spec_acc = 0.55;
        if (win.hi_total >= 16u) {
            spec_acc = static_cast<double>(win.hi_hits) / static_cast<double>(win.hi_total);
        } else if (win.all_total >= 16u) {
            spec_acc = static_cast<double>(win.all_hits) / static_cast<double>(win.all_total);
        }

        if (bucket_samples < 16u) {
            return spec_acc;
        }
        if (bucket_prec >= 0.75) {
            // Protect verified high-accuracy star buckets even if a sibling bucket is noisy
            return bucket_prec;
        }
        if (win.hi_total >= 16u) {
            // Fast-window drop catches phase changes quickly, and bad buckets cannot
            // hide behind a higher sibling specialist accuracy.
            return std::min(bucket_prec, spec_acc);
        }
        return bucket_prec;
    }

    std::array<SpecWindow, MAX_SPECS> spec_win_{};  // 128 B
    uint16_t global_hi_hits_ = 2;                   //   2 B
    uint16_t global_hi_total_ = 4;                  //   2 B
    uint16_t bw_ewma_q4_ = 0;                       //   2 B
    uint16_t bw_hi_streak_ = 0;                     //   2 B
    uint32_t young_wrap_skips_ = 0;                 //   4 B (offset 136, naturally 4B-aligned)
    std::array<uint8_t, 116> pad_{};                // 116 B -> total 256 B exact
};

static_assert(sizeof(LimitBwWasteGovernor) == LimitBwWasteGovernor::STORAGE_BYTES,
              "LimitBwWasteGovernor must be exactly 256 bytes");

// Wrap-safe O(4) 512-entry (128 sets x 4 ways) set-associative credit & timeliness tracker (6,272 bytes):
// - BASE_STORAGE_BYTES   = 4,096 (slots_) + 128 (set_rr_) + 512 (counters_) = 4,736 B
// - TIMING_STORAGE_BYTES = 1,024 (issue_q4_) + 512 (late_counters_)         = 1,536 B
// - STORAGE_BYTES        = 6,272 B (net +2,176 B vs old 256-entry O(256) ring)
class SetAssocCreditTracker {
public:
    static constexpr size_t MAX_SPECS = 8;
    static constexpr size_t MAX_BUCKETS = 8;
    static constexpr size_t NUM_SETS = 128;
    static constexpr size_t NUM_WAYS = 4;
    static constexpr size_t TOTAL_SLOTS = NUM_SETS * NUM_WAYS;  // 512

    struct SlotEntry {
        uint32_t cl_tag = 0;  // 4B hashed cache-line tag (non-zero when valid)
        uint16_t pc_sig = 0;  // 2B: bits[9:0]=pc_idx, bits[15:10]=pc_tag6 (0=untracked)
        uint8_t meta = 0;     // 1B: [2:0]=spec_id, [5:3]=bucket_id, [6]=bw_hi_true, [7]=fill_l2
        uint8_t state = 0;    // 1B: 0=empty, 1=issued_inflight, 2=demanded_inflight, 3=filled_l2, 4=done

        uint8_t spec_id() const { return meta & 0x07u; }
        uint8_t bucket_id() const { return (meta >> 3) & 0x07u; }
        bool bw_hi() const { return ((meta >> 6) & 1u) != 0u; }
        bool fill_l2() const { return ((meta >> 7) & 1u) != 0u; }
    };
    static_assert(sizeof(SlotEntry) == 8, "SlotEntry must be exactly 8 bytes");

    struct BucketCounter {
        uint16_t hits = 1;    // Jeffreys-like prior 1/4 = 0.25
        uint16_t total = 4;
    };
    static_assert(sizeof(BucketCounter) == 4, "BucketCounter must be exactly 4 bytes");

    struct LateCounter {
        uint16_t late = 1;    // Prior 1/4 = 0.25
        uint16_t useful = 4;
    };
    static_assert(sizeof(LateCounter) == 4, "LateCounter must be exactly 4 bytes");

    static constexpr size_t BASE_STORAGE_BYTES =
        NUM_SETS * NUM_WAYS * sizeof(SlotEntry) +
        NUM_SETS * sizeof(uint8_t) +
        MAX_SPECS * MAX_BUCKETS * 2 * sizeof(BucketCounter);  // 4096 + 128 + 512 = 4,736 bytes

    static constexpr size_t TIMING_STORAGE_BYTES =
        NUM_SETS * NUM_WAYS * sizeof(uint16_t) +
        MAX_SPECS * MAX_BUCKETS * 2 * sizeof(LateCounter);    // 1024 + 512 = 1,536 bytes

    static constexpr size_t STORAGE_BYTES = BASE_STORAGE_BYTES + TIMING_STORAGE_BYTES;  // 6,272 bytes

    void reset() {
        for (auto& set : slots_) {
            for (auto& e : set) e = SlotEntry{};
        }
        for (auto& set : issue_q4_) {
            for (auto& q : set) q = 0;
        }
        set_rr_.fill(0);
        for (auto& s : counters_)
            for (auto& b : s)
                for (auto& c : b) c = BucketCounter{};
        for (auto& s : late_counters_)
            for (auto& b : s)
                for (auto& lc : b) lc = LateCounter{};
    }

    bool is_inflight(uint64_t cl_addr) const {
        uint32_t set = 0, tag = 0;
        index_cl(cl_addr, set, tag);
        const auto& s = slots_[set];
        for (size_t w = 0; w < NUM_WAYS; ++w) {
            const uint8_t st = s[w].state;
            if ((st == 1u || st == 2u || st == 3u) && s[w].cl_tag == tag) {
                return true;
            }
        }
        return false;
    }

    void record_issue(uint64_t cl_addr, uint8_t spec_id, uint8_t bucket_id,
                      bool bw_hi_true, bool fill_l2, uint16_t pc_sig, uint64_t now_cycle,
                      uint32_t avg_fill_lat, PcThrottleFilter& pc_filter,
                      LimitBwWasteGovernor& limit_gov) {
        uint32_t set = 0, tag = 0;
        index_cl(cl_addr, set, tag);
        const uint16_t cur_q4 = static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        auto& s = slots_[set];
        auto& q = issue_q4_[set];

        // Step 1: If same tag already present in set, overwrite cleanly without false-miss charge
        size_t victim = NUM_WAYS;
        bool matched_existing = false;
        for (size_t w = 0; w < NUM_WAYS; ++w) {
            if (s[w].state != 0u && s[w].cl_tag == tag) {
                victim = w;
                matched_existing = true;
                break;
            }
        }

        // Step 2: Victim selection priority across w = 0..3 starting from set_rr_[set] & 3u:
        //   1. First way with state == 0u || state == 4u (empty/done — zero penalty)
        //   2. First way with state == 2u (demanded_inflight — already credited, zero penalty)
        //   3. Oldest STALE way (state == 1u with elapsed >= stale_inflight, or state == 3u with
        //      elapsed >= stale_filled) so expired LLC-only entries are reaped & never pin ways
        //      above fresh filled L2 lines.
        //   4. Oldest remaining way with state == 3u (young filled_l2, max elapsed)
        //   5. Oldest remaining way with state == 1u (young issued_inflight, max elapsed)
        if (!matched_existing) {
            const uint32_t stale_inflight =
                std::clamp<uint32_t>((avg_fill_lat * 3u) >> 1, 160u, 800u);
            const uint32_t stale_filled =
                std::clamp<uint32_t>(avg_fill_lat * 2u, 256u, 1024u);

            const uint8_t start_w = static_cast<uint8_t>(set_rr_[set] & 3u);
            size_t cand_empty_done = NUM_WAYS;
            size_t cand_demanded = NUM_WAYS;
            size_t cand_stale = NUM_WAYS;
            uint32_t max_stale_elapsed = 0;
            size_t cand_filled = NUM_WAYS;
            uint32_t max_filled_elapsed = 0;
            size_t cand_issued = NUM_WAYS;
            uint32_t max_issued_elapsed = 0;

            for (size_t k = 0; k < NUM_WAYS; ++k) {
                const size_t w = (static_cast<size_t>(start_w) + k) & 3u;
                const uint8_t st = s[w].state;
                if (st == 0u || st == 4u) {
                    if (cand_empty_done == NUM_WAYS) cand_empty_done = w;
                } else if (st == 2u) {
                    if (cand_demanded == NUM_WAYS) cand_demanded = w;
                } else if (st == 3u) {
                    const uint32_t el =
                        static_cast<uint32_t>(static_cast<uint16_t>(cur_q4 - q[w])) << 2;
                    if (el >= stale_filled) {
                        if (cand_stale == NUM_WAYS || el > max_stale_elapsed) {
                            cand_stale = w;
                            max_stale_elapsed = el;
                        }
                    } else if (cand_filled == NUM_WAYS || el > max_filled_elapsed) {
                        cand_filled = w;
                        max_filled_elapsed = el;
                    }
                } else if (st == 1u) {
                    const uint32_t el =
                        static_cast<uint32_t>(static_cast<uint16_t>(cur_q4 - q[w])) << 2;
                    if (el >= stale_inflight) {
                        if (cand_stale == NUM_WAYS || el > max_stale_elapsed) {
                            cand_stale = w;
                            max_stale_elapsed = el;
                        }
                    } else if (cand_issued == NUM_WAYS || el > max_issued_elapsed) {
                        cand_issued = w;
                        max_issued_elapsed = el;
                    }
                }
            }

            if (cand_empty_done != NUM_WAYS) {
                victim = cand_empty_done;
            } else if (cand_demanded != NUM_WAYS) {
                victim = cand_demanded;
            } else if (cand_stale != NUM_WAYS) {
                victim = cand_stale;
            } else if (cand_filled != NUM_WAYS) {
                victim = cand_filled;
            } else {
                victim = (cand_issued != NUM_WAYS) ? cand_issued : static_cast<size_t>(start_w);
            }

            // Step 3: Young-Inflight Wrap Protection
            const auto& v = s[victim];
            if (v.state == 1u || v.state == 3u) {
                const uint32_t elapsed =
                    static_cast<uint32_t>(static_cast<uint16_t>(cur_q4 - q[victim])) << 2;
                const uint32_t threshold = (v.state == 1u) ? stale_inflight : stale_filled;
                if (elapsed >= threshold) {
                    update_counter(v.spec_id(), v.bucket_id(), v.bw_hi(), false);
                    pc_filter.record_outcome(v.pc_sig, false);
                    limit_gov.record_outcome(v.spec_id(), v.bw_hi(), false, false);
                } else {
                    limit_gov.record_young_wrap_skip();
                }
            }
        }

        // Step 4: Populate victim slot, 4-cycle timestamp, and round-robin cursor
        auto& slot = s[victim];
        slot.cl_tag = tag;
        slot.pc_sig = pc_sig;
        slot.meta = static_cast<uint8_t>((spec_id & 0x07u) |
                                         ((bucket_id & 0x07u) << 3) |
                                         (bw_hi_true ? 0x40u : 0u) |
                                         (fill_l2 ? 0x80u : 0u));
        slot.state = 1u;
        q[victim] = cur_q4;
        set_rr_[set] = static_cast<uint8_t>((victim + 1u) & 3u);
    }

    void on_demand(uint64_t cl_addr, uint64_t now_cycle, bool cache_hit,
                   bool useful_prefetch, uint32_t avg_fill_lat,
                   PcThrottleFilter& pc_filter, LimitBwWasteGovernor& limit_gov) {
        uint32_t set = 0, tag = 0;
        index_cl(cl_addr, set, tag);
        const uint16_t cur_q4 = static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        auto& s = slots_[set];
        const auto& q = issue_q4_[set];

        for (size_t w = 0; w < NUM_WAYS; ++w) {
            auto& slot = s[w];
            if ((slot.state == 1u || slot.state == 3u) && slot.cl_tag == tag) {
                if (slot.state == 1u && cache_hit && !useful_prefetch) {
                    // Redundant already-resident line
                    slot.state = 4u;
                    break;
                }
                const uint32_t elapsed =
                    static_cast<uint32_t>(static_cast<uint16_t>(cur_q4 - q[w])) << 2;
                // Exact FillL2 timeliness detection:
                // Already-filled L2 hits (state == 3 && cache_hit) are never falsely marked late.
                const bool is_late = slot.fill_l2()
                                         ? ((slot.state == 1u) || !cache_hit)
                                         : (elapsed < (avg_fill_lat >> 1));
                const uint8_t spec = slot.spec_id();
                const uint8_t bkt = slot.bucket_id();
                const bool bh = slot.bw_hi();
                const uint16_t ps = slot.pc_sig;
                slot.state = (slot.state == 1u) ? 2u : 4u;
                update_counter(spec, bkt, bh, true);
                update_late(spec, bkt, bh, is_late);
                pc_filter.record_outcome(ps, true);
                limit_gov.record_outcome(spec, bh, true, is_late);
                break;
            }
        }
    }

    // Called on L2C cache fill: returns measured prefetch fill latency (0 if untracked or stale).
    uint32_t on_cache_fill(uint64_t cl_addr, bool is_prefetch, uint64_t now_cycle) {
        uint32_t set = 0, tag = 0;
        index_cl(cl_addr, set, tag);
        const uint16_t cur_q4 = static_cast<uint16_t>((now_cycle >> 2) & 0xFFFFu);
        auto& s = slots_[set];
        const auto& q = issue_q4_[set];

        for (size_t w = 0; w < NUM_WAYS; ++w) {
            auto& slot = s[w];
            if ((slot.state == 1u || slot.state == 2u) && slot.cl_tag == tag) {
                const uint32_t lat =
                    static_cast<uint32_t>(static_cast<uint16_t>(cur_q4 - q[w])) << 2;
                if (slot.state == 1u && is_prefetch) {
                    slot.state = 3u;  // filled into L2, waiting for demand
                } else {
                    slot.state = 4u;  // merged late fill or demand fill
                }
                return (lat > 16384u) ? 0u : lat;
            }
        }
        return 0u;
    }

    // Called when an L2C line is evicted: catch unused prefetch fills immediately
    void on_evict_l2(uint64_t evicted_cl, PcThrottleFilter& pc_filter,
                     LimitBwWasteGovernor& limit_gov) {
        if (evicted_cl == 0u) return;
        uint32_t set = 0, tag = 0;
        index_cl(evicted_cl, set, tag);
        auto& s = slots_[set];

        for (size_t w = 0; w < NUM_WAYS; ++w) {
            auto& slot = s[w];
            if (slot.state == 3u && slot.cl_tag == tag) {
                const uint8_t spec = slot.spec_id();
                const uint8_t bkt = slot.bucket_id();
                const bool bh = slot.bw_hi();
                const uint16_t ps = slot.pc_sig;
                slot.state = 0u;
                update_counter(spec, bkt, bh, false);
                pc_filter.record_outcome(ps, false);
                limit_gov.record_outcome(spec, bh, false, false);
                break;
            }
        }
    }

    double precision(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
        if (spec_id >= MAX_SPECS) return 0.25;
        const auto& c = counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0];
        if (bw_hi && c.total < 12u) {
            const auto& lo = counters_[spec_id][bucket_id & 7u][0];
            if (lo.total >= 12u) {
                return static_cast<double>(lo.hits) / static_cast<double>(lo.total);
            }
        }
        return static_cast<double>(c.hits) / static_cast<double>(c.total);
    }

    uint16_t sample_count(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
        if (spec_id >= MAX_SPECS) return 0;
        const auto& c = counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0];
        if (bw_hi && c.total < 12u) {
            const auto& lo = counters_[spec_id][bucket_id & 7u][0];
            if (lo.total >= 12u) return lo.total;
        }
        return c.total;
    }

    double late_rate(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
        if (spec_id >= MAX_SPECS) return 0.25;
        const auto& lc = late_counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0];
        if (bw_hi && lc.useful < 12u) {
            const auto& lo = late_counters_[spec_id][bucket_id & 7u][0];
            if (lo.useful >= 12u) {
                return static_cast<double>(lo.late) / static_cast<double>(lo.useful);
            }
        }
        return static_cast<double>(lc.late) / static_cast<double>(lc.useful);
    }

private:
    static uint64_t mix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static void index_cl(uint64_t cl_addr, uint32_t& set, uint32_t& tag) {
        const uint64_t h = mix64(cl_addr);
        set = static_cast<uint32_t>((h >> 32) & 127u);
        tag = static_cast<uint32_t>(h & 0xFFFFFFFFu);
        if (tag == 0u) tag = 1u;
    }

    void update_counter(uint8_t s, uint8_t b, bool bw_hi, bool useful) {
        if (s >= MAX_SPECS) return;
        auto& c = counters_[s][b & 7u][bw_hi ? 1 : 0];
        if (c.total >= 512u) {
            c.hits = static_cast<uint16_t>((c.hits + 1u) >> 1);
            c.total = static_cast<uint16_t>(std::max<uint16_t>(2u, (c.total + 1u) >> 1));
        }
        ++c.total;
        if (useful) ++c.hits;
    }

    void update_late(uint8_t s, uint8_t b, bool bw_hi, bool is_late) {
        if (s >= MAX_SPECS) return;
        auto& lc = late_counters_[s][b & 7u][bw_hi ? 1 : 0];
        if (lc.useful >= 512u) {
            lc.late = static_cast<uint16_t>((lc.late + 1u) >> 1);
            lc.useful = static_cast<uint16_t>(std::max<uint16_t>(2u, (lc.useful + 1u) >> 1));
        }
        ++lc.useful;
        if (is_late) ++lc.late;
    }

    // Ordered by descending alignment (4, 2, 2, 2, 1) -> zero implicit padding, exact 6,272 bytes.
    std::array<std::array<SlotEntry, NUM_WAYS>, NUM_SETS> slots_{};                         // 4,096 B
    std::array<std::array<std::array<BucketCounter, 2>, MAX_BUCKETS>, MAX_SPECS> counters_{};       // 512 B
    std::array<std::array<std::array<LateCounter, 2>, MAX_BUCKETS>, MAX_SPECS> late_counters_{};    // 512 B
    std::array<std::array<uint16_t, NUM_WAYS>, NUM_SETS> issue_q4_{};                       // 1,024 B
    std::array<uint8_t, NUM_SETS> set_rr_{};                                                //   128 B
};

static_assert(SetAssocCreditTracker::BASE_STORAGE_BYTES == 4736,
              "SetAssocCreditTracker::BASE_STORAGE_BYTES must be 4,736 bytes");
static_assert(SetAssocCreditTracker::TIMING_STORAGE_BYTES == 1536,
              "SetAssocCreditTracker::TIMING_STORAGE_BYTES must be 1,536 bytes");
static_assert(SetAssocCreditTracker::STORAGE_BYTES == 6272,
              "SetAssocCreditTracker::STORAGE_BYTES must be 6,272 bytes");
static_assert(sizeof(SetAssocCreditTracker) == SetAssocCreditTracker::STORAGE_BYTES,
              "SetAssocCreditTracker sizeof must match STORAGE_BYTES (6,272 bytes) exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_CREDIT_SETASSOC_LIMITBW_HPP
