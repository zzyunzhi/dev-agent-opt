#ifndef AGENT_L2C_TUNING_Q_ARBITER_BW_HPP
#define AGENT_L2C_TUNING_Q_ARBITER_BW_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace agent_l2c_ns {

// Unified Online 4-Tier BW-Aware Q-Utility Cross-Specialist Arbiter,
// Zero-PC-Safe Per-Page Accuracy/Sequentiality Filter, and LimitBW Governor.
// Exact hardware storage: 2,048 + 1,024 + 64 = 3,136 bytes.
class UnifiedQArbiter {
public:
    static constexpr const char* NAME = "tuning_q_arbiter_bw";
    static constexpr size_t MAX_SPECS = 8;
    static constexpr size_t MAX_BUCKETS = 8;
    static constexpr size_t NUM_TIERS = 4;
    static constexpr size_t PAGE_SETS = 32;
    static constexpr size_t PAGE_WAYS = 4;
    static constexpr size_t MAX_POOL = 24;

    struct UtilityEntry {
        uint16_t useful = 1;  // 2 B (prior 1/4 = 0.25)
        uint16_t total = 4;   // 2 B
        uint16_t late = 1;    // 2 B (prior 1/4 = 0.25)
        int16_t q_util = 0;   // 2 B: EWMA net utility in [-1024, +1024]
    };
    static_assert(sizeof(UtilityEntry) == 8, "UtilityEntry must be exactly 8 bytes");

    struct PageAccEntry {
        uint32_t page_tag = 0;  // 4 B
        uint8_t issued = 0;     // 1 B: resolved prefetch outcomes (halved at 64)
        uint8_t useful = 0;     // 1 B: useful prefetch outcomes
        uint8_t last_off = 0;   // 1 B: [5:0]=last_off, [6]=dir_neg, [7]=valid
        uint8_t seq_lru = 0;    // 1 B: [3:0]=seq_streak (0..15), [7:4]=lru_nibble (0..3)

        bool valid() const { return (last_off & 0x80u) != 0u; }
        bool dir_neg() const { return (last_off & 0x40u) != 0u; }
        uint8_t offset() const { return static_cast<uint8_t>(last_off & 0x3Fu); }
        uint8_t seq_streak() const { return static_cast<uint8_t>(seq_lru & 0x0Fu); }
        uint8_t lru() const { return static_cast<uint8_t>((seq_lru >> 4) & 0x0Fu); }

        void set_last_off(uint8_t off, bool neg, bool is_valid) {
            last_off = static_cast<uint8_t>((off & 0x3Fu) |
                                            (neg ? 0x40u : 0u) |
                                            (is_valid ? 0x80u : 0u));
        }
        void set_seq_streak(uint8_t s) {
            seq_lru = static_cast<uint8_t>((seq_lru & 0xF0u) | (s & 0x0Fu));
        }
        void set_lru(uint8_t l) {
            seq_lru = static_cast<uint8_t>((seq_lru & 0x0Fu) | ((l & 0x0Fu) << 4));
        }
    };
    static_assert(sizeof(PageAccEntry) == 8, "PageAccEntry must be exactly 8 bytes");

    struct BwGovernorState {
        std::array<uint64_t, 4> global_useful_bits{};  // 32 B: 256-outcome rolling global accuracy bitmap
        uint32_t fill_lat_baseline = 64;               // 4 B: low-BW min fill latency EMA
        uint32_t global_head = 0;                      // 4 B: 0..255
        uint32_t global_samples = 0;                   // 4 B: 0..256
        uint32_t probe_ctr = 0;                        // 4 B
        uint32_t lru_tick = 0;                         // 4 B
        uint32_t reserved[3]{};                        // 12 B
    };
    static_assert(sizeof(BwGovernorState) == 64, "BwGovernorState must be exactly 64 bytes");

    static constexpr size_t UTIL_STORAGE_BYTES =
        MAX_SPECS * MAX_BUCKETS * NUM_TIERS * sizeof(UtilityEntry);        // 2,048 B
    static constexpr size_t PAGE_FILTER_STORAGE_BYTES =
        PAGE_SETS * PAGE_WAYS * sizeof(PageAccEntry);                      // 1,024 B
    static constexpr size_t GOV_STORAGE_BYTES = sizeof(BwGovernorState);   //    64 B
    static constexpr size_t STORAGE_BYTES =
        UTIL_STORAGE_BYTES + PAGE_FILTER_STORAGE_BYTES + GOV_STORAGE_BYTES;  // 3,136 B
    static_assert(STORAGE_BYTES == 3136, "UnifiedQArbiter storage must be exactly 3,136 bytes");

    // Reward schedule: timely=+256, late=+160, useless={-52, -140, -345, -614}[bw_tier]
    // Break-even accuracy floors: ~17% @ tier 0, ~35% @ tier 1, ~58% @ tier 2, ~71% @ tier 3
    static constexpr int32_t REWARD_TIMELY = 256;
    static constexpr int32_t REWARD_LATE = 160;
    static constexpr std::array<int32_t, NUM_TIERS> USELESS_COST = {52, 140, 345, 614};

    // Dynamic accuracy-driven per-access issue budgets by [eff_bw_tier]
    static constexpr std::array<uint8_t, NUM_TIERS> ELITE_BUDGET = {8, 6, 4, 2};
    static constexpr std::array<uint8_t, NUM_TIERS> STRONG_BUDGET = {6, 4, 2, 1};
    static constexpr std::array<uint8_t, NUM_TIERS> MODERATE_BUDGET = {3, 2, 1, 0};
    static constexpr std::array<uint8_t, NUM_TIERS> WEAK_BUDGET = {1, 0, 0, 0};

    struct EffectiveStats {
        double eff_prec = 0.25;
        double eff_late = 0.25;
        int16_t q_util = 0;
        uint16_t samples = 4;
        bool is_cold = true;
    };

    // Stack-allocated candidate representation inside UnifiedPool (zero hardware SRAM)
    struct Candidate {
        uint64_t pf_cl_addr = 0;
        uint8_t spec_id = 0;
        uint8_t bucket_id = 0;
        uint8_t priority = 128;
        uint8_t spec_mask = 0;
        bool fill_l2 = true;
        bool consensus = false;
        bool is_cold = false;
        bool is_extrapolated = false;
        int16_t q_util = 0;
        double eff_prec = 0.25;
        double eff_late = 0.25;
        uint16_t samples = 4;
        int32_t score = 0;
    };

    struct UnifiedPool {
        std::array<Candidate, MAX_POOL> items{};
        size_t count = 0;

        void clear() { count = 0; }

        void push(uint64_t pf_cl_addr, uint64_t trigger_cl, uint64_t page,
                  uint8_t spec_id, uint8_t bucket_id, bool fill_l2, uint8_t priority,
                  int16_t q_util, double eff_prec, double eff_late, uint16_t samples,
                  bool is_cold, bool is_extrapolated, bool count_for_consensus) {
            if (pf_cl_addr == 0 || pf_cl_addr == trigger_cl || (pf_cl_addr >> 6) != page) {
                return;
            }
            const uint8_t bit = count_for_consensus
                                    ? static_cast<uint8_t>(1u << (spec_id & 7u))
                                    : 0u;
            // Deduplicate and track cross-specialist consensus
            for (size_t i = 0; i < count; ++i) {
                auto& cur = items[i];
                if (cur.pf_cl_addr == pf_cl_addr) {
                    cur.spec_mask |= bit;
                    if (__builtin_popcount(static_cast<unsigned>(cur.spec_mask)) >= 2) {
                        cur.consensus = true;
                    }
                    cur.fill_l2 = cur.fill_l2 || fill_l2;
                    // Attribute to the stronger/higher-utility non-extrapolated specialist
                    const bool better =
                        (cur.is_extrapolated && !is_extrapolated) ||
                        (cur.is_extrapolated == is_extrapolated &&
                         (q_util > cur.q_util ||
                          (q_util == cur.q_util && priority > cur.priority)));
                    if (better) {
                        cur.spec_id = spec_id;
                        cur.bucket_id = bucket_id;
                        cur.priority = priority;
                        cur.q_util = q_util;
                        cur.eff_prec = eff_prec;
                        cur.eff_late = eff_late;
                        cur.samples = samples;
                        cur.is_cold = is_cold;
                        cur.is_extrapolated = is_extrapolated;
                    }
                    return;
                }
            }

            Candidate cand{};
            cand.pf_cl_addr = pf_cl_addr;
            cand.spec_id = spec_id;
            cand.bucket_id = bucket_id;
            cand.priority = priority;
            cand.spec_mask = bit;
            cand.fill_l2 = fill_l2;
            cand.consensus = false;
            cand.is_cold = is_cold;
            cand.is_extrapolated = is_extrapolated;
            cand.q_util = q_util;
            cand.eff_prec = eff_prec;
            cand.eff_late = eff_late;
            cand.samples = samples;

            if (count < MAX_POOL) {
                items[count++] = cand;
            } else {
                // Replace lowest-utility entry if new candidate is strictly stronger
                size_t worst = 0;
                int32_t worst_key = static_cast<int32_t>(items[0].q_util) +
                                    (items[0].consensus ? 64 : 0) +
                                    static_cast<int32_t>(items[0].priority >> 2);
                for (size_t i = 1; i < MAX_POOL; ++i) {
                    const int32_t k = static_cast<int32_t>(items[i].q_util) +
                                      (items[i].consensus ? 64 : 0) +
                                      static_cast<int32_t>(items[i].priority >> 2);
                    if (k < worst_key) {
                        worst_key = k;
                        worst = i;
                    }
                }
                const int32_t new_key =
                    static_cast<int32_t>(cand.q_util) + static_cast<int32_t>(cand.priority >> 2);
                if (new_key > worst_key) {
                    items[worst] = cand;
                }
            }
        }
    };

    struct PageSeqInfo {
        uint8_t seq_streak = 0;
        uint8_t fwd_seq_streak = 0;
        bool is_noisy = false;
    };

    void reset() {
        gov_ = BwGovernorState{};
        for (auto& set : page_filter_) {
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                set[w] = PageAccEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& s : util_) {
            for (auto& b : s) {
                for (auto& e : b) e = UtilityEntry{};
            }
        }
    }

    static uint64_t hash_page(uint64_t page) {
        page ^= page >> 17;
        page *= 0xbf58476d1ce4e5b9ULL;
        page ^= page >> 31;
        return page;
    }

    static uint32_t make_page_tag(uint64_t page) {
        uint32_t tag = static_cast<uint32_t>(page ^ (page >> 21));
        // Guarantee non-zero 11-bit subtag for compact 16-bit page_sig
        if ((tag & 0x7FFu) == 0u) tag |= 1u;
        return tag;
    }

    // Compact 16-bit signature for CreditTracker::RingEntry::pc_sig when is_zero_pc == true:
    // bits[4:0] = set index (0..31), bits[15:5] = non-zero 11-bit page_tag check.
    static uint16_t encode_page_sig(uint64_t page) {
        const uint32_t set_idx = static_cast<uint32_t>(hash_page(page) & (PAGE_SETS - 1u));
        const uint32_t tag11 = make_page_tag(page) & 0x7FFu;
        return static_cast<uint16_t>(set_idx | (tag11 << 5));
    }

    // 1. Effective 4-tier BW congestion classifier (with LimitBW queueing-inflation detector)
    uint8_t classify_bw_tier(uint8_t raw_bw_pressure, uint8_t dram_bw,
                             uint32_t avg_fill_lat, double mshr_occ) const {
        uint8_t tier = (raw_bw_pressure <= 3u) ? raw_bw_pressure : 3u;
        // Distinguish LimitBW queueing inflation from unloaded FullBW latency-bound streams:
        // when dram_bw >= 3 (tier >= 1) or latency spikes well above unloaded DRAM latency,
        // promote into tier 2 / tier 3 immediately.
        if (tier < 2u && avg_fill_lat >= 180u && mshr_occ >= 0.45 &&
            (tier >= 1u || dram_bw >= 3u || avg_fill_lat >= 230u)) {
            tier = 2u;
        }
        if (tier < 3u && avg_fill_lat >= 260u && mshr_occ >= 0.65 &&
            (tier >= 1u || dram_bw >= 3u || avg_fill_lat >= 300u)) {
            tier = 3u;
        }
        return tier;
    }

    void observe_fill_latency(uint32_t measured_lat, uint8_t raw_bw_pressure) {
        if (measured_lat < 8u || measured_lat > 2048u) return;
        if (raw_bw_pressure == 0u) {
            if (gov_.fill_lat_baseline == 64u) {
                gov_.fill_lat_baseline = std::clamp<uint32_t>(measured_lat, 32u, 256u);
            } else if (measured_lat < gov_.fill_lat_baseline) {
                gov_.fill_lat_baseline = (31u * gov_.fill_lat_baseline + measured_lat) >> 5;
            } else {
                gov_.fill_lat_baseline = (255u * gov_.fill_lat_baseline + measured_lat) >> 8;
            }
        }
    }

    // 2. Update per-page sequentiality tracker on demand access and return page info
    PageSeqInfo observe_page_access(uint64_t cl_addr) {
        ++gov_.lru_tick;
        const uint64_t page = cl_addr >> 6;
        const uint8_t off = static_cast<uint8_t>(cl_addr & 63u);
        const uint32_t set_idx = static_cast<uint32_t>(hash_page(page) & (PAGE_SETS - 1u));
        const uint32_t tag = make_page_tag(page);

        auto& set = page_filter_[set_idx];
        size_t hit_way = PAGE_WAYS;
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (set[w].valid() && set[w].page_tag == tag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way == PAGE_WAYS) {
            size_t vic = 0;
            uint8_t max_age = 0;
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                if (!set[w].valid()) {
                    vic = w;
                    break;
                }
                if (set[w].lru() >= max_age) {
                    max_age = set[w].lru();
                    vic = w;
                }
            }
            const uint8_t vic_lru = set[vic].lru();
            set[vic] = PageAccEntry{};
            set[vic].page_tag = tag;
            set[vic].set_last_off(off, false, true);
            set[vic].set_seq_streak(0u);
            set[vic].set_lru(vic_lru);
            touch_page_lru(set, vic);
            return PageSeqInfo{0u, 0u, false};
        }

        auto& e = set[hit_way];
        touch_page_lru(set, hit_way);

        const int diff = static_cast<int>(off) - static_cast<int>(e.offset());
        uint8_t streak = e.seq_streak();
        bool neg = e.dir_neg();
        if (diff == 1 || diff == 2) {
            streak = (!neg || streak == 0u) ? static_cast<uint8_t>(std::min<uint8_t>(15u, streak + 1u))
                                            : 1u;
            neg = false;
        } else if (diff == -1 || diff == -2) {
            streak = (neg || streak == 0u) ? static_cast<uint8_t>(std::min<uint8_t>(15u, streak + 1u))
                                           : 1u;
            neg = true;
        } else if (diff != 0) {
            streak = (std::abs(diff) <= 4) ? static_cast<uint8_t>(streak >> 1) : 0u;
        }
        e.set_last_off(off, neg, true);
        e.set_seq_streak(streak);

        const bool noisy = (e.issued >= 8u) &&
                           (static_cast<uint32_t>(e.useful) * 4u < static_cast<uint32_t>(e.issued));
        return PageSeqInfo{streak, static_cast<uint8_t>(neg ? 0u : streak), noisy};
    }

    bool is_page_noisy(uint64_t page) const {
        const uint32_t set_idx = static_cast<uint32_t>(hash_page(page) & (PAGE_SETS - 1u));
        const uint32_t tag = make_page_tag(page);
        const auto& set = page_filter_[set_idx];
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (set[w].valid() && set[w].page_tag == tag) {
                return (set[w].issued >= 8u) &&
                       (static_cast<uint32_t>(set[w].useful) * 4u <
                        static_cast<uint32_t>(set[w].issued));
            }
        }
        return false;
    }

    // 3. Closed-loop 4-tier utility, global rolling accuracy, and zero-PC page accuracy update
    void on_outcome(uint8_t spec_id, uint8_t bucket_id, uint8_t bw_tier,
                    bool useful, bool is_late, uint16_t page_sig, bool is_zero_pc) {
        if (spec_id < MAX_SPECS) {
            const uint8_t b = bucket_id & 7u;
            const uint8_t t = (bw_tier < NUM_TIERS) ? bw_tier : 3u;
            auto& e = util_[spec_id][b][t];

            if (e.total >= 512u) {
                e.useful = static_cast<uint16_t>((e.useful + 1u) >> 1);
                e.total = static_cast<uint16_t>(std::max<uint16_t>(2u, (e.total + 1u) >> 1));
                e.late = static_cast<uint16_t>(std::min<uint16_t>(e.useful, (e.late + 1u) >> 1));
            }
            ++e.total;
            if (useful) {
                ++e.useful;
                if (is_late) ++e.late;
            }

            const int32_t reward =
                useful ? (is_late ? REWARD_LATE : REWARD_TIMELY) : -USELESS_COST[t];
            const int32_t next_q = (15 * static_cast<int32_t>(e.q_util) + reward) / 16;
            e.q_util = static_cast<int16_t>(std::clamp<int32_t>(next_q, -1024, 1024));
        }

        // Update 256-outcome rolling global accuracy bitmap
        const uint32_t pos = gov_.global_head & 255u;
        const uint32_t word = pos >> 6;
        const uint32_t bit = pos & 63u;
        if (useful) {
            gov_.global_useful_bits[word] |= (uint64_t{1} << bit);
        } else {
            gov_.global_useful_bits[word] &= ~(uint64_t{1} << bit);
        }
        gov_.global_head = (gov_.global_head + 1u) & 255u;
        if (gov_.global_samples < 256u) ++gov_.global_samples;

        // Zero-PC per-page accuracy update (resolved outcomes only -> no false in-flight penalty)
        if (is_zero_pc && page_sig != 0u) {
            const uint32_t set_idx = static_cast<uint32_t>(page_sig & (PAGE_SETS - 1u));
            const uint32_t tag11 = static_cast<uint32_t>(page_sig >> 5);
            auto& set = page_filter_[set_idx];
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                auto& pe = set[w];
                if (pe.valid() && (pe.page_tag & 0x7FFu) == tag11) {
                    if (pe.issued >= 64u) {
                        pe.issued = static_cast<uint8_t>(pe.issued >> 1);
                        pe.useful = static_cast<uint8_t>(pe.useful >> 1);
                    }
                    ++pe.issued;
                    if (useful && pe.useful < 255u) ++pe.useful;
                    break;
                }
            }
        }
    }

    // 4. Query effective precision, lateness, and BW-tier-inherited utility
    EffectiveStats effective_prec_and_util(uint8_t spec_id, uint8_t bucket_id,
                                           uint8_t bw_tier) const {
        EffectiveStats res{};
        if (spec_id >= MAX_SPECS) return res;
        const uint8_t b = bucket_id & 7u;
        const uint8_t t = (bw_tier < NUM_TIERS) ? bw_tier : 3u;
        const auto& cur = util_[spec_id][b][t];

        if (cur.total >= 12u) {
            res.eff_prec = static_cast<double>(cur.useful) / static_cast<double>(cur.total);
            res.eff_late = static_cast<double>(cur.late) /
                           static_cast<double>(std::max<uint16_t>(4u, cur.useful));
            res.q_util = cur.q_util;
            res.samples = cur.total;
            res.is_cold = false;
            return res;
        }

        // BW-tier inheritance: search highest populated lower tier first, then nearest higher tier
        int donor_tier = -1;
        for (int lt = static_cast<int>(t) - 1; lt >= 0; --lt) {
            if (util_[spec_id][b][static_cast<size_t>(lt)].total >= 12u) {
                donor_tier = lt;
                break;
            }
        }
        if (donor_tier < 0) {
            for (int ht = static_cast<int>(t) + 1; ht < static_cast<int>(NUM_TIERS); ++ht) {
                if (util_[spec_id][b][static_cast<size_t>(ht)].total >= 12u) {
                    donor_tier = ht;
                    break;
                }
            }
        }

        if (donor_tier >= 0) {
            const auto& d = util_[spec_id][b][static_cast<size_t>(donor_tier)];
            const double p_lo = static_cast<double>(d.useful) / static_cast<double>(d.total);
            const double late_lo = static_cast<double>(d.late) /
                                   static_cast<double>(std::max<uint16_t>(4u, d.useful));
            const int32_t est_q = static_cast<int32_t>(
                p_lo * 230.0 - (1.0 - p_lo) * static_cast<double>(USELESS_COST[t]));
            // Smoothly blend inherited estimate with any early real samples in current tier
            const int32_t n_obs = std::max<int32_t>(0, static_cast<int32_t>(cur.total) - 4);
            const int32_t blended_q =
                (n_obs > 0) ? ((8 - n_obs) * est_q + n_obs * static_cast<int32_t>(cur.q_util)) / 8
                            : est_q;
            res.eff_prec = p_lo;
            res.eff_late = late_lo;
            res.q_util = static_cast<int16_t>(std::clamp<int32_t>(blended_q, -1024, 1024));
            res.samples = d.total;
            res.is_cold = false;
            return res;
        }

        // True cold start across all tiers (<12 total samples everywhere)
        const double raw_p = static_cast<double>(cur.useful) / static_cast<double>(cur.total);
        const double raw_l = static_cast<double>(cur.late) /
                             static_cast<double>(std::max<uint16_t>(4u, cur.useful));
        res.samples = cur.total;
        res.eff_late = raw_l;
        if (cur.total < 8u) {
            // Fewer than 4 real outcomes: give neutral warm-up prior unless already failing sharply
            const bool strong_spec = (spec_id == 1u) ||
                                     (spec_id == 2u && (b & 1u) != 0u) ||
                                     (spec_id == 3u);
            res.eff_prec = strong_spec ? 0.56 : 0.44;
            res.q_util = (cur.q_util < -24) ? cur.q_util : static_cast<int16_t>(strong_spec ? 16 : 8);
            res.is_cold = true;
        } else {
            // 4..7 real outcomes: trust empirical ratio + EWMA q_util
            res.eff_prec = raw_p;
            res.q_util = cur.q_util;
            res.is_cold = false;
        }
        return res;
    }

    double global_acc() const {
        if (gov_.global_samples == 0u) return 1.0;
        uint32_t pop = 0;
        for (uint64_t w : gov_.global_useful_bits) {
            pop += static_cast<uint32_t>(__builtin_popcountll(w));
        }
        return static_cast<double>(pop) / static_cast<double>(gov_.global_samples);
    }

    bool global_brake_active(uint8_t eff_bw_tier) const {
        return eff_bw_tier >= 2u && gov_.global_samples >= 64u && global_acc() < 0.62;
    }

    uint32_t next_probe_ctr() { return gov_.probe_ctr++; }

    static uint8_t degree_for_prec(double prec, bool consensus, uint8_t eff_bw_tier) {
        const uint8_t t = (eff_bw_tier < NUM_TIERS) ? eff_bw_tier : 3u;
        if (consensus || prec >= 0.88) return ELITE_BUDGET[t];
        if (prec >= 0.72) return STRONG_BUDGET[t];
        if (prec >= 0.52) return MODERATE_BUDGET[t];
        return WEAK_BUDGET[t];
    }

    // 5. Sort unified pool, compute dynamic degree budget & safety brake, and dispatch via callback
    template <typename IssueFn>
    uint8_t arbitrate_and_issue(UnifiedPool& pool, uint8_t eff_bw_tier,
                                bool is_zero_pc, bool pc_throttled, bool pc_noisy,
                                bool page_noisy, uint8_t cache_hit, uint8_t fwd_seq,
                                double mshr_occ, double mshr_fill_l2_cap,
                                IssueFn&& issue_fn) {
        if (pool.count == 0u) return 0u;

        const uint8_t t = (eff_bw_tier < NUM_TIERS) ? eff_bw_tier : 3u;
        const bool noisy_src = is_zero_pc ? page_noisy : pc_noisy;
        const bool throttled_src = is_zero_pc ? page_noisy : pc_throttled;
        const bool global_brake = global_brake_active(t);

        for (size_t i = 0; i < pool.count; ++i) {
            auto& c = pool.items[i];
            c.score = static_cast<int32_t>(c.q_util) +
                      (c.consensus ? 64 : 0) +
                      static_cast<int32_t>(c.priority >> 2);
        }

        std::sort(pool.items.begin(),
                  pool.items.begin() + static_cast<std::ptrdiff_t>(pool.count),
                  [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

        // Compute best verified accuracy across positive-utility candidates for total degree budget
        double best_prec = 0.0;
        bool top_consensus = false;
        bool top_is_cold = pool.items[0].is_cold;
        uint8_t top_spec = pool.items[0].spec_id;
        bool found_pos = false;
        for (size_t i = 0; i < pool.count; ++i) {
            const auto& c = pool.items[i];
            const int32_t eq = static_cast<int32_t>(c.q_util) + (c.consensus ? 64 : 0);
            if (eq >= 0) {
                const double cp = c.consensus ? std::max(c.eff_prec, 0.92) : c.eff_prec;
                if (!found_pos || cp > best_prec) {
                    best_prec = cp;
                    top_consensus = c.consensus;
                    top_is_cold = c.is_cold;
                    top_spec = c.spec_id;
                    found_pos = true;
                }
            }
        }
        if (!found_pos) {
            best_prec = pool.items[0].consensus ? std::max(pool.items[0].eff_prec, 0.92)
                                                : pool.items[0].eff_prec;
            top_consensus = pool.items[0].consensus;
        }
        uint8_t total_budget = degree_for_prec(best_prec, top_consensus, t);

        // Allow cold-start warming probe under saturated tier 3 so strong streams don't deadlock
        if (total_budget == 0u && top_is_cold && !noisy_src && !throttled_src &&
            (top_spec >= 1u || fwd_seq >= 2u)) {
            if ((next_probe_ctr() & 7u) == 0u) {
                total_budget = 1u;
            }
        }
        // Allow rare phase-change probe when budget is 0 at tier <= 2 for non-noisy sources
        if (total_budget == 0u && !noisy_src && !throttled_src && t <= 2u) {
            const uint32_t mask = (t == 2u) ? 31u : ((top_spec == 0u) ? 63u : 31u);
            if ((next_probe_ctr() & mask) == 0u) {
                total_budget = 1u;
            }
        }

        // Global LimitBW Safety Brake: cap non-elite degree to 1
        if (global_brake && !top_consensus && best_prec < 0.82 && total_budget > 1u) {
            total_budget = 1u;
        }
        // Throttled PC/page degree cap
        if (throttled_src && total_budget > 1u) {
            total_budget = 1u;
        } else if (noisy_src && !top_consensus && best_prec < 0.80) {
            const uint8_t noisy_cap = (t == 0u) ? 2u : 1u;
            if (total_budget > noisy_cap) total_budget = noisy_cap;
        }

        if (total_budget == 0u) return 0u;

        uint8_t issued = 0u;
        uint8_t non_elite_issued = 0u;
        for (size_t i = 0; i < pool.count && issued < total_budget; ++i) {
            const auto& c = pool.items[i];

            // Enforce per-candidate accuracy cap so weak lines don't ride on an elite trigger's budget
            const uint8_t cand_cap = degree_for_prec(c.eff_prec, c.consensus, t);
            const bool is_probe_slot = (issued == 0u && cand_cap == 0u);
            if (issued >= cand_cap && !is_probe_slot) {
                continue;
            }

            // 1. Throttled PC (<25% useful) or noisy zero-PC page (<25% useful)
            if (throttled_src) {
                if (t >= 2u) continue;
                const bool override_ok = c.consensus || (c.eff_prec >= 0.78 && c.q_util >= 64);
                if (!override_ok) continue;
            }

            // 2. Noisy non-zero PC (<50% useful)
            if (!is_zero_pc && pc_noisy) {
                if (t >= 2u) {
                    const bool ok = (c.consensus && c.eff_prec >= 0.72) ||
                                    (c.eff_prec >= 0.80 && c.q_util >= 64);
                    if (!ok) continue;
                } else if (t == 1u) {
                    if (!c.consensus && c.eff_prec < 0.55) continue;
                } else {
                    if (c.q_util < 0 && !c.consensus) continue;
                }
            }

            // 3. Global LimitBW Safety Brake per-candidate cap
            if (global_brake && !c.consensus && c.eff_prec < 0.82 && non_elite_issued >= 1u) {
                continue;
            }

            // 4. Q-utility admission gate + controlled FillLLC probing
            bool force_llc = false;
            const int32_t eff_q = static_cast<int32_t>(c.q_util) + (c.consensus ? 64 : 0);
            if (eff_q < 0) {
                if (noisy_src || throttled_src || issued > 0u) continue;
                if (c.spec_id == 0u) {
                    // s0_next_line: drop when q_util < 0, rare 1/64 FillLLC probe only at tier <= 1
                    if (t >= 2u) continue;
                    if (cache_hit != 0u && fwd_seq < 2u) continue;
                    if ((next_probe_ctr() & 63u) != 0u) continue;
                    force_llc = true;
                } else {
                    if (t >= 3u) continue;
                    if (t == 2u && (global_brake || c.eff_prec < 0.45)) continue;
                    const uint32_t mask = (t == 0u) ? 31u : 63u;
                    if ((next_probe_ctr() & mask) != 0u) continue;
                    force_llc = true;
                }
            } else if (is_probe_slot) {
                // cand_cap == 0 (e.g. moderate/weak at tier >= 1..3): only allow rare FillLLC probe
                if (noisy_src || throttled_src) continue;
                if (!c.is_cold) {
                    if (t >= 3u) continue;
                    if (t == 2u && (global_brake || c.eff_prec < 0.48)) continue;
                    const uint32_t mask = (c.spec_id == 0u) ? 63u : 31u;
                    if ((next_probe_ctr() & mask) != 0u) continue;
                }
                force_llc = true;
            }

            // 5. FillL2 vs FillLLC routing
            bool fill_l2 = c.fill_l2;
            // Cross-specialist consensus promotes FillLLC -> FillL2 when MSHRs allow
            if (c.consensus && !throttled_src && !force_llc && mshr_occ < mshr_fill_l2_cap &&
                (t < 3u || c.eff_prec >= 0.70)) {
                fill_l2 = true;
            }
            if (force_llc || mshr_occ >= mshr_fill_l2_cap || throttled_src) {
                fill_l2 = false;
            }
            if (noisy_src && !(c.consensus && c.eff_prec >= 0.85) && c.eff_prec < 0.75) {
                fill_l2 = false;
            }
            if (!c.consensus && !c.is_cold) {
                if (c.eff_prec < 0.50) fill_l2 = false;
                if (t >= 2u && c.eff_prec < 0.62) fill_l2 = false;
                if (t >= 3u && c.eff_prec < 0.72) fill_l2 = false;
            }
            if (global_brake && !c.consensus && c.eff_prec < 0.75) {
                fill_l2 = false;
            }

            if (issue_fn(c.pf_cl_addr, c.spec_id, c.bucket_id, fill_l2, c.consensus)) {
                ++issued;
                if (!c.consensus && c.eff_prec < 0.82) ++non_elite_issued;
                if (force_llc && (eff_q < 0 || is_probe_slot)) break;  // At most 1 probe per trigger
            }
        }
        return issued;
    }

private:
    static void touch_page_lru(std::array<PageAccEntry, PAGE_WAYS>& set, size_t hit_way) {
        const uint8_t old_age = set[hit_way].lru();
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (w == hit_way) {
                set[w].set_lru(0u);
            } else if (set[w].lru() < old_age) {
                set[w].set_lru(static_cast<uint8_t>(set[w].lru() + 1u));
            }
        }
    }

    // Member layout ordered by descending alignment -> zero padding (64 + 1024 + 2048 = 3,136 B)
    BwGovernorState gov_{};
    std::array<std::array<PageAccEntry, PAGE_WAYS>, PAGE_SETS> page_filter_{};
    std::array<std::array<std::array<UtilityEntry, NUM_TIERS>, MAX_BUCKETS>, MAX_SPECS> util_{};
};

static_assert(sizeof(UnifiedQArbiter) == UnifiedQArbiter::STORAGE_BYTES,
              "UnifiedQArbiter sizeof must match STORAGE_BYTES exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_Q_ARBITER_BW_HPP
