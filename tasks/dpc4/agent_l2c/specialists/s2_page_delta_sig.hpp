#ifndef AGENT_L2C_S2_PAGE_DELTA_SIG_HPP
#define AGENT_L2C_S2_PAGE_DELTA_SIG_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "../types.hpp"

namespace agent_l2c_ns {

// Spec ID = 2 in CreditTracker.
// Strictly intra-4KB-page bidirectional delta-signature prefetcher (32,768 bytes).
// Handles ip == 0 (zero-PC) accesses and complex alternating negative/positive multi-delta cycles
// using a 256x4 Page History Table (PHT) and a 4096-entry dual-candidate Delta Pattern Table (DPT)
// with multiplicative SPP-style path confidence.
class PageDeltaSigSpecialist {
public:
    static constexpr const char* NAME = "page_delta_sig";
    static constexpr uint8_t SPEC_ID = 2;
    static constexpr size_t PHT_SETS = 256;
    static constexpr size_t PHT_WAYS = 4;
    static constexpr size_t DPT_SIZE = 4096;  // Indexed by 12-bit delta path signature

    struct PhtEntry {
        uint64_t seen_mask = 0;   // 64-bit intra-4KB-page accessed line bitmask (valid iff != 0)
        uint32_t page_tag = 0;    // Upper physical page tag
        uint16_t sig_meta = 0;    // [11:0]=12-bit delta signature, [13:12]=LRU age (0..3), [15:14]=valid_deltas (0..3)
        uint8_t last_offset = 0;  // [5:0]=last cache-line offset in 4KB page (0..63)
        int8_t last_delta = 0;    // Most recent signed intra-page delta [-63, +63]

        uint16_t sig() const { return static_cast<uint16_t>(sig_meta & 0x0FFFu); }
        uint8_t lru() const { return static_cast<uint8_t>((sig_meta >> 12) & 0x03u); }
        uint8_t valid_deltas() const { return static_cast<uint8_t>((sig_meta >> 14) & 0x03u); }
        void set_sig(uint16_t s) { sig_meta = static_cast<uint16_t>((sig_meta & 0xF000u) | (s & 0x0FFFu)); }
        void set_lru(uint8_t l) { sig_meta = static_cast<uint16_t>((sig_meta & 0xCFFFu) | ((l & 0x03u) << 12)); }
        void set_valid_deltas(uint8_t v) { sig_meta = static_cast<uint16_t>((sig_meta & 0x3FFFu) | ((v & 0x03u) << 14)); }
    };
    static_assert(sizeof(PhtEntry) == 16, "PhtEntry must be 16 bytes");

    struct DptEntry {
        int8_t delta_a = 0;       // Primary predicted signed delta [-63, +63]
        int8_t delta_b = 0;       // Secondary predicted signed delta (for alternating/branching cycles)
        uint8_t conf_a_obs = 0;   // [3:0]=conf_a (0..15), [7:4]=total_obs (0..15)
        uint8_t conf_b_misc = 0;  // [3:0]=conf_b (0..15), [7:4]=reserved

        uint8_t conf_a() const { return static_cast<uint8_t>(conf_a_obs & 0x0Fu); }
        uint8_t total_obs() const { return static_cast<uint8_t>((conf_a_obs >> 4) & 0x0Fu); }
        uint8_t conf_b() const { return static_cast<uint8_t>(conf_b_misc & 0x0Fu); }
        void set_a(uint8_t ca, uint8_t tot) {
            conf_a_obs = static_cast<uint8_t>((ca & 0x0Fu) | ((tot & 0x0Fu) << 4));
        }
        void set_b(uint8_t cb) {
            conf_b_misc = static_cast<uint8_t>((conf_b_misc & 0xF0u) | (cb & 0x0Fu));
        }
    };
    static_assert(sizeof(DptEntry) == 4, "DptEntry must be 4 bytes");

    static constexpr size_t STORAGE_BYTES =
        PHT_SETS * PHT_WAYS * sizeof(PhtEntry) +  // 16,384 bytes
        DPT_SIZE * sizeof(DptEntry);              // 16,384 bytes
    static_assert(STORAGE_BYTES == 32768, "PageDeltaSigSpecialist must be exactly 32,768 bytes");

    PageDeltaSigSpecialist() { reset(); }

    void reset() {
        for (auto& set : pht_) {
            for (size_t w = 0; w < PHT_WAYS; ++w) {
                set[w] = PhtEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& d : dpt_) d = DptEntry{};
    }

    // O(1) PHT lookup/update, DPT training, and speculative strictly-intra-4KB-page proposal generation.
    template <typename CreditView>
    void operate(const AccessEvent& ev, uint8_t bw_pressure, bool bw_hi,
                 const CreditView& credit, ProposalList& out) {
        const uint64_t page = ev.cl_addr >> 6;
        const uint8_t offset = static_cast<uint8_t>(ev.cl_addr & 63u);
        const uint32_t set_idx = static_cast<uint32_t>(hash_page(page) & (PHT_SETS - 1u));
        const uint32_t tag = static_cast<uint32_t>(page ^ (page >> 21));

        auto& set = pht_[set_idx];
        size_t hit_way = PHT_WAYS;
        for (size_t w = 0; w < PHT_WAYS; ++w) {
            if (set[w].seen_mask != 0 && set[w].page_tag == tag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way == PHT_WAYS) {
            // Allocate empty way if present, otherwise true LRU way (lru == PHT_WAYS - 1).
            size_t vic = 0;
            uint8_t max_age = 0;
            for (size_t w = 0; w < PHT_WAYS; ++w) {
                if (set[w].seen_mask == 0) {
                    vic = w;
                    break;
                }
                if (set[w].lru() >= max_age) {
                    max_age = set[w].lru();
                    vic = w;
                }
            }
            const uint8_t vic_lru = set[vic].lru();
            set[vic] = PhtEntry{};
            set[vic].page_tag = tag;
            set[vic].seen_mask = (uint64_t{1} << offset);
            set[vic].last_offset = offset;
            set[vic].set_lru(vic_lru);
            touch_lru(set, vic);
            return;  // Need >= 1 observed intra-page delta before predicting
        }

        auto& ent = set[hit_way];
        touch_lru(set, hit_way);

        if (offset == ent.last_offset) {
            return;  // Repeated access to same cache line
        }

        const uint64_t off_bit = uint64_t{1} << offset;
        const bool was_seen = (ent.seen_mask & off_bit) != 0;
        if (ev.cache_hit == 0 && was_seen && __builtin_popcountll(ent.seen_mask) >= 4) {
            // Line was previously touched on this page and now missed in L2: a new pass
            // over this 4KB page has begun after L2 eviction. Reset page pass state without
            // training a spurious wraparound delta into DPT.
            ent.seen_mask = off_bit;
            ent.last_offset = offset;
            ent.last_delta = 0;
            ent.set_sig(0);
            ent.set_valid_deltas(0);
            return;
        }
        ent.seen_mask |= off_bit;

        const int8_t prev_delta = ent.last_delta;
        const int8_t delta =
            static_cast<int8_t>(static_cast<int>(offset) - static_cast<int>(ent.last_offset));
        const uint16_t prev_sig = ent.sig();
        const uint8_t prev_vdeltas = ent.valid_deltas();

        // Train DPT on previous signature -> observed intra-page delta
        if (prev_vdeltas >= 1u) {
            train_dpt(prev_sig, delta);
        }

        // Advance 12-bit 3-delta path signature and page state
        const uint16_t next_sig = fold_sig(prev_sig, delta);
        ent.set_sig(next_sig);
        ent.last_offset = offset;
        ent.last_delta = delta;
        if (prev_vdeltas < 3u) ent.set_valid_deltas(static_cast<uint8_t>(prev_vdeltas + 1u));

        const uint8_t min_obs = (bw_pressure >= 2u) ? 3u : 2u;

        // Select active signature: primary 3-delta path signature, with zero-cost suffix
        // fallback (2-delta -> 1-delta) when a transient noise access leaves next_sig cold.
        uint16_t active_sig = next_sig;
        uint32_t init_path_conf = 100u;
        if (dpt_[active_sig].delta_a == 0 || dpt_[active_sig].total_obs() < min_obs) {
            bool found_fallback = false;
            if (prev_delta != 0) {
                const uint16_t sig2 = fold_sig(fold_sig(0u, prev_delta), delta);
                if (sig2 != next_sig && dpt_[sig2].delta_a != 0 &&
                    dpt_[sig2].total_obs() >= 3u) {
                    active_sig = sig2;
                    init_path_conf = 82u;
                    found_fallback = true;
                }
            }
            if (!found_fallback) {
                const uint16_t sig1 = fold_sig(0u, delta);
                if (sig1 != next_sig && dpt_[sig1].delta_a != 0 &&
                    dpt_[sig1].total_obs() >= 4u) {
                    active_sig = sig1;
                    init_path_conf = 72u;
                    found_fallback = true;
                }
            }
            if (!found_fallback) return;
        }

        const auto& d0 = dpt_[active_sig];
        const bool is_zero_pc = (ev.ip == 0);
        const uint32_t step0_raw =
            (static_cast<uint32_t>(d0.conf_a()) * 100u) / static_cast<uint32_t>(d0.total_obs() + 1u);
        const uint32_t step0_prob = (init_path_conf * step0_raw) / 100u;
        const uint8_t base_bkt = make_bucket(is_zero_pc, d0.delta_a < 0, step0_prob >= 60u);
        const double base_prec = credit.precision(SPEC_ID, base_bkt, bw_hi);
        const double base_late = credit.late_rate(SPEC_ID, base_bkt, bw_hi);
        const uint16_t base_samples = credit.sample_count(SPEC_ID, base_bkt, bw_hi);

        // Suppress only after sufficient closed-loop observations (avoids LimitBW cold-start deadlock)
        if (base_samples >= 16u) {
            if (bw_pressure >= 3u && base_prec < 0.38) return;
            if (bw_pressure == 2u && base_prec < 0.28) return;
        }

        size_t max_depth = 3u;
        if (bw_pressure == 0u) {
            max_depth = (base_prec >= 0.55 && base_late >= 0.30) ? 6u : 4u;
        } else if (bw_pressure == 1u) {
            max_depth = (base_prec >= 0.55 && base_late >= 0.35) ? 4u : 3u;
        } else if (bw_pressure == 2u) {
            max_depth = (base_prec >= 0.65 && base_late >= 0.35) ? 3u : 2u;
        } else {
            max_depth = (base_prec >= 0.70 && base_late >= 0.45) ? 2u : 1u;
        }

        const uint32_t min_path_conf =
            (bw_pressure >= 3u) ? 62u :
            (bw_pressure == 2u) ? 52u :
            (bw_pressure == 1u) ? 35u : 28u;

        int cur_off = static_cast<int>(offset);
        uint16_t cur_sig = active_sig;
        uint32_t path_conf = init_path_conf;
        uint64_t emit_mask = ent.seen_mask;

        // Primary speculative Markov chain strictly within [0, 63]
        for (size_t step = 0; step < max_depth; ++step) {
            const auto& d = dpt_[cur_sig];
            if (d.delta_a == 0 || d.total_obs() < min_obs) break;

            // Optional secondary branch on step 0 for alternating/forking intra-page patterns
            if (step == 0 && init_path_conf == 100u && bw_pressure <= 2u && d.delta_b != 0) {
                const uint32_t b_prob = (static_cast<uint32_t>(d.conf_b()) * 100u) /
                                        static_cast<uint32_t>(d.total_obs() + 1u);
                const uint32_t min_b_prob =
                    (bw_pressure == 2u) ? 48u : (bw_pressure == 1u ? 38u : 32u);
                if (b_prob >= min_b_prob && (bw_pressure < 2u || d.total_obs() >= 4u)) {
                    const int b_off = cur_off + static_cast<int>(d.delta_b);
                    if (b_off >= 0 && b_off < 64 &&
                        ((emit_mask & (uint64_t{1} << b_off)) == 0)) {
                        const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(b_off);
                        if ((pf_cl >> 6) == page) {
                            const bool hi_b = (b_prob >= 60u);
                            const uint8_t bkt = make_bucket(is_zero_pc, d.delta_b < 0, hi_b);
                            const bool fill_l2 = (b_prob >= 52u);
                            const uint8_t prio = hi_b ? 156u : 132u;
                            out.push(pf_cl, SPEC_ID, bkt, fill_l2, prio);
                            emit_mask |= (uint64_t{1} << b_off);
                        }
                    }
                }
            }

            const uint32_t step_prob = (static_cast<uint32_t>(d.conf_a()) * 100u) /
                                       static_cast<uint32_t>(d.total_obs() + 1u);
            path_conf = (path_conf * step_prob) / 100u;
            if (path_conf < min_path_conf) break;

            const int next_off = cur_off + static_cast<int>(d.delta_a);
            if (next_off < 0 || next_off >= 64) break;  // STRICT 4KB physical page boundary

            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(next_off);
            if ((pf_cl >> 6) != page) break;

            if ((emit_mask & (uint64_t{1} << next_off)) == 0) {
                const bool hi_c = (path_conf >= 60u);
                const uint8_t bkt = make_bucket(is_zero_pc, d.delta_a < 0, hi_c);
                const bool fill_l2 = (path_conf >= 58u) || (step == 0 && path_conf >= 48u);
                uint8_t prio = static_cast<uint8_t>((hi_c ? 172u : 144u) - step * 8u);
                if (step == 1 && hi_c && bw_pressure >= 2u && base_prec >= 0.65 &&
                    base_late >= 0.35) {
                    prio = 176u;
                }
                out.push(pf_cl, SPEC_ID, bkt, fill_l2, prio);
                emit_mask |= (uint64_t{1} << next_off);
            }

            cur_off = next_off;
            cur_sig = fold_sig(cur_sig, d.delta_a);
        }
    }

private:
    static uint64_t hash_page(uint64_t page) {
        page ^= page >> 17;
        page *= 0xbf58476d1ce4e5b9ULL;
        page ^= page >> 31;
        return page;
    }

    // Bijective 12-bit 3-delta path signature over signed 7-bit intra-page deltas
    // (100% collision-free on all 3-delta tuples in ([-7, +7] \ {0})^3).
    static uint16_t fold_sig(uint16_t sig, int8_t delta) {
        const uint32_t enc = static_cast<uint32_t>(static_cast<uint8_t>(delta)) & 0x7Fu;
        return static_cast<uint16_t>(((static_cast<uint32_t>(sig) << 4) ^ enc) & 0x0FFFu);
    }

    static uint8_t make_bucket(bool zero_pc, bool neg_delta, bool high_conf) {
        return static_cast<uint8_t>((zero_pc ? 4u : 0u) | (neg_delta ? 2u : 0u) |
                                    (high_conf ? 1u : 0u));
    }

    static void touch_lru(std::array<PhtEntry, PHT_WAYS>& set, size_t hit_way) {
        const uint8_t old_age = set[hit_way].lru();
        for (size_t w = 0; w < PHT_WAYS; ++w) {
            if (w == hit_way) set[w].set_lru(0);
            else if (set[w].lru() < old_age) set[w].set_lru(static_cast<uint8_t>(set[w].lru() + 1u));
        }
    }

    void train_dpt(uint16_t sig, int8_t delta) {
        auto& d = dpt_[sig & (DPT_SIZE - 1u)];
        uint8_t ca = d.conf_a();
        uint8_t cb = d.conf_b();
        uint8_t tot = d.total_obs();

        if (tot >= 15u) {
            ca = static_cast<uint8_t>(ca >> 1);
            cb = static_cast<uint8_t>(cb >> 1);
            tot = static_cast<uint8_t>(tot >> 1);
        }
        ++tot;

        if (d.delta_a == delta) {
            if (ca < tot) ++ca;
        } else if (d.delta_b == delta) {
            if (cb < tot) ++cb;
            if (cb > ca) {
                std::swap(d.delta_a, d.delta_b);
                std::swap(ca, cb);
            }
        } else if (d.delta_a == 0) {
            d.delta_a = delta;
            ca = 1u;
        } else if (d.delta_b == 0 || cb == 0u) {
            d.delta_b = delta;
            cb = 1u;
        } else {
            --cb;
            if (cb == 0u) {
                d.delta_b = delta;
                cb = 1u;
            }
        }

        d.set_a(ca, tot);
        d.set_b(cb);
    }

    std::array<std::array<PhtEntry, PHT_WAYS>, PHT_SETS> pht_{};
    std::array<DptEntry, DPT_SIZE> dpt_{};
};

static_assert(sizeof(PageDeltaSigSpecialist) == PageDeltaSigSpecialist::STORAGE_BYTES,
              "PageDeltaSigSpecialist storage accounting must match exact sizeof");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S2_PAGE_DELTA_SIG_HPP
