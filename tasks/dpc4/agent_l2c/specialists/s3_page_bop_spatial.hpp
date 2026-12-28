#ifndef AGENT_L2C_S3_PAGE_BOP_SPATIAL_HPP
#define AGENT_L2C_S3_PAGE_BOP_SPATIAL_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l2c_ns {

// Spec ID = 3 in CreditTracker.
// Combines:
//  (1) Intra-4KB-Page Bidirectional Best-Offset (BOP) learner (24 offsets in [-24, +24])
//  (2) O(1) Bitwise-Parallel 2-bit-Confidence Regional Spatial Footprint Table (SPHT)
class PageBopSpatialSpecialist {
public:
    static constexpr const char* NAME = "page_bop_spatial";
    static constexpr uint8_t SPEC_ID = 3;
    static constexpr size_t NUM_OFFSETS = 24;
    static constexpr size_t RR_SIZE = 256;
    static constexpr size_t APAT_SETS = 128;
    static constexpr size_t APAT_WAYS = 2;
    static constexpr size_t SPHT_SETS = 512;
    static constexpr size_t SPHT_WAYS = 2;

    static constexpr std::array<int8_t, NUM_OFFSETS> OFFSETS = {
        1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6,
        8, -8, 10, -10, 12, -12, 16, -16, 20, -20, 24, -24
    };

    struct BopState {
        std::array<uint16_t, NUM_OFFSETS> scores{};  // 48 bytes
        uint8_t test_idx = 0;
        uint8_t round_cnt = 0;
        int8_t best_offset_1 = 0;
        int8_t best_offset_2 = 0;
        uint8_t best_score_1 = 0;
        uint8_t best_score_2 = 0;
        uint16_t epoch = 1;
        std::array<uint8_t, 8> pad{};
    };
    static_assert(sizeof(BopState) == 64, "BopState must be 64 bytes");

    struct ApatEntry {
        uint64_t footprint_mask = 0;  // 64-bit intra-page accessed line mask
        uint32_t page_tag = 0;
        uint16_t trigger_sig = 0;     // Indexed signature into SPHT
        uint8_t trigger_off = 0;      // [5:0]=trigger offset, [7]=valid
        uint8_t access_cnt_lru = 0;   // [5:0]=unique_line_cnt, [7]=way_lru
    };
    static_assert(sizeof(ApatEntry) == 16, "ApatEntry must be 16 bytes");

    // 2-bit saturating confidence per cache line [0..63] via parallel bitplanes (conf_bit1, conf_bit0)
    // Lossless SoA compaction: splits 24B SphtEntry into 16B SphtBits + 4B SphtMeta (saves 4,096 B).
    struct SphtBits {
        uint64_t conf_bit0 = 0;
        uint64_t conf_bit1 = 0;
    };
    static_assert(sizeof(SphtBits) == 16, "SphtBits must be 16 bytes");

    struct SphtMeta {
        uint16_t sig_tag = 0;
        uint8_t commits = 0;
        uint8_t lru = 0;
    };
    static_assert(sizeof(SphtMeta) == 4, "SphtMeta must be 4 bytes");

    static constexpr size_t STORAGE_BYTES =
        APAT_SETS * APAT_WAYS * sizeof(ApatEntry) +    //  4,096 bytes
        SPHT_SETS * SPHT_WAYS * sizeof(SphtBits) +     // 16,384 bytes
        RR_SIZE * sizeof(uint32_t) +                   //  1,024 bytes
        sizeof(BopState) +                             //     64 bytes
        SPHT_SETS * SPHT_WAYS * sizeof(SphtMeta) +     //  4,096 bytes
        RR_SIZE * sizeof(uint8_t);                     //    256 bytes
    static_assert(STORAGE_BYTES == 25920, "PageBopSpatialSpecialist must be exactly 25,920 bytes");

    struct Candidate {
        uint64_t pf_cl_addr = 0;
        uint8_t bucket_id = 0;
        bool fill_l2 = true;
    };

    void reset() {
        for (auto& s : apat_)
            for (auto& e : s) e = ApatEntry{};
        for (auto& s : spht_bits_)
            for (auto& e : s) e = SphtBits{};
        rr_tags_.fill(0);
        bop_ = BopState{};
        bop_.epoch = 1;
        for (auto& s : spht_meta_)
            for (auto& e : s) e = SphtMeta{};
        rr_off_valid_.fill(0);
    }

    template <size_t MAX_CANDS>
    size_t operate(uint64_t cl_addr, uint64_t ip, bool bw_hi,
                   double bucket_prec,
                   std::array<Candidate, MAX_CANDS>& out) {
        const uint64_t page = cl_addr >> 6;
        const uint8_t offset = static_cast<uint8_t>(cl_addr & 63u);
        const uint32_t page_tag = static_cast<uint32_t>(page ^ (page >> 21));

        // 1. Update Intra-Page Best-Offset Learner (O(1): 1 offset test per access)
        step_bop(page, page_tag, offset);

        // 2. Update APAT and check for SPHT spatial trigger on new page
        uint64_t current_mask = 0;
        bool new_page_trigger = false;
        const uint16_t sig = compute_spatial_sig(ip, offset);
        update_apat(page, page_tag, offset, sig, current_mask, new_page_trigger);

        size_t count = 0;
        const bool is_zero_pc = (ip == 0);

        // 3. Emit SPHT spatial footprint prefetches on new page trigger
        if (new_page_trigger && (!bw_hi || bucket_prec >= 0.35)) {
            uint8_t sp_commits = 0;
            const SphtBits* sp = lookup_spht(sig, sp_commits);
            if (sp != nullptr && sp_commits >= 2u) {
                // Counter == 3 (conf_bit1 & conf_bit0) prioritized first;
                // Counter == 2 (conf_bit1 & ~conf_bit0) also eligible under FullBW.
                uint64_t hi_mask = (sp->conf_bit1 & sp->conf_bit0) & ~current_mask;
                uint64_t med_mask = bw_hi ? 0ULL : ((sp->conf_bit1 & ~sp->conf_bit0) & ~current_mask);
                const size_t sp_cap = bw_hi ? 3u : 6u;
                size_t emitted = 0;
                const uint8_t bkt = static_cast<uint8_t>((is_zero_pc ? 4u : 0u) | 2u | (bw_hi ? 1u : 0u));

                // Emit highest-confidence lines nearest to trigger offset first (O(sp_cap))
                while (hi_mask != 0 && emitted < sp_cap && count < MAX_CANDS) {
                    const uint8_t bit = pop_nearest_bit(hi_mask, offset);
                    const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(bit);
                    if (pf_cl != 0 && (pf_cl >> 6) == page) {  // STRICT 4KB physical page check
                        out[count++] = Candidate{pf_cl, bkt, true};
                        ++emitted;
                    }
                }
                while (med_mask != 0 && emitted < sp_cap && count < MAX_CANDS) {
                    const uint8_t bit = pop_nearest_bit(med_mask, offset);
                    const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(bit);
                    if (pf_cl != 0 && (pf_cl >> 6) == page) {  // STRICT 4KB physical page check
                        out[count++] = Candidate{pf_cl, bkt, false};
                        ++emitted;
                    }
                }
            }
        }

        // 4. Emit Intra-Page BOP predictions (top-1, and top-2 when FullBW & strong)
        const uint8_t bop_thresh = bw_hi ? 12u : 6u;
        if (bop_.best_offset_1 != 0 && bop_.best_score_1 >= bop_thresh && count < MAX_CANDS) {
            const int pf_off = static_cast<int>(offset) + static_cast<int>(bop_.best_offset_1);
            if (pf_off >= 0 && pf_off < 64 && ((current_mask & (1ULL << pf_off)) == 0)) {
                const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
                if (pf_cl != 0 && (pf_cl >> 6) == page) {
                    const uint8_t bkt = static_cast<uint8_t>((is_zero_pc ? 4u : 0u) | (bop_.best_offset_1 < 0 ? 1u : 0u));
                    out[count++] = Candidate{pf_cl, bkt, true};
                }
            }
        }
        if (!bw_hi && bop_.best_offset_2 != 0 && bop_.best_score_2 >= 12u && count < MAX_CANDS) {
            const int pf_off = static_cast<int>(offset) + static_cast<int>(bop_.best_offset_2);
            if (pf_off >= 0 && pf_off < 64 && ((current_mask & (1ULL << pf_off)) == 0)) {
                const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
                if (pf_cl != 0 && (pf_cl >> 6) == page) {
                    const uint8_t bkt = static_cast<uint8_t>((is_zero_pc ? 4u : 0u) | (bop_.best_offset_2 < 0 ? 1u : 0u));
                    out[count++] = Candidate{pf_cl, bkt, bucket_prec >= 0.45};
                }
            }
        }

        return count;
    }

private:
    static uint64_t hash_val(uint64_t v) {
        v ^= v >> 17;
        v *= 0x94d049bb133111ebULL;
        v ^= v >> 31;
        return v;
    }

    static uint8_t pop_nearest_bit(uint64_t& mask, uint8_t offset) {
        const uint64_t fwd = mask & (~0ULL << offset);
        const uint64_t bwd = mask & ((1ULL << offset) - 1ULL);
        uint8_t bit = 0;
        if (fwd != 0 && bwd != 0) {
            const uint8_t fbit = static_cast<uint8_t>(__builtin_ctzll(fwd));
            const uint8_t bbit = static_cast<uint8_t>(63 - __builtin_clzll(bwd));
            bit = ((fbit - offset) <= (offset - bbit)) ? fbit : bbit;
        } else if (fwd != 0) {
            bit = static_cast<uint8_t>(__builtin_ctzll(fwd));
        } else {
            bit = static_cast<uint8_t>(63 - __builtin_clzll(bwd));
        }
        mask &= ~(1ULL << bit);
        return bit;
    }

    static uint16_t compute_spatial_sig(uint64_t ip, uint8_t offset) {
        if (ip == 0) {
            // Anonymous zero-PC stream: ip_bits==0 reserved exclusively for ip==0
            return static_cast<uint16_t>(offset & 0x3Fu);
        }
        const uint64_t h = hash_val(ip);
        uint32_t ip_bits = static_cast<uint32_t>(h & 0x3FFu);
        if (ip_bits == 0u) ip_bits = 1u;
        return static_cast<uint16_t>((ip_bits << 6) | (static_cast<uint32_t>(offset) & 0x3Fu));
    }

    void step_bop(uint64_t page, uint32_t page_tag, uint8_t offset) {
        // Test whether (page, offset - cand_off) was recently requested within SAME 4KB page
        const int8_t cand_off = OFFSETS[bop_.test_idx];
        const int test_off = static_cast<int>(offset) - static_cast<int>(cand_off);
        if (test_off >= 0 && test_off < 64) {
            const uint32_t rr_idx = static_cast<uint32_t>((hash_val(page) ^ static_cast<uint64_t>(test_off)) & (RR_SIZE - 1u));
            const uint8_t ov = rr_off_valid_[rr_idx];
            if ((ov & 0x80u) != 0u && rr_tags_[rr_idx] == page_tag &&
                static_cast<uint8_t>(ov & 0x3Fu) == static_cast<uint8_t>(test_off)) {
                if (bop_.scores[bop_.test_idx] < 31u) {
                    ++bop_.scores[bop_.test_idx];
                }
            }
        }

        // Insert current (page, offset) into RR
        const uint32_t cur_rr_idx = static_cast<uint32_t>((hash_val(page) ^ static_cast<uint64_t>(offset)) & (RR_SIZE - 1u));
        rr_tags_[cur_rr_idx] = page_tag;
        rr_off_valid_[cur_rr_idx] = static_cast<uint8_t>(0x80u | (offset & 0x3Fu));

        ++bop_.test_idx;
        if (bop_.test_idx >= NUM_OFFSETS) {
            bop_.test_idx = 0;
            ++bop_.round_cnt;
            bool score_saturated = false;
            for (uint16_t s : bop_.scores) {
                if (s >= 31u) { score_saturated = true; break; }
            }
            if (bop_.round_cnt >= 64u || score_saturated) {
                // Elect top-1 and top-2 intra-page offsets
                uint8_t b1 = 0, b2 = 0;
                int8_t o1 = 0, o2 = 0;
                for (size_t i = 0; i < NUM_OFFSETS; ++i) {
                    const uint8_t sc = static_cast<uint8_t>(bop_.scores[i]);
                    if (sc > b1) {
                        b2 = b1; o2 = o1;
                        b1 = sc; o1 = OFFSETS[i];
                    } else if (sc > b2) {
                        b2 = sc; o2 = OFFSETS[i];
                    }
                    bop_.scores[i] = 0;
                }
                bop_.best_offset_1 = o1;
                bop_.best_score_1 = b1;
                bop_.best_offset_2 = o2;
                bop_.best_score_2 = b2;
                bop_.round_cnt = 0;
                ++bop_.epoch;
            }
        }
    }

    void update_apat(uint64_t page, uint32_t page_tag, uint8_t offset, uint16_t sig,
                     uint64_t& out_mask, bool& out_new_trigger) {
        const uint32_t set_idx = static_cast<uint32_t>(hash_val(page) & (APAT_SETS - 1u));
        auto& set = apat_[set_idx];
        for (size_t w = 0; w < APAT_WAYS; ++w) {
            if ((set[w].trigger_off & 0x80u) && set[w].page_tag == page_tag) {
                const uint64_t bit = (1ULL << offset);
                const bool is_new_line = (set[w].footprint_mask & bit) == 0ULL;
                set[w].footprint_mask |= bit;
                if (is_new_line) {
                    const uint8_t cnt = static_cast<uint8_t>(set[w].access_cnt_lru & 0x3Fu);
                    if (cnt < 63u) {
                        set[w].access_cnt_lru = static_cast<uint8_t>((set[w].access_cnt_lru & 0xC0u) | (cnt + 1u));
                    }
                }
                set[w].access_cnt_lru &= 0x7Fu;  // MRU = 0
                set[1u - w].access_cnt_lru |= 0x80u;
                out_mask = set[w].footprint_mask;
                out_new_trigger = false;
                return;
            }
        }

        // Evict LRU way and commit its learned spatial footprint into SPHT
        const size_t vic = ((set[0].trigger_off & 0x80u) == 0) ? 0u
                         : (((set[1].trigger_off & 0x80u) == 0) ? 1u
                         : ((set[0].access_cnt_lru & 0x80u) ? 0u : 1u));
        if ((set[vic].trigger_off & 0x80u) && (set[vic].access_cnt_lru & 0x3Fu) >= 2u) {
            commit_spht(set[vic].trigger_sig, set[vic].footprint_mask);
        }

        set[vic].footprint_mask = (1ULL << offset);
        set[vic].page_tag = page_tag;
        set[vic].trigger_sig = sig;
        set[vic].trigger_off = static_cast<uint8_t>(0x80u | (offset & 0x3Fu));
        set[vic].access_cnt_lru = 1u;
        set[1u - vic].access_cnt_lru |= 0x80u;

        out_mask = set[vic].footprint_mask;
        out_new_trigger = true;
    }

    const SphtBits* lookup_spht(uint16_t sig, uint8_t& out_commits) const {
        const uint32_t set_idx = static_cast<uint32_t>(hash_val(sig) & (SPHT_SETS - 1u));
        const auto& mset = spht_meta_[set_idx];
        for (size_t w = 0; w < SPHT_WAYS; ++w) {
            if (mset[w].commits > 0 && mset[w].sig_tag == sig) {
                out_commits = mset[w].commits;
                return &spht_bits_[set_idx][w];
            }
        }
        out_commits = 0;
        return nullptr;
    }

    void commit_spht(uint16_t sig, uint64_t mask) {
        const uint32_t set_idx = static_cast<uint32_t>(hash_val(sig) & (SPHT_SETS - 1u));
        auto& mset = spht_meta_[set_idx];
        auto& bset = spht_bits_[set_idx];
        size_t target = SPHT_WAYS;
        for (size_t w = 0; w < SPHT_WAYS; ++w) {
            if (mset[w].commits > 0 && mset[w].sig_tag == sig) { target = w; break; }
        }
        if (target == SPHT_WAYS) {
            target = (mset[0].commits == 0) ? 0u : ((mset[1].commits == 0) ? 1u : (mset[0].lru ? 0u : 1u));
            mset[target] = SphtMeta{};
            mset[target].sig_tag = sig;
            mset[target].commits = 1;
            bset[target].conf_bit1 = mask;  // Initialize observed bits to confidence 2
            bset[target].conf_bit0 = 0;
        } else {
            // O(1) bitwise parallel 2-bit saturating counter update across all 64 cache lines
            uint64_t b0 = bset[target].conf_bit0;
            uint64_t b1 = bset[target].conf_bit1;
            const uint64_t inc = mask & ~(b1 & b0);
            b1 ^= (inc & b0);
            b0 ^= inc;
            const uint64_t dec = (~mask) & (b1 | b0);
            b1 ^= (dec & ~b0);
            b0 ^= dec;
            bset[target].conf_bit0 = b0;
            bset[target].conf_bit1 = b1;
            if (mset[target].commits < 255u) ++mset[target].commits;
        }
        mset[target].lru = 0;
        mset[1u - target].lru = 1;
    }

    // Ordered by descending alignment (8, 4, 2, 1) -> zero compiler padding (exact 25,920 B)
    std::array<std::array<ApatEntry, APAT_WAYS>, APAT_SETS> apat_{};     //  4,096 B
    std::array<std::array<SphtBits, SPHT_WAYS>, SPHT_SETS> spht_bits_{}; // 16,384 B
    std::array<uint32_t, RR_SIZE> rr_tags_{};                            //  1,024 B
    BopState bop_{};                                                     //     64 B
    std::array<std::array<SphtMeta, SPHT_WAYS>, SPHT_SETS> spht_meta_{}; //  4,096 B
    std::array<uint8_t, RR_SIZE> rr_off_valid_{};                        //    256 B
};

static_assert(sizeof(PageBopSpatialSpecialist) == 25920,
              "PageBopSpatialSpecialist must be exactly 25,920 bytes");
static_assert(sizeof(PageBopSpatialSpecialist) == PageBopSpatialSpecialist::STORAGE_BYTES,
              "PageBopSpatialSpecialist actual size must match STORAGE_BYTES");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S3_PAGE_BOP_SPATIAL_HPP
