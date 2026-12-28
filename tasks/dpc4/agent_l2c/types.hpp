#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l2c_ns {

static constexpr size_t DPC4_L2C_BUDGET_BYTES = 131072;  // Official DPC-4 L2C cap: 128 KB
static constexpr size_t MAX_PROPOSALS = 32;

struct AccessEvent {
    uint64_t addr = 0;         // byte address
    uint64_t cl_addr = 0;      // cache-line address (addr >> 6)
    uint64_t page = 0;         // 4 KB page number (addr >> 12)
    uint32_t page_offset = 0;  // 0..63 cache line offset within 4 KB page
    uint64_t ip = 0;           // load instruction pointer
    uint64_t cycle = 0;        // logical access counter / cycle proxy
    uint8_t cache_hit = 0;
    bool useful_prefetch = false;
    uint8_t dram_bw = 0;       // 0..15 from DPC-4 get_dram_bw()
    double mshr_occ = 0.0;     // 0.0..1.0 L2 MSHR occupancy ratio
    bool is_prefetch_trigger = false;
};

struct PrefetchProposal {
    uint64_t pf_cl_addr = 0;
    uint8_t specialist_id = 0;
    uint8_t bucket_id = 0;     // 0..7 discrete confidence/context bucket
    bool fill_l2 = true;       // true = fill L2, false = fill LLC only
    uint8_t priority = 128;    // higher = issue earlier
};

struct ProposalList {
    std::array<PrefetchProposal, MAX_PROPOSALS> items{};
    size_t count = 0;

    void clear() { count = 0; }

    bool push(uint64_t pf_cl_addr, uint8_t specialist_id, uint8_t bucket_id,
              bool fill_l2 = true, uint8_t priority = 128) {
        if (count >= MAX_PROPOSALS || pf_cl_addr == 0) return false;
        // Deduplicate against already proposed lines in this cycle
        for (size_t i = 0; i < count; ++i) {
            if (items[i].pf_cl_addr == pf_cl_addr) {
                if (priority > items[i].priority) {
                    items[i].priority = priority;
                    items[i].fill_l2 = items[i].fill_l2 || fill_l2;
                }
                return false;
            }
        }
        items[count++] = {pf_cl_addr, specialist_id, bucket_id, fill_l2, priority};
        return true;
    }

    // Deduplicate only within the same specialist_id so RL candidates compete fairly
    // in credit-ranked arbitration without modifying cross-specialist merging for s2/s3/s5/s6.
    bool push_distinct_spec(uint64_t pf_cl_addr, uint8_t specialist_id, uint8_t bucket_id,
                            bool fill_l2 = true, uint8_t priority = 128) {
        if (count >= MAX_PROPOSALS || pf_cl_addr == 0) return false;
        for (size_t i = 0; i < count; ++i) {
            if (items[i].pf_cl_addr == pf_cl_addr && items[i].specialist_id == specialist_id) {
                if (priority > items[i].priority) {
                    items[i].bucket_id = bucket_id;
                    items[i].priority = priority;
                    items[i].fill_l2 = items[i].fill_l2 || fill_l2;
                }
                return false;
            }
        }
        items[count++] = {pf_cl_addr, specialist_id, bucket_id, fill_l2, priority};
        return true;
    }
};

// Tunable scalar knobs (also exposed to the Evolutionary Baseline for fair comparison)
struct PolicyKnobs {
    uint32_t enable_mask = 0xFFFFFFFFu;
    uint8_t max_degree_low_bw = 4;
    uint8_t max_degree_mid_bw = 2;
    uint8_t max_degree_high_bw = 1;
    uint8_t high_bw_thresh = 12;     // DRAM BW level (0..15) considered high
    uint8_t mid_bw_thresh = 8;       // DRAM BW level (0..15) considered medium
    double min_prec_low_bw = 0.15;   // Minimum empirical precision to issue under low BW
    double min_prec_high_bw = 0.45;  // Minimum empirical precision to issue under high BW
    double mshr_fill_l2_cap = 0.88;  // Above this MSHR occupancy, demote borderline fills to LLC
};

}  // namespace agent_l2c_ns
