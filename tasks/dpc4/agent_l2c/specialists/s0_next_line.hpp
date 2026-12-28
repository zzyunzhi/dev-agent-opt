#pragma once

#include <cstdint>

#include "../types.hpp"

namespace agent_l2c_ns {

// Specialist 0 (Round-0 zero-shot baseline): simple next-line spatial prefetcher.
class NextLineSpecialist {
public:
    static constexpr const char* NAME = "next_line";
    static constexpr size_t STORAGE_BYTES = 16;  // trivial state

    void reset() {}
    void observe(const AccessEvent&) {}

    void propose(const AccessEvent& ev, uint8_t spec_id, ProposalList& out,
                 uint8_t lookahead_dist = 1, bool pc_gated = false) const {
        if (pc_gated) return;
        const uint8_t base_bucket = ev.cache_hit ? 0 : 1;
        const uint8_t deep_bucket = ev.cache_hit ? 2 : 3;

        uint8_t max_d = lookahead_dist;
        if (max_d == 1 && ev.dram_bw < 6) max_d = 2;
        if (max_d > 4) max_d = 4;

        // When timeliness scaling is active (lookahead_dist >= 2), prioritize farther
        // lookahead lines so tight degree caps still issue earlier ahead of demand.
        if (lookahead_dist >= 2) {
            for (uint8_t d = max_d; d >= 2; --d) {
                if (ev.page_offset + d >= 64) continue;
                const uint8_t prio = static_cast<uint8_t>(104 - (max_d - d) * 6);
                out.push(ev.cl_addr + d, spec_id, deep_bucket, true, prio);
            }
            if (ev.page_offset + 1 < 64) {
                out.push(ev.cl_addr + 1, spec_id, base_bucket, true, 86);
            }
        } else {
            // Stay within the same 4 KB page for next-line.
            if (ev.page_offset + 1 < 64) {
                out.push(ev.cl_addr + 1, spec_id, base_bucket, true, 100);
            }
            if (max_d >= 2 && ev.page_offset + 2 < 64) {
                out.push(ev.cl_addr + 2, spec_id, deep_bucket, true, 80);
            }
        }
    }
};

}  // namespace agent_l2c_ns
