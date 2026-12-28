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

    void propose(const AccessEvent& ev, uint8_t spec_id, ProposalList& out) const {
        // Stay within the same 4 KB page for next-line.
        if (ev.page_offset + 1 < 64) {
            out.push(ev.cl_addr + 1, spec_id, ev.cache_hit ? 0 : 1, true, 100);
        }
        if (ev.dram_bw < 6 && ev.page_offset + 2 < 64) {
            out.push(ev.cl_addr + 2, spec_id, 2, true, 80);
        }
    }
};

}  // namespace agent_l2c_ns
