#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "../types.hpp"

namespace agent_l2c_ns {

// Specialist 1 (Round-0 zero-shot baseline): simple 256x4 IP-stride prefetcher (~12 KB).
class IpStrideSpecialist {
public:
    static constexpr const char* NAME = "ip_stride";
    static constexpr size_t SETS = 256;
    static constexpr size_t WAYS = 4;

    struct Entry {
        uint32_t tag = 0;       // 4B
        uint64_t last_cl = 0;   // 6B hardware (8B struct)
        int16_t stride = 0;     // 2B
        uint8_t conf = 0;       // 1B (0..7)
        uint8_t lru = 0;        // 1B
    };

    // Exact hardware bit-accounting: 256*4 * 12 bytes = 12,288 bytes (~12 KB)
    static constexpr size_t STORAGE_BYTES = SETS * WAYS * 12;

    void reset() {
        for (auto& set : table_) {
            for (auto& e : set) e = Entry{};
        }
    }

    void observe(const AccessEvent& ev) {
        const size_t set_idx = (ev.ip >> 2) & (SETS - 1);
        const uint32_t tag = static_cast<uint32_t>((ev.ip >> 10) & 0xFFFFu);
        auto& set = table_[set_idx];

        size_t hit_way = WAYS;
        for (size_t w = 0; w < WAYS; ++w) {
            if (set[w].tag == tag && set[w].last_cl != 0) {
                hit_way = w;
                break;
            }
        }

        if (hit_way < WAYS) {
            auto& e = set[hit_way];
            const int64_t diff = static_cast<int64_t>(ev.cl_addr) - static_cast<int64_t>(e.last_cl);
            if (diff != 0 && diff >= -2048 && diff <= 2048) {
                const int16_t d16 = static_cast<int16_t>(diff);
                if (d16 == e.stride) {
                    if (e.conf < 7) ++e.conf;
                } else {
                    e.stride = d16;
                    e.conf = 1;
                }
            }
            e.last_cl = ev.cl_addr;
            touch_lru(set, hit_way);
        } else {
            size_t vic = 0;
            for (size_t w = 1; w < WAYS; ++w) {
                if (set[w].lru > set[vic].lru) vic = w;
            }
            set[vic] = Entry{tag, ev.cl_addr, 0, 0, 0};
            touch_lru(set, vic);
        }
    }

    bool lookup(uint64_t ip, uint8_t min_conf, int16_t& out_stride, uint8_t& out_conf) const {
        const size_t set_idx = (ip >> 2) & (SETS - 1);
        const uint32_t tag = static_cast<uint32_t>((ip >> 10) & 0xFFFFu);
        const auto& set = table_[set_idx];
        for (size_t w = 0; w < WAYS; ++w) {
            const auto& e = set[w];
            if (e.tag == tag && e.stride != 0 && e.conf >= min_conf) {
                out_stride = e.stride;
                out_conf = e.conf;
                return true;
            }
        }
        return false;
    }

    void propose(const AccessEvent& ev, uint8_t spec_id, ProposalList& out,
                 uint8_t min_conf = 2, uint8_t lookahead_b1 = 1,
                 uint8_t lookahead_b2 = 1, uint8_t bw_pressure = 0) const {
        const size_t set_idx = (ev.ip >> 2) & (SETS - 1);
        const uint32_t tag = static_cast<uint32_t>((ev.ip >> 10) & 0xFFFFu);
        const auto& set = table_[set_idx];

        for (size_t w = 0; w < WAYS; ++w) {
            const auto& e = set[w];
            if (e.tag == tag && e.stride != 0 && e.conf >= min_conf) {
                const bool hi_conf = (e.conf >= 5);
                const uint8_t bucket = hi_conf ? 2 : 1;
                const uint8_t la = hi_conf ? lookahead_b2 : lookahead_b1;
                uint8_t max_d = (hi_conf && bw_pressure <= 1 && ev.dram_bw < 10) ? 3 : 2;
                if (la >= 2) {
                    if (bw_pressure == 0) {
                        // Scale lookahead reach up to 4 (med conf) / 8 (hi conf) on unloaded FullBW
                        max_d = static_cast<uint8_t>(hi_conf ? std::min<uint8_t>(8, static_cast<uint8_t>(la * 2u))
                                                             : std::min<uint8_t>(4, la + 1));
                    } else if (bw_pressure == 1) {
                        max_d = static_cast<uint8_t>(hi_conf ? std::min<uint8_t>(6, la + 2)
                                                             : std::min<uint8_t>(4, la + 1));
                    } else {
                        // LimitBW congestion guard: cap lookahead strictly at 2
                        max_d = 2;
                    }
                } else if (bw_pressure >= 3) {
                    max_d = hi_conf ? 2 : 1;
                }

                // When timeliness scaling is active (la >= 2), prioritize the leading edge
                // (addr + stride * max_d) so even small degree caps hide memory latency.
                if (la >= 2) {
                    for (uint8_t d = max_d; d >= 1; --d) {
                        const int64_t target =
                            static_cast<int64_t>(ev.cl_addr) + static_cast<int64_t>(e.stride) * d;
                        if (target <= 0) continue;
                        const uint64_t tgt_cl = static_cast<uint64_t>(target);
                        if ((tgt_cl >> 6) != ev.page) continue;
                        const uint8_t prio = static_cast<uint8_t>(184 - (max_d - d) * 8);
                        out.push(tgt_cl, spec_id, bucket, true, prio);
                    }
                } else {
                    for (uint8_t d = 1; d <= max_d; ++d) {
                        const int64_t target =
                            static_cast<int64_t>(ev.cl_addr) + static_cast<int64_t>(e.stride) * d;
                        if (target <= 0) break;
                        const uint64_t tgt_cl = static_cast<uint64_t>(target);
                        // Stay within same 4 KB page for L2 physical safety
                        if ((tgt_cl >> 6) != ev.page) break;
                        out.push(tgt_cl, spec_id, bucket, true, static_cast<uint8_t>(180 - d * 10));
                    }
                }
                return;
            }
        }
    }

private:
    static void touch_lru(std::array<Entry, WAYS>& set, size_t hit_way) {
        const uint8_t old = set[hit_way].lru;
        for (size_t w = 0; w < WAYS; ++w) {
            if (w == hit_way) set[w].lru = 0;
            else if (set[w].lru <= old && set[w].lru < 255) ++set[w].lru;
        }
    }

    std::array<std::array<Entry, WAYS>, SETS> table_{};
};

}  // namespace agent_l2c_ns
