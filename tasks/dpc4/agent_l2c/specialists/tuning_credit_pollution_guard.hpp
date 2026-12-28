#ifndef AGENT_L2C_TUNING_CREDIT_POLLUTION_GUARD_HPP
#define AGENT_L2C_TUNING_CREDIT_POLLUTION_GUARD_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "tuning_bw_timeliness.hpp"

namespace agent_l2c_ns {

// Universal per-PC and zero-PC-page pollution & cross-page pointer-chasing guard (2,624 bytes).
// Tracks ALL specialists (s0..s7) uniformly using a single 16-bit signature compatible with
// CreditTracker::RingEntry and PcThrottleFilter.
class ContextPollutionGuard {
public:
    static constexpr const char* NAME = "tuning_credit_pollution_guard";
    static constexpr size_t PC_SETS = 64;
    static constexpr size_t PC_WAYS = 4;
    static constexpr size_t PC_TABLE_SIZE = PC_SETS * PC_WAYS;  // 256
    static constexpr size_t PAGE_TABLE_SIZE = 128;

    enum class GuardLevel : uint8_t {
        Allow = 0,
        DemoteLLC = 1,
        HardSuppress = 2,
    };

    struct ContextToken {
        uint16_t ctx_sig = 0;
        uint8_t way = 0;
        bool is_zero_pc = false;
    };

    struct PcCtxEntry {
        uint16_t pc_tag = 0;         // 2B: [5:0]=tag6 matching PcThrottleFilter::encode_pc_sig>>10 (non-zero if valid)
        uint16_t last_page_sig = 0;  // 2B: hashed 4KB physical page signature
        uint8_t pf_useful = 0;       // 1B: useful prefetches across ALL specialists
        uint8_t pf_total = 0;        // 1B: total resolved prefetches across ALL specialists
        uint8_t same_page_cnt = 0;   // 1B: consecutive same-page demand count
        uint8_t acc_cnt = 0;         // 1B: total demand count (EWMA-halved at 48)
    };
    static_assert(sizeof(PcCtxEntry) == 8, "PcCtxEntry must be exactly 8 bytes");

    struct PageCtxEntry {
        uint16_t page_tag = 0;  // 2B: upper physical page tag ([8:0] non-zero when valid)
        uint8_t pf_useful = 0;  // 1B: useful prefetches for this exact 4KB physical page
        uint8_t pf_total = 0;   // 1B: total resolved prefetches for this exact 4KB physical page
    };
    static_assert(sizeof(PageCtxEntry) == 4, "PageCtxEntry must be exactly 4 bytes");

    static constexpr size_t STORAGE_BYTES =
        PC_TABLE_SIZE * sizeof(PcCtxEntry) +      // 2,048 bytes
        PC_SETS * sizeof(uint8_t) +               //    64 bytes
        PAGE_TABLE_SIZE * sizeof(PageCtxEntry);   //   512 bytes
    static_assert(STORAGE_BYTES == 2624, "ContextPollutionGuard must be exactly 2,624 bytes");

    void reset() {
        for (auto& e : pc_table_) e = PcCtxEntry{};
        for (auto& p : page_table_) p = PageCtxEntry{};
        for (auto& r : pc_rr_) r = 0;
    }

    // Observe every demand/access and return the compact token stored in CreditTracker::RingEntry.
    ContextToken observe_demand(uint64_t ip, uint64_t page) {
        if (ip != 0u) {
            const uint32_t h = PcThrottleFilter::hash_pc(ip);
            const uint16_t ctx_sig = PcThrottleFilter::encode_pc_sig(ip);
            const size_t set = static_cast<size_t>(ctx_sig & (PC_SETS - 1u));
            const uint16_t tag = make_pc_tag(h);
            const uint16_t page_sig = static_cast<uint16_t>(hash64(page) & 0xFFFFu);
            const size_t base = set * PC_WAYS;

            for (size_t w = 0; w < PC_WAYS; ++w) {
                auto& e = pc_table_[base + w];
                if (e.pc_tag == tag) {
                    if (e.acc_cnt >= 48u) {
                        e.same_page_cnt = static_cast<uint8_t>(e.same_page_cnt >> 1);
                        e.acc_cnt = static_cast<uint8_t>(e.acc_cnt >> 1);
                    }
                    ++e.acc_cnt;
                    if (e.last_page_sig == page_sig) {
                        ++e.same_page_cnt;
                    }
                    e.last_page_sig = page_sig;
                    return ContextToken{ctx_sig, static_cast<uint8_t>(w), false};
                }
            }

            // Miss: allocate empty way first, else cold way, else round-robin
            size_t vic = PC_WAYS;
            for (size_t w = 0; w < PC_WAYS; ++w) {
                if (pc_table_[base + w].pc_tag == 0u) {
                    vic = w;
                    break;
                }
            }
            if (vic == PC_WAYS) {
                const uint8_t rr = pc_rr_[set] & 3u;
                for (size_t k = 0; k < PC_WAYS; ++k) {
                    const size_t w = (static_cast<size_t>(rr) + k) & 3u;
                    const auto& e = pc_table_[base + w];
                    if (e.acc_cnt <= 2u && e.pf_total <= 2u) {
                        vic = w;
                        break;
                    }
                }
                if (vic == PC_WAYS) {
                    vic = static_cast<size_t>(rr);
                }
            }
            pc_rr_[set] = static_cast<uint8_t>((vic + 1u) & 3u);
            pc_table_[base + vic] = PcCtxEntry{tag, page_sig, 0u, 0u, 0u, 1u};
            return ContextToken{ctx_sig, static_cast<uint8_t>(vic), false};
        }

        // Zero-PC path: strictly keyed on exact 4KB physical page (ev.page)
        const uint64_t hp = hash64(page);
        const size_t page_idx = static_cast<size_t>(hp & (PAGE_TABLE_SIZE - 1u));
        const uint16_t ptag = make_page_tag(hp);
        auto& pe = page_table_[page_idx];
        if (pe.page_tag != ptag) {
            pe = PageCtxEntry{ptag, 0u, 0u};
        }
        const uint16_t ctx_sig = static_cast<uint16_t>(
            ((ptag & 0x1FFu) << 7) | (static_cast<uint16_t>(page_idx) & 0x7Fu));
        return ContextToken{ctx_sig, 0u, true};
    }

    // Record resolved prefetch outcome (useful or useless) across ALL specialists (s0..s7)
    void record_outcome(uint16_t pc_sig, bool is_zero_pc, uint8_t way, bool useful) {
        if (!is_zero_pc) {
            const uint8_t tag6 = static_cast<uint8_t>((pc_sig >> 10) & 0x3Fu);
            if (tag6 == 0u) return;
            const size_t set = static_cast<size_t>(pc_sig & (PC_SETS - 1u));
            auto& e = pc_table_[set * PC_WAYS + static_cast<size_t>(way & 3u)];
            if (e.pc_tag == 0u || static_cast<uint8_t>(e.pc_tag & 0x3Fu) != tag6) return;
            if (e.pf_total >= 48u) {
                e.pf_useful = static_cast<uint8_t>((e.pf_useful + 1u) >> 1);
                e.pf_total = static_cast<uint8_t>(
                    std::max<uint8_t>(2u, static_cast<uint8_t>((e.pf_total + 1u) >> 1)));
            }
            ++e.pf_total;
            if (useful && e.pf_useful < e.pf_total) ++e.pf_useful;
            return;
        }

        const uint16_t tag9 = static_cast<uint16_t>((pc_sig >> 7) & 0x1FFu);
        if (tag9 == 0u) return;
        const size_t page_idx = static_cast<size_t>(pc_sig & (PAGE_TABLE_SIZE - 1u));
        auto& pe = page_table_[page_idx];
        if (pe.page_tag == 0u || static_cast<uint16_t>(pe.page_tag & 0x1FFu) != tag9) return;
        if (pe.pf_total >= 48u) {
            pe.pf_useful = static_cast<uint8_t>((pe.pf_useful + 1u) >> 1);
            pe.pf_total = static_cast<uint8_t>(
                std::max<uint8_t>(2u, static_cast<uint8_t>((pe.pf_total + 1u) >> 1)));
        }
        ++pe.pf_total;
        if (useful && pe.pf_useful < pe.pf_total) ++pe.pf_useful;
    }

    // Soft miss for redundant prefetch issue to already L2-resident line (cools down repeat-issuers)
    void record_redundant(uint16_t pc_sig, bool is_zero_pc, uint8_t way) {
        record_outcome(pc_sig, is_zero_pc, way, false);
    }

    // O(1) guard query using the token produced by observe_demand() on the current access
    GuardLevel query(const ContextToken& tok) const {
        if (!tok.is_zero_pc) {
            const uint8_t tag6 = static_cast<uint8_t>((tok.ctx_sig >> 10) & 0x3Fu);
            if (tag6 == 0u) return GuardLevel::Allow;
            const size_t set = static_cast<size_t>(tok.ctx_sig & (PC_SETS - 1u));
            const auto& e = pc_table_[set * PC_WAYS + static_cast<size_t>(tok.way & 3u)];
            if (e.pc_tag == 0u || static_cast<uint8_t>(e.pc_tag & 0x3Fu) != tag6) {
                return GuardLevel::Allow;
            }
            const bool acc_ok = (e.pf_total >= 12u);
            if (acc_ok &&
                static_cast<uint32_t>(e.pf_useful) * 100u < static_cast<uint32_t>(e.pf_total) * 18u) {
                return GuardLevel::HardSuppress;
            }
            // Pure cross-page pointer-chaser (<6.25% same-page reuse) with low accuracy (<28%)
            if (e.acc_cnt >= 16u &&
                static_cast<uint32_t>(e.same_page_cnt) * 16u < static_cast<uint32_t>(e.acc_cnt) &&
                e.pf_total >= 8u &&
                static_cast<uint32_t>(e.pf_useful) * 100u < static_cast<uint32_t>(e.pf_total) * 28u) {
                return GuardLevel::HardSuppress;
            }
            if (e.pf_total >= 10u &&
                static_cast<uint32_t>(e.pf_useful) * 100u < static_cast<uint32_t>(e.pf_total) * 34u) {
                return GuardLevel::DemoteLLC;
            }
            return GuardLevel::Allow;
        }

        const uint16_t tag9 = static_cast<uint16_t>((tok.ctx_sig >> 7) & 0x1FFu);
        if (tag9 == 0u) return GuardLevel::Allow;
        const size_t page_idx = static_cast<size_t>(tok.ctx_sig & (PAGE_TABLE_SIZE - 1u));
        const auto& pe = page_table_[page_idx];
        if (pe.page_tag == 0u || static_cast<uint16_t>(pe.page_tag & 0x1FFu) != tag9) {
            return GuardLevel::Allow;
        }
        if (pe.pf_total >= 10u &&
            static_cast<uint32_t>(pe.pf_useful) * 100u < static_cast<uint32_t>(pe.pf_total) * 15u) {
            return GuardLevel::HardSuppress;
        }
        if (pe.pf_total >= 8u &&
            static_cast<uint32_t>(pe.pf_useful) * 100u < static_cast<uint32_t>(pe.pf_total) * 30u) {
            return GuardLevel::DemoteLLC;
        }
        return GuardLevel::Allow;
    }

private:
    static uint64_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return x;
    }

    // 16-bit PC tag whose low 6 bits strictly equal (PcThrottleFilter::encode_pc_sig(ip) >> 10) & 0x3Fu
    static uint16_t make_pc_tag(uint32_t h) {
        const uint16_t tag6 = static_cast<uint16_t>(PcThrottleFilter::make_tag(h) & 0x3Fu);
        const uint16_t hi10 = static_cast<uint16_t>(
            (((h >> 6) & 0x0Fu) << 6) | (((h >> 16) & 0x3Fu) << 10));
        return static_cast<uint16_t>(hi10 | tag6);
    }

    static uint16_t make_page_tag(uint64_t hp) {
        uint16_t tag = static_cast<uint16_t>((hp >> 7) & 0xFFFFu);
        if ((tag & 0x1FFu) == 0u) tag |= 1u;
        return tag;
    }

    std::array<PcCtxEntry, PC_TABLE_SIZE> pc_table_{};       // 2,048 bytes
    std::array<PageCtxEntry, PAGE_TABLE_SIZE> page_table_{}; //   512 bytes
    std::array<uint8_t, PC_SETS> pc_rr_{};                   //    64 bytes
};

static_assert(sizeof(ContextPollutionGuard) == ContextPollutionGuard::STORAGE_BYTES,
              "ContextPollutionGuard sizeof must match STORAGE_BYTES exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_TUNING_CREDIT_POLLUTION_GUARD_HPP
