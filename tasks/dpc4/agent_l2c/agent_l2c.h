#ifndef AGENT_L2C_H
#define AGENT_L2C_H

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "champsim.h"
#include "modules.h"
#include "residual_probe.hpp"
#include "specialists/s0_next_line.hpp"
#include "specialists/s1_ip_stride.hpp"
#include "specialists/s3_crosspage_offset.hpp"
#include "types.hpp"

struct agent_l2c : public champsim::modules::prefetcher {
public:
    using champsim::modules::prefetcher::prefetcher;

    // Closed-loop hardware credit tracker (~2 KB): tracks recent issued prefetches
    // and maintains gradient-free Jeffreys precision per (specialist, bucket, bw_hi).
    struct CreditTracker {
        static constexpr size_t MAX_SPECS = 8;
        static constexpr size_t MAX_BUCKETS = 8;
        static constexpr size_t RING_SIZE = 256;

        struct RingEntry {
            uint32_t cl_tag = 0;      // 4B hashed cache-line tag
            uint8_t spec_id = 0;      // 1B
            uint8_t bucket_id = 0;    // 1B
            uint8_t bw_hi = 0;        // 1B
            uint8_t state = 0;        // 0=empty, 1=issued, 2=hit
        };

        struct BucketCounter {
            uint16_t hits = 1;        // Jeffreys-like prior 1/4 = 0.25
            uint16_t total = 4;
        };

        // Hardware storage: 256*8 + 8*8*2*4 = 2,560 bytes
        static constexpr size_t STORAGE_BYTES =
            RING_SIZE * 8 + MAX_SPECS * MAX_BUCKETS * 2 * 4;

        void reset() {
            head_ = 0;
            for (auto& e : ring_) e = RingEntry{};
            for (auto& s : counters_)
                for (auto& b : s)
                    for (auto& c : b) c = BucketCounter{};
        }

        void record_issue(uint64_t cl_addr, uint8_t spec_id, uint8_t bucket_id, bool bw_hi) {
            auto& slot = ring_[head_];
            if (slot.state == 1) {
                // Evicted from tracker without demand hit -> useless prefetch!
                update_counter(slot.spec_id, slot.bucket_id, slot.bw_hi != 0, false);
            }
            slot.cl_tag = hash_cl(cl_addr);
            slot.spec_id = spec_id;
            slot.bucket_id = bucket_id & 7u;
            slot.bw_hi = bw_hi ? 1 : 0;
            slot.state = 1;
            head_ = (head_ + 1) & (RING_SIZE - 1);
        }

        void on_demand(uint64_t cl_addr) {
            const uint32_t tag = hash_cl(cl_addr);
            for (auto& slot : ring_) {
                if (slot.state == 1 && slot.cl_tag == tag) {
                    slot.state = 2;
                    update_counter(slot.spec_id, slot.bucket_id, slot.bw_hi != 0, true);
                    break;
                }
            }
        }

        double precision(uint8_t spec_id, uint8_t bucket_id, bool bw_hi) const {
            if (spec_id >= MAX_SPECS) return 0.25;
            const auto& c = counters_[spec_id][bucket_id & 7u][bw_hi ? 1 : 0];
            return static_cast<double>(c.hits) / static_cast<double>(c.total);
        }

    private:
        static uint32_t hash_cl(uint64_t cl) {
            cl ^= cl >> 33;
            cl *= 0xff51afd7ed558ccdULL;
            cl ^= cl >> 33;
            return static_cast<uint32_t>(cl);
        }

        void update_counter(uint8_t s, uint8_t b, bool bw_hi, bool useful) {
            if (s >= MAX_SPECS) return;
            auto& c = counters_[s][b & 7u][bw_hi ? 1 : 0];
            if (c.total >= 512) {
                c.hits = static_cast<uint16_t>((c.hits + 1) >> 1);
                c.total = static_cast<uint16_t>(std::max<uint16_t>(2, (c.total + 1) >> 1));
            }
            ++c.total;
            if (useful) ++c.hits;
        }

        size_t head_ = 0;
        std::array<RingEntry, RING_SIZE> ring_{};
        std::array<std::array<std::array<BucketCounter, 2>, MAX_BUCKETS>, MAX_SPECS> counters_{};
    };

    // Compile-time enforced DPC-4 128 KB L2C hardware budget!
    static constexpr size_t HW_STORAGE_BYTES =
        CreditTracker::STORAGE_BYTES +
        agent_l2c_ns::NextLineSpecialist::STORAGE_BYTES +
        agent_l2c_ns::IpStrideSpecialist::STORAGE_BYTES +
        agent_l2c_ns::CrossPageOffsetSpecialist::STORAGE_BYTES;

    static_assert(HW_STORAGE_BYTES <= agent_l2c_ns::DPC4_L2C_BUDGET_BYTES,
                  "agent_l2c hardware state exceeds official DPC-4 128 KB L2C budget!");

    void prefetcher_initialize();
    uint32_t prefetcher_cache_operate(champsim::address addr, champsim::address ip,
                                      uint8_t cache_hit, bool useful_prefetch,
                                      access_type type, uint32_t metadata_in);
    uint32_t prefetcher_cache_fill(champsim::address addr, long set, long way,
                                   uint8_t prefetch, champsim::address evicted_addr,
                                   uint32_t metadata_in);
    void prefetcher_cycle_operate();
    void prefetcher_final_stats();

private:
    void load_env_knobs();

    uint64_t access_seq_ = 0;
    uint64_t warmup_hint_ = 5000000;
    agent_l2c_ns::PolicyKnobs knobs_{};
    CreditTracker credit_{};
    agent_l2c_ns::NextLineSpecialist s0_next_line_{};
    agent_l2c_ns::IpStrideSpecialist s1_ip_stride_{};
    agent_l2c_ns::CrossPageOffsetSpecialist s3_crosspage_offset_{};

    // Out-of-band diagnostic probe (null during train_gate & held_out_test!)
    std::unique_ptr<agent_l2c_ns::ResidualProbe> probe_;
};

#endif  // AGENT_L2C_H
