#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "address.h"
#include "../berti_params.h"
#include "champsim.h"
#include "../l1d_xpage_stream.hpp"

namespace agent_l1d_ns {

// L1D Virtual IP-Indexed Multi-Page & Alternating-2-Stride Boundary Bridge.
// Exploits L1D's virtual_prefetch=true invariant to bridge +/-256 KB (+/-4,095 CL)
// virtual strides and A->B->A->B alternating multi-page cycles across 4 KB boundaries,
// with L1/L2 smart fill routing, a 128-entry closed-loop verification filter,
// long-horizon periodic aging, and strict BW<=11 gating.
// 100% per-core fixed-size std::array state, O(1) hot path, zero heap/static mutable state.
class L1dVPageIpBridge {
public:
  static constexpr size_t kIpSets = 16;
  static constexpr size_t kIpWays = 4;
  static constexpr size_t kIpEntries = kIpSets * kIpWays; // 64

  static constexpr size_t kFilterSets = 32;
  static constexpr size_t kFilterWays = 4;
  static constexpr size_t kFilterEntries = kFilterSets * kFilterWays; // 128

  static constexpr uint8_t kInvalidIdx = 0xFFu;

  // Exact bit-level hardware storage accounting:
  // Table 1 (64 entries x 81 bits = 5,184 bits = 648 B):
  //   valid(1) + lru(2) + ip_tag(16) + last_vpage_low(16) + last_offset(6)
  //   + stride_a(13) + stride_b(13) + conf_a(3) + alt_conf(2) + expect_b(1)
  //   + useful(4) + issued(4) = 81 bits
  // Table 2 (128 entries x 32 bits = 4,096 bits = 512 B):
  //   valid(1) + hit(1) + fill_l1(1) + lru(2) + line_tag(21) + ip_entry_idx(6) = 32 bits
  // Global Epoch, BW EMA & Aging Registers (56 bits):
  //   bw_ema(8) + glob_useful(10) + glob_unused(10) + acc_level(2)
  //   + epoch_evicts(8) + access_div(4) + decay_ctr(14) = 56 bits
  static constexpr size_t kIpEntryBits = 1 + 2 + 16 + 16 + 6 + 13 + 13 + 3 + 2 + 1 + 4 + 4;
  static constexpr size_t kFilterEntryBits = 1 + 1 + 1 + 2 + 21 + 6;
  static constexpr size_t kGlobalRegBits = 8 + 10 + 10 + 2 + 8 + 4 + 14;
  static constexpr size_t STORAGE_BITS =
      kIpEntries * kIpEntryBits + kFilterEntries * kFilterEntryBits + kGlobalRegBits;
  static constexpr size_t STORAGE_BYTES = (STORAGE_BITS + 7) / 8;

  static_assert(kIpEntryBits == 81, "IpStrideEntry bit-width mismatch");
  static_assert(kFilterEntryBits == 32, "BridgeFilterEntry bit-width mismatch");
  static_assert(kGlobalRegBits == 56, "Global register bit-width mismatch");
  static_assert(STORAGE_BITS == 9336 && STORAGE_BYTES == 1167, "L1dVPageIpBridge storage mismatch");

  L1dVPageIpBridge() { reset(); }

  void reset() {
    for (size_t s = 0; s < kIpSets; ++s) {
      for (size_t w = 0; w < kIpWays; ++w) {
        IpStrideEntry& e = entries_[s * kIpWays + w];
        e = IpStrideEntry{};
        e.lru = static_cast<uint8_t>(w);
      }
    }
    for (size_t s = 0; s < kFilterSets; ++s) {
      for (size_t w = 0; w < kFilterWays; ++w) {
        BridgeFilterEntry& f = filter_[s * kFilterWays + w];
        f = BridgeFilterEntry{};
        f.lru = static_cast<uint8_t>(w);
      }
    }
    bw_ema_ = 0u;
    glob_useful_ = 6u;
    glob_unused_ = 2u;
    acc_level_ = 2u;
    epoch_evicts_ = 0u;
    access_div_ = 0u;
    decay_ctr_ = 0u;
  }

  // Called on every non-prefetch demand access.
  // Updates BW EMA, runs periodic aging, credits Table 2 verification hits,
  // and trains Table 1 single-stride / alternating-2-stride state machine.
  uint8_t on_demand_observe(uint64_t addr, uint64_t ip, uint8_t dram_bw) {
    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
    const uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
    const uint64_t offset = line_addr & L1D_PAGE_OFFSET_MASK;

    // 1. Update 4.4 fixed-point BW EMA every 16 demands + periodic long-horizon aging
    access_div_ = static_cast<uint8_t>((access_div_ + 1u) & 0xFu);
    if (access_div_ == 0u) {
      const uint16_t sample =
          static_cast<uint16_t>(static_cast<uint32_t>(std::min<uint8_t>(dram_bw, 15u)) << 4);
      bw_ema_ = static_cast<uint8_t>((static_cast<uint16_t>(bw_ema_) * 3u + sample) >> 2);

      // Every 256 * 16 = 4,096 demands, decay 1 of 16 Table-1 sets (full sweep every 65,536 demands)
      decay_ctr_ = static_cast<uint16_t>((decay_ctr_ + 1u) & 0x3FFFu);
      if ((decay_ctr_ & 0xFFu) == 0u) {
        const size_t decay_set = static_cast<size_t>((decay_ctr_ >> 8) & (kIpSets - 1u));
        const size_t base = decay_set * kIpWays;
        for (size_t w = 0; w < kIpWays; ++w) {
          IpStrideEntry& de = entries_[base + w];
          if (de.valid == 0u) continue;
          if (de.conf_a > 1u) --de.conf_a;
          if (de.alt_conf > 1u) --de.alt_conf;
          if (de.issued >= 12u) {
            de.useful >>= 1;
            de.issued >>= 1;
          }
        }
        // On a full 65,536-demand sweep, allow a halted global gate to probe new phases
        if ((decay_ctr_ & 0xFFFu) == 0u && acc_level_ == 0u) {
          acc_level_ = 1u;
          glob_useful_ = 4u;
          glob_unused_ = 4u;
          epoch_evicts_ = 0u;
        }
      }
    }

    // 2. Closed-loop verification filter credit check
    check_demand_hit(line_addr);

    if (ip == 0u) return kInvalidIdx;

    // 3. Table 1 IP lookup or LRU allocation
    const uint32_t h = hash_ip(ip);
    const size_t set = static_cast<size_t>(h & (kIpSets - 1u));
    const uint16_t tag = static_cast<uint16_t>((h >> 4) & 0xFFFFu);

    size_t way = find_ip_way(set, tag);
    if (way >= kIpWays) {
      way = pick_ip_victim(set);
      const uint8_t entry_idx = static_cast<uint8_t>(set * kIpWays + way);
      IpStrideEntry& e = entries_[entry_idx];
      const uint8_t saved_lru = e.lru;
      e = IpStrideEntry{};
      e.valid = 1u;
      e.lru = saved_lru;
      e.ip_tag = tag;
      e.last_vpage_low = static_cast<uint16_t>(page_addr & 0xFFFFu);
      e.last_offset = static_cast<uint8_t>(offset & 0x3Fu);
      e.useful = 4u;
      e.issued = 4u;
      touch_ip_lru(set, way);
      return entry_idx;
    }

    touch_ip_lru(set, way);
    const uint8_t entry_idx = static_cast<uint8_t>(set * kIpWays + way);
    IpStrideEntry& e = entries_[entry_idx];

    // 4. Compute exact signed virtual cache-line delta (+/-4,095 CL = +/-256 KB)
    const int32_t page_d = signed16_delta(page_addr, e.last_vpage_low);
    if (std::abs(page_d) > 63) {
      e.conf_a >>= 1;
      e.alt_conf = 0u;
      e.expect_b = 0u;
      e.last_vpage_low = static_cast<uint16_t>(page_addr & 0xFFFFu);
      e.last_offset = static_cast<uint8_t>(offset & 0x3Fu);
      return entry_idx;
    }

    const int32_t delta_cl =
        page_d * 64 + static_cast<int32_t>(offset) - static_cast<int32_t>(e.last_offset);
    if (delta_cl == 0) {
      return entry_idx;
    }

    if (std::abs(delta_cl) > 4095) {
      e.conf_a >>= 1;
      e.alt_conf = 0u;
      e.expect_b = 0u;
      e.last_vpage_low = static_cast<uint16_t>(page_addr & 0xFFFFu);
      e.last_offset = static_cast<uint8_t>(offset & 0x3Fu);
      return entry_idx;
    }

    // 5. Alternating 2-Stride (A->B->A->B) & Single-Stride (A->A) State Machine
    if (e.alt_conf == 0u && e.stride_b == 0 && delta_cl == e.stride_a && e.stride_a != 0) {
      // Steady single-stride match
      if (e.conf_a < 7u) ++e.conf_a;
      e.expect_b = 0u;
    } else if (e.expect_b != 0u && e.stride_b != 0 && delta_cl == e.stride_b) {
      // Confirmed B in A->B->A->B cycle
      if (e.alt_conf < 3u) ++e.alt_conf;
      if (e.alt_conf >= 2u) e.conf_a = 0u;
      e.expect_b = 0u;
    } else if (e.expect_b == 0u && e.alt_conf > 0u && delta_cl == e.stride_a) {
      // Confirmed A in A->B->A->B cycle
      if (e.alt_conf < 3u) ++e.alt_conf;
      if (e.alt_conf >= 2u) e.conf_a = 0u;
      e.expect_b = 1u;
    } else if (e.alt_conf == 0u && e.stride_a != 0 && e.stride_b == 0 && delta_cl != e.stride_a) {
      // Arm candidate B and wait for A to return
      e.stride_b = static_cast<int16_t>(delta_cl);
      e.expect_b = 0u;
      if (e.conf_a > 0u) --e.conf_a;
    } else if (e.alt_conf == 0u && e.stride_a != 0 && e.stride_b != 0 && delta_cl == e.stride_a) {
      // A->B->A detected!
      e.alt_conf = 1u;
      e.expect_b = 1u;
    } else {
      // Cycle break or stride change
      const int16_t prev_b = e.stride_b;
      e.alt_conf = 0u;
      e.expect_b = 0u;
      e.stride_b = 0;
      if (delta_cl != e.stride_a) {
        if (e.conf_a > 0u) --e.conf_a;
        if (e.conf_a == 0u) {
          e.stride_a = static_cast<int16_t>(delta_cl);
          e.conf_a = (prev_b != 0 && delta_cl == prev_b) ? 1u : 0u;
          e.useful = 4u;
          e.issued = 4u;
        }
      }
    }

    e.last_vpage_low = static_cast<uint16_t>(page_addr & 0xFFFFu);
    e.last_offset = static_cast<uint8_t>(offset & 0x3Fu);
    return entry_idx;
  }

  bool filter_contains(uint64_t pf_line) const {
    const size_t set = filter_set(pf_line);
    const uint32_t tag = filter_tag(pf_line);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      const BridgeFilterEntry& f = filter_[base + w];
      if (f.valid != 0u && f.line_tag == tag) return true;
    }
    return false;
  }

  // Returns true if pf_line was recently bridged into L1D and has not yet been demanded.
  // Checked by Berti loops so Berti never redundantly re-fetches bridged L1D lines.
  bool filter_contains_pending_l1(uint64_t pf_line) const {
    const size_t set = filter_set(pf_line);
    const uint32_t tag = filter_tag(pf_line);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      const BridgeFilterEntry& f = filter_[base + w];
      if (f.valid != 0u && f.fill_l1 != 0u && f.hit == 0u && f.line_tag == tag) return true;
    }
    return false;
  }

  template <typename CacheT>
  void emit_bridge_prefetches(uint64_t addr, uint8_t entry_idx, uint8_t dram_bw, CacheT* intern,
                              const L1dXPageStream& xpage_stream, std::size_t& pq_occupancy,
                              std::size_t pq_size) {
    if (!intern->virtual_prefetch || pq_occupancy >= pq_size || entry_idx >= kIpEntries) return;

    IpStrideEntry& e = entries_[entry_idx];
    if (e.valid == 0u) return;

    // Per-IP pollution stop (< 25% accuracy once issued >= 8)
    if (e.issued >= 8u && static_cast<uint32_t>(e.useful) * 4u < static_cast<uint32_t>(e.issued)) {
      return;
    }

    // Strict DRAM-BW safety gate (zero LimitBW / 4C saturation)
    const uint8_t bw = std::max<uint8_t>(dram_bw, static_cast<uint8_t>(bw_ema_ >> 4));
    if (bw >= 12u || acc_level_ == 0u) return;

    const bool ip_hi =
        (static_cast<uint32_t>(e.useful) * 4u >= static_cast<uint32_t>(e.issued) * 3u);
    const bool ip_mid = (static_cast<uint32_t>(e.useful) * 2u >= static_cast<uint32_t>(e.issued));

    int max_deg = 0;
    bool allow_l1 = false;
    if (bw <= 6u) {
      max_deg = (ip_hi && acc_level_ == 2u) ? 3 : (ip_mid ? 2 : 1);
      allow_l1 = ip_mid;
    } else if (bw <= 9u) {
      max_deg = (ip_hi && acc_level_ == 2u) ? 2 : 1;
      allow_l1 = (ip_hi && bw <= 8u);
    } else {
      // bw 10..11: L2-only fill for high-confidence, high-accuracy entries only
      max_deg = (ip_hi && acc_level_ == 2u && (e.conf_a >= 5u || e.alt_conf >= 3u)) ? 1 : 0;
      allow_l1 = false;
    }

    if (max_deg <= 0) return;

    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
    const uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
    const uint64_t offset = line_addr & L1D_PAGE_OFFSET_MASK;

    // Path A: Alternating 2-Stride Multi-Page Chain (A->B->A->B)
    if (e.alt_conf >= 2u && e.stride_a != 0 && e.stride_b != 0) {
      uint64_t cur_line = line_addr;
      bool use_b = (e.expect_b != 0u);
      for (int step = 1; step <= max_deg && pq_occupancy < pq_size; ++step) {
        const int32_t step_d =
            use_b ? static_cast<int32_t>(e.stride_b) : static_cast<int32_t>(e.stride_a);
        use_b = !use_b;

        uint64_t next_line = 0;
        if (!L1dXPageStream::is_safe_vaddr(cur_line, static_cast<int64_t>(step_d), next_line)) {
          break;
        }
        cur_line = next_line;

        if ((next_line >> L1D_PAGE_BLOCKS_BITS) == page_addr) continue; // strictly cross-4KB-page
        if (xpage_stream.filter_contains(next_line) || filter_contains(next_line)) continue;

        const bool fill_l1 = allow_l1 && (step == 1) && (std::abs(step_d) <= 512);
        if (intern->prefetch_line(champsim::address{next_line << LOG2_BLOCK_SIZE}, fill_l1, 0)) {
          ++pq_occupancy;
          filter_insert(next_line, entry_idx, fill_l1);
          record_ip_issue(e);
        } else {
          break;
        }
      }
      return;
    }

    // Path B: Single-Stride Multi-Page & Large-Stride Stream
    if (e.alt_conf == 0u && e.conf_a >= 3u && e.stride_a != 0) {
      const int32_t sa = static_cast<int32_t>(e.stride_a);
      const int32_t sa_abs = std::abs(sa);
      const bool edge_near = (sa > 0) ? (offset >= 52u) : (offset < 12u);
      if (sa_abs < 16 && !edge_near) return;

      for (int k = 1; k <= max_deg && pq_occupancy < pq_size; ++k) {
        uint64_t pf_line = 0;
        const int64_t delta = static_cast<int64_t>(k) * static_cast<int64_t>(sa);
        if (!L1dXPageStream::is_safe_vaddr(line_addr, delta, pf_line)) break;

        if ((pf_line >> L1D_PAGE_BLOCKS_BITS) == page_addr) continue; // strictly cross-4KB-page
        if (xpage_stream.filter_contains(pf_line) || filter_contains(pf_line)) continue;

        const bool fill_l1 = allow_l1 && (k == 1) && (sa_abs <= 512) && (e.conf_a >= 4u);
        if (intern->prefetch_line(champsim::address{pf_line << LOG2_BLOCK_SIZE}, fill_l1, 0)) {
          ++pq_occupancy;
          filter_insert(pf_line, entry_idx, fill_l1);
          record_ip_issue(e);
        } else {
          break;
        }
      }
    }
  }

private:
  struct IpStrideEntry {
    uint8_t valid = 0;           // 1 bit
    uint8_t lru = 0;             // 2 bits
    uint16_t ip_tag = 0;         // 16 bits
    uint16_t last_vpage_low = 0; // 16 bits
    uint8_t last_offset = 0;     // 6 bits
    int16_t stride_a = 0;        // 13 bits signed (-4096..+4095)
    int16_t stride_b = 0;        // 13 bits signed (-4096..+4095)
    uint8_t conf_a = 0;          // 3 bits (0..7)
    uint8_t alt_conf = 0;        // 2 bits (0..3)
    uint8_t expect_b = 0;        // 1 bit
    uint8_t useful = 0;          // 4 bits (0..15)
    uint8_t issued = 0;          // 4 bits (0..15)
  };

  struct BridgeFilterEntry {
    uint8_t valid = 0;        // 1 bit
    uint8_t hit = 0;          // 1 bit
    uint8_t fill_l1 = 0;      // 1 bit
    uint8_t lru = 0;          // 2 bits
    uint32_t line_tag = 0;    // 21 bits
    uint8_t ip_entry_idx = 0; // 6 bits (0..63)
  };

  static inline uint32_t hash_ip(uint64_t ip) {
    uint64_t x = ip ^ (ip >> 16) ^ (ip >> 32);
    x *= 0x9e3779b97f4a7c15ULL;
    x ^= x >> 32;
    return static_cast<uint32_t>(x);
  }

  static inline int32_t signed16_delta(uint64_t cur_page, uint16_t last_vpage_low) {
    int32_t d = static_cast<int32_t>((cur_page - static_cast<uint64_t>(last_vpage_low)) & 0xFFFFu);
    if (d >= 32768) d -= 65536;
    return d;
  }

  static inline size_t filter_set(uint64_t line_addr) {
    return static_cast<size_t>(line_addr & (kFilterSets - 1u));
  }

  static inline uint32_t filter_tag(uint64_t line_addr) {
    return static_cast<uint32_t>(((line_addr >> 5) ^ (line_addr >> 26)) & 0x1FFFFFu);
  }

  size_t find_ip_way(size_t set, uint16_t tag) const {
    const size_t base = set * kIpWays;
    for (size_t w = 0; w < kIpWays; ++w) {
      const IpStrideEntry& e = entries_[base + w];
      if (e.valid != 0u && e.ip_tag == tag) return w;
    }
    return kIpWays;
  }

  size_t pick_ip_victim(size_t set) const {
    const size_t base = set * kIpWays;
    size_t best_w = 0;
    uint8_t best_lru = 0;
    for (size_t w = 0; w < kIpWays; ++w) {
      if (entries_[base + w].valid == 0u) return w;
      if (entries_[base + w].lru >= best_lru) {
        best_lru = entries_[base + w].lru;
        best_w = w;
      }
    }
    return best_w;
  }

  void touch_ip_lru(size_t set, size_t way) {
    const size_t base = set * kIpWays;
    const uint8_t old_lru = entries_[base + way].lru;
    for (size_t w = 0; w < kIpWays; ++w) {
      if (entries_[base + w].lru < old_lru) ++entries_[base + w].lru;
    }
    entries_[base + way].lru = 0u;
  }

  size_t pick_filter_victim(size_t set) const {
    const size_t base = set * kFilterWays;
    size_t best_w = 0;
    uint8_t best_lru = 0;
    for (size_t w = 0; w < kFilterWays; ++w) {
      if (filter_[base + w].valid == 0u) return w;
      if (filter_[base + w].lru >= best_lru) {
        best_lru = filter_[base + w].lru;
        best_w = w;
      }
    }
    return best_w;
  }

  void touch_filter_lru(size_t set, size_t way) {
    const size_t base = set * kFilterWays;
    const uint8_t old_lru = filter_[base + way].lru;
    for (size_t w = 0; w < kFilterWays; ++w) {
      if (filter_[base + w].lru < old_lru) ++filter_[base + w].lru;
    }
    filter_[base + way].lru = 0u;
  }

  static inline void record_ip_issue(IpStrideEntry& e) {
    if (e.issued < 15u) ++e.issued;
    if (e.issued >= 15u || e.useful >= 15u) {
      e.useful >>= 1;
      e.issued >>= 1;
    }
  }

  static inline void credit_ip_hit(IpStrideEntry& e) {
    if (e.useful < 15u) ++e.useful;
    if (e.useful >= 15u || e.issued >= 15u) {
      e.useful >>= 1;
      e.issued >>= 1;
    }
  }

  void check_demand_hit(uint64_t line_addr) {
    const size_t set = filter_set(line_addr);
    const uint32_t tag = filter_tag(line_addr);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      BridgeFilterEntry& f = filter_[base + w];
      if (f.valid != 0u && f.line_tag == tag) {
        if (f.hit == 0u) {
          f.hit = 1u;
          if (glob_useful_ < 1023u) ++glob_useful_;
          if (f.ip_entry_idx < kIpEntries && entries_[f.ip_entry_idx].valid != 0u) {
            credit_ip_hit(entries_[f.ip_entry_idx]);
          }
        }
        break;
      }
    }
  }

  void filter_insert(uint64_t pf_line, uint8_t entry_idx, bool fill_l1) {
    const size_t set = filter_set(pf_line);
    const uint32_t tag = filter_tag(pf_line);
    const uint8_t idx6 = static_cast<uint8_t>(entry_idx & 0x3Fu);
    const size_t base = set * kFilterWays;

    for (size_t w = 0; w < kFilterWays; ++w) {
      BridgeFilterEntry& f = filter_[base + w];
      if (f.valid != 0u && f.line_tag == tag) {
        f.ip_entry_idx = idx6;
        if (fill_l1) f.fill_l1 = 1u;
        touch_filter_lru(set, w);
        return;
      }
    }

    const size_t victim_way = pick_filter_victim(set);
    BridgeFilterEntry& victim = filter_[base + victim_way];
    if (victim.valid != 0u) {
      if (victim.hit == 0u && glob_unused_ < 1023u) {
        ++glob_unused_;
      }
      ++epoch_evicts_;
      if (epoch_evicts_ >= 128u) {
        const uint32_t total =
            static_cast<uint32_t>(glob_useful_) + static_cast<uint32_t>(glob_unused_);
        if (total < 8u) {
          acc_level_ = 2u;
        } else if (static_cast<uint32_t>(glob_useful_) * 4u < total) {
          acc_level_ = 0u;
        } else if (static_cast<uint32_t>(glob_useful_) * 2u < total) {
          acc_level_ = 1u;
        } else {
          acc_level_ = 2u;
        }
        glob_useful_ >>= 1;
        glob_unused_ >>= 1;
        epoch_evicts_ = 0u;
      }
    }

    victim.valid = 1u;
    victim.hit = 0u;
    victim.fill_l1 = fill_l1 ? 1u : 0u;
    victim.line_tag = tag;
    victim.ip_entry_idx = idx6;
    touch_filter_lru(set, victim_way);
  }

  std::array<IpStrideEntry, kIpEntries> entries_{};
  std::array<BridgeFilterEntry, kFilterEntries> filter_{};
  uint8_t bw_ema_ = 0;       // 8 bits (4.4 fixed-point)
  uint16_t glob_useful_ = 6; // 10 bits (0..1023)
  uint16_t glob_unused_ = 2; // 10 bits (0..1023)
  uint8_t acc_level_ = 2;    // 2 bits (0=<25%, 1=25..50%, 2=>=50%)
  uint8_t epoch_evicts_ = 0; // 8 bits (0..128)
  uint8_t access_div_ = 0;   // 4 bits (0..15)
  uint16_t decay_ctr_ = 0;   // 14 bits (0..16383)
};

} // namespace agent_l1d_ns
