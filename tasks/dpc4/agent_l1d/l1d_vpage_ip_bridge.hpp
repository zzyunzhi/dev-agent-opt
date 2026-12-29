#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "address.h"
#include "berti_params.h"
#include "champsim.h"
#include "l1d_xpage_stream.hpp"

namespace agent_l1d_ns {

// Compact Closed-Loop Cross-Page Virtual IP-Stride & Multi-Page Bridge for L1D (1,296 B exact).
// Strictly cross-page only (vanilla Berti retains 100% ownership of intra-page prefetching).
// Shares the strict DRAM-BW contract with L1dXPageStream and agent_llc:
//   - bw >= 9: speculative cut (high-acc L2-only deg=1 allowed for bw 9..10)
//   - bw >= 11: universal hard stop
// 100% per-core fixed-size std::array state, O(1) hot path, zero heap, zero static mutable state.
class L1dVPageIpBridge {
public:
  static constexpr size_t kIpSets = 16;
  static constexpr size_t kIpWays = 4;
  static constexpr size_t kIpEntries = kIpSets * kIpWays; // 64

  static constexpr size_t kFilterSets = 16;
  static constexpr size_t kFilterWays = 4;
  static constexpr size_t kFilterEntries = kFilterSets * kFilterWays; // 64

  static constexpr uint8_t kInvalidIpIdx = 0xFFu;
  static constexpr size_t STORAGE_BYTES = 1296;

  struct alignas(4) IpEntry {
    uint32_t last_cl_low = 0; // Lower 32 bits of last virtual cache-line address
    uint16_t ip_tag = 0;      // Bit 15: valid; bits [14:0]: 15-bit mixed IP tag
    int16_t stride = 0;       // Signed CL stride in [-1024, +1024]
    uint8_t conf_xp = 0;      // Bits [3:0]: stride conf (0..7); bits [7:4]: cross-page conf (0..7)
    uint8_t lru = 0;          // 2-bit LRU (0..3)
    uint8_t issued_cnt = 0;   // Rolling issued counter (halve both issued/useful at >= 32)
    uint8_t useful_cnt = 0;   // Rolling useful counter
  };
  static_assert(sizeof(IpEntry) == 12, "IpEntry must be exactly 12 bytes");

  struct alignas(4) FilterEntry {
    uint32_t tag_flags = 0; // Bit 31: hit; bit 30: valid; bits [29:0]: (pf_line >> 4) & 0x3FFFFFFFu
    uint8_t ip_idx = 0;     // 0..63 index into ip_table_
    uint8_t lru = 0;        // 2-bit LRU (0..3)
    uint8_t fill_l1 = 0;    // 1 if prefetched into L1D
    uint8_t pad = 0;
  };
  static_assert(sizeof(FilterEntry) == 8, "FilterEntry must be exactly 8 bytes");

  L1dVPageIpBridge() { reset(); }

  void reset() {
    for (size_t s = 0; s < kIpSets; ++s) {
      for (size_t w = 0; w < kIpWays; ++w) {
        IpEntry& e = ip_table_[s * kIpWays + w];
        e = IpEntry{};
        e.lru = static_cast<uint8_t>(w);
      }
    }
    for (size_t s = 0; s < kFilterSets; ++s) {
      for (size_t w = 0; w < kFilterWays; ++w) {
        FilterEntry& f = filter_[s * kFilterWays + w];
        f = FilterEntry{};
        f.lru = static_cast<uint8_t>(w);
      }
    }
    useful_win_ = 16u;
    unused_win_ = 8u;
    epoch_evicts_ = 0u;
    bw_ema_q4_ = 0u;
    acc_level_ = 2u;
    pad_.fill(0u);
  }

  uint8_t on_demand(uint64_t addr, uint64_t ip, uint8_t dram_bw) {
    const uint16_t bw_sample = static_cast<uint16_t>(static_cast<uint16_t>(std::min<uint8_t>(dram_bw, 15u)) << 4);
    bw_ema_q4_ = static_cast<uint16_t>((3u * static_cast<uint32_t>(bw_ema_q4_) + static_cast<uint32_t>(bw_sample)) >> 2);

    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;

    // Closed-loop usefulness check in filter_
    check_demand_hit(line_addr);

    if (ip == 0u) return kInvalidIpIdx;

    const uint64_t h = mix64(ip);
    const size_t set = static_cast<size_t>(h & 0xFu);
    const uint16_t valid_tag = static_cast<uint16_t>(kIpValidBit | ((h >> 4) & kIpTagMask));
    const size_t base = set * kIpWays;

    size_t way = kIpWays;
    for (size_t w = 0; w < kIpWays; ++w) {
      if (ip_table_[base + w].ip_tag == valid_tag) {
        way = w;
        break;
      }
    }

    const uint32_t cur_cl_low = static_cast<uint32_t>(line_addr);

    if (way >= kIpWays) {
      way = pick_ip_victim(set);
      IpEntry& e = ip_table_[base + way];
      const uint8_t saved_lru = e.lru;
      e = IpEntry{};
      e.lru = saved_lru;
      e.last_cl_low = cur_cl_low;
      e.ip_tag = valid_tag;
      touch_ip_lru(set, way);
      return kInvalidIpIdx;
    }

    touch_ip_lru(set, way);
    const uint8_t idx = static_cast<uint8_t>(base + way);
    IpEntry& e = ip_table_[idx];

    const int32_t delta = static_cast<int32_t>(cur_cl_low - e.last_cl_low);
    const bool crossed_page = ((cur_cl_low >> L1D_PAGE_BLOCKS_BITS) != (e.last_cl_low >> L1D_PAGE_BLOCKS_BITS));
    e.last_cl_low = cur_cl_low;

    uint8_t conf = static_cast<uint8_t>(e.conf_xp & 0x0Fu);
    uint8_t xp_conf = static_cast<uint8_t>((e.conf_xp >> 4) & 0x0Fu);

    if (delta == 0 || delta < -1024 || delta > 1024) {
      if (conf >= 4u) {
        --conf;
      } else {
        conf >>= 1;
      }
      e.conf_xp = static_cast<uint8_t>((xp_conf << 4) | conf);
      return kInvalidIpIdx;
    }

    if (delta == static_cast<int32_t>(e.stride)) {
      if (conf < 7u) ++conf;
      if (crossed_page && xp_conf < 7u) ++xp_conf;
      e.conf_xp = static_cast<uint8_t>((xp_conf << 4) | conf);
      return idx;
    }

    // Mismatch handling with 1-shot OoO noise tolerance
    if (conf >= 4u) {
      --conf;
      e.conf_xp = static_cast<uint8_t>((xp_conf << 4) | conf);
      return kInvalidIpIdx;
    }
    if (conf > 1u) {
      --conf;
      e.conf_xp = static_cast<uint8_t>((xp_conf << 4) | conf);
      return kInvalidIpIdx;
    }

    e.stride = static_cast<int16_t>(delta);
    conf = 1u;
    xp_conf = crossed_page ? 1u : 0u;
    e.conf_xp = static_cast<uint8_t>((xp_conf << 4) | conf);
    e.issued_cnt = 0u;
    e.useful_cnt = 0u;
    return kInvalidIpIdx;
  }

  template <typename CacheT>
  void emit_prefetches(uint64_t addr, uint8_t ip_idx, uint8_t dram_bw,
                       const L1dXPageStream& xpage, CacheT* intern,
                       std::size_t& pq_occupancy, std::size_t pq_size) {
    if (!intern->virtual_prefetch || ip_idx >= kIpEntries || pq_occupancy >= pq_size) return;

    IpEntry& e = ip_table_[ip_idx];
    if ((e.ip_tag & kIpValidBit) == 0u) return;

    const uint8_t bw = std::max<uint8_t>(
        dram_bw,
        std::max<uint8_t>(static_cast<uint8_t>(bw_ema_q4_ >> 4), xpage.bw_ema_level()));
    // Universal hard stop: strictly aligned with L1dXPageStream and LLC
    if (bw >= 11u) return;

    const uint8_t conf = static_cast<uint8_t>(e.conf_xp & 0x0Fu);
    const uint8_t xp_conf = static_cast<uint8_t>((e.conf_xp >> 4) & 0x0Fu);
    if (conf < 3u || e.stride == 0) return;

    // Per-IP pollution stop
    if (e.issued_cnt >= 8u &&
        static_cast<uint32_t>(e.useful_cnt) * 4u < static_cast<uint32_t>(e.issued_cnt)) {
      return;
    }

    const bool ip_proven_high =
        (e.issued_cnt >= 6u &&
         static_cast<uint32_t>(e.useful_cnt) * 4u >= static_cast<uint32_t>(e.issued_cnt) * 3u);
    const bool ip_high_acc =
        ip_proven_high ||
        (e.issued_cnt < 6u &&
         static_cast<uint32_t>(e.useful_cnt) * 2u >= static_cast<uint32_t>(e.issued_cnt) &&
         conf >= 5u && xp_conf >= 2u && acc_level_ == 2u);
    const uint32_t win_total = static_cast<uint32_t>(useful_win_) + static_cast<uint32_t>(unused_win_);
    const bool bridge_ultra_acc =
        ip_proven_high && conf >= 6u && xp_conf >= 3u && acc_level_ == 2u &&
        win_total >= 12u && static_cast<uint32_t>(useful_win_) * 4u >= win_total * 3u;

    int deg = 0;
    bool fill_l1 = false;
    if (bw >= 9u) {
      if (bridge_ultra_acc) {
        deg = 1;
        fill_l1 = false; // L2 fill only at bw 9..10 for strictly proven bridges
      } else {
        return;
      }
    } else if (bw >= 6u) {
      if (acc_level_ == 0u || conf < 4u || xp_conf == 0u) return;
      deg = (conf >= 6u && xp_conf >= 2u && ip_high_acc) ? 2 : 1;
      fill_l1 = (xp_conf >= 2u && ip_high_acc);
    } else { // bw <= 5u (FullBW headroom)
      if (acc_level_ == 0u) {
        if (conf >= 6u && xp_conf >= 3u) {
          deg = 1;
          fill_l1 = false;
        } else {
          return;
        }
      } else if (xp_conf == 0u) {
        if (conf >= 5u && acc_level_ == 2u) {
          deg = 1;
          fill_l1 = false;
        } else {
          return;
        }
      } else {
        deg = (conf >= 6u && xp_conf >= 2u && ip_high_acc) ? 3 : ((conf >= 4u) ? 2 : 1);
        fill_l1 = (xp_conf >= 1u && acc_level_ >= 1u);
      }
    }

    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
    const uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;

    for (int k = 1; k <= deg && pq_occupancy < pq_size; ++k) {
      uint64_t pf_line = 0;
      const int64_t delta = static_cast<int64_t>(k) * static_cast<int64_t>(e.stride);
      if (!is_safe_vaddr(line_addr, delta, pf_line)) break;

      // STRICTLY CROSS-PAGE ONLY: vanilla Berti owns 100% of intra-page!
      if ((pf_line >> L1D_PAGE_BLOCKS_BITS) == page_addr) continue;

      if (xpage.filter_contains(pf_line) || filter_contains(pf_line)) continue;

      if (intern->prefetch_line(champsim::address{pf_line << LOG2_BLOCK_SIZE}, fill_l1, 0)) {
        ++pq_occupancy;
        filter_insert(pf_line, ip_idx, fill_l1);
        record_ip_issue(e);
      } else {
        break;
      }
    }
  }

  bool filter_contains(uint64_t pf_line) const {
    const size_t set = static_cast<size_t>(pf_line & 0xFu);
    const uint32_t tag = static_cast<uint32_t>((pf_line >> 4) & kFilterTagMask);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      const FilterEntry& f = filter_[base + w];
      if ((f.tag_flags & kFilterValidBit) != 0u && (f.tag_flags & kFilterTagMask) == tag) {
        return true;
      }
    }
    return false;
  }

  // Matches L1dXPageStream::filter_contains_pending_l1 to skip duplicate page-entry fills.
  bool filter_contains_pending_l1(uint64_t pf_line) const {
    const size_t set = static_cast<size_t>(pf_line & 0xFu);
    const uint32_t tag = static_cast<uint32_t>((pf_line >> 4) & kFilterTagMask);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      const FilterEntry& f = filter_[base + w];
      if ((f.tag_flags & kFilterValidBit) != 0u &&
          (f.tag_flags & kFilterHitBit) == 0u &&
          f.fill_l1 != 0u &&
          (f.tag_flags & kFilterTagMask) == tag) {
        return true;
      }
    }
    return false;
  }

private:
  static constexpr uint16_t kIpValidBit = 0x8000u;
  static constexpr uint16_t kIpTagMask = 0x7FFFu;
  static constexpr uint32_t kFilterHitBit = 0x80000000u;
  static constexpr uint32_t kFilterValidBit = 0x40000000u;
  static constexpr uint32_t kFilterTagMask = 0x3FFFFFFFu;

  static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }

  static inline bool is_safe_vaddr(uint64_t base_line, int64_t delta, uint64_t& out_line) {
    if (!L1dXPageStream::is_safe_vaddr(base_line, delta, out_line)) return false;
    // Also guard the 48-bit canonical address sign bit (byte bit 47 -> line bit 41)
    if ((out_line >> 41) != (base_line >> 41)) return false;
    return true;
  }

  size_t pick_ip_victim(size_t set) const {
    const size_t base = set * kIpWays;
    size_t best_w = 0;
    uint8_t best_lru = 0;
    for (size_t w = 0; w < kIpWays; ++w) {
      if ((ip_table_[base + w].ip_tag & kIpValidBit) == 0u) return w;
      if (ip_table_[base + w].lru >= best_lru) {
        best_lru = ip_table_[base + w].lru;
        best_w = w;
      }
    }
    return best_w;
  }

  void touch_ip_lru(size_t set, size_t way) {
    const size_t base = set * kIpWays;
    const uint8_t old_lru = ip_table_[base + way].lru;
    for (size_t w = 0; w < kIpWays; ++w) {
      if (ip_table_[base + w].lru < old_lru) ++ip_table_[base + w].lru;
    }
    ip_table_[base + way].lru = 0u;
  }

  size_t pick_filter_victim(size_t set) const {
    const size_t base = set * kFilterWays;
    size_t best_w = 0;
    uint8_t best_lru = 0;
    for (size_t w = 0; w < kFilterWays; ++w) {
      if ((filter_[base + w].tag_flags & kFilterValidBit) == 0u) return w;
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

  static inline void record_ip_issue(IpEntry& e) {
    if (e.issued_cnt < 255u) ++e.issued_cnt;
    if (e.issued_cnt >= 32u) {
      e.issued_cnt >>= 1;
      e.useful_cnt >>= 1;
    }
  }

  static inline void credit_ip_hit(IpEntry& e) {
    if (e.useful_cnt < 255u) ++e.useful_cnt;
    if (e.issued_cnt >= 32u || e.useful_cnt >= 32u) {
      e.issued_cnt >>= 1;
      e.useful_cnt >>= 1;
    }
  }

  void check_demand_hit(uint64_t line_addr) {
    const size_t set = static_cast<size_t>(line_addr & 0xFu);
    const uint32_t tag = static_cast<uint32_t>((line_addr >> 4) & kFilterTagMask);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      FilterEntry& f = filter_[base + w];
      if ((f.tag_flags & kFilterValidBit) != 0u && (f.tag_flags & kFilterTagMask) == tag) {
        if ((f.tag_flags & kFilterHitBit) == 0u) {
          f.tag_flags |= kFilterHitBit;
          if (useful_win_ < 1023u) ++useful_win_;
          if (f.ip_idx < kIpEntries && (ip_table_[f.ip_idx].ip_tag & kIpValidBit) != 0u) {
            credit_ip_hit(ip_table_[f.ip_idx]);
          }
        }
        break;
      }
    }
  }

  void filter_insert(uint64_t pf_line, uint8_t ip_idx, bool fill_l1) {
    const size_t set = static_cast<size_t>(pf_line & 0xFu);
    const uint32_t tag = static_cast<uint32_t>((pf_line >> 4) & kFilterTagMask);
    const uint8_t iidx = static_cast<uint8_t>(ip_idx & 0x3Fu);
    const size_t base = set * kFilterWays;

    for (size_t w = 0; w < kFilterWays; ++w) {
      FilterEntry& f = filter_[base + w];
      if ((f.tag_flags & kFilterValidBit) != 0u && (f.tag_flags & kFilterTagMask) == tag) {
        f.ip_idx = iidx;
        if (fill_l1) f.fill_l1 = 1u;
        touch_filter_lru(set, w);
        return;
      }
    }

    const size_t victim_way = pick_filter_victim(set);
    FilterEntry& victim = filter_[base + victim_way];
    if ((victim.tag_flags & kFilterValidBit) != 0u) {
      if ((victim.tag_flags & kFilterHitBit) == 0u && unused_win_ < 1023u) {
        ++unused_win_;
      }
      ++epoch_evicts_;
      if (epoch_evicts_ >= 128u) {
        const uint32_t total = static_cast<uint32_t>(useful_win_) + static_cast<uint32_t>(unused_win_);
        if (total < 8u) {
          acc_level_ = 2u;
        } else if (static_cast<uint32_t>(useful_win_) * 4u < total) {
          acc_level_ = 0u;
        } else if (static_cast<uint32_t>(useful_win_) * 2u < total) {
          acc_level_ = 1u;
        } else {
          acc_level_ = 2u;
        }
        useful_win_ >>= 1;
        unused_win_ >>= 1;
        epoch_evicts_ = 0u;
      }
    }

    victim.tag_flags = kFilterValidBit | tag;
    victim.ip_idx = iidx;
    victim.fill_l1 = fill_l1 ? 1u : 0u;
    victim.pad = 0u;
    touch_filter_lru(set, victim_way);
  }

  std::array<IpEntry, kIpEntries> ip_table_{};         // 768 B
  std::array<FilterEntry, kFilterEntries> filter_{};   // 512 B
  uint16_t useful_win_ = 16;                           // 2 B
  uint16_t unused_win_ = 8;                            // 2 B
  uint16_t epoch_evicts_ = 0;                          // 2 B
  uint16_t bw_ema_q4_ = 0;                             // 2 B
  uint8_t acc_level_ = 2;                              // 1 B
  std::array<uint8_t, 7> pad_{};                       // 7 B
};

static_assert(sizeof(L1dVPageIpBridge) == L1dVPageIpBridge::STORAGE_BYTES,
              "L1dVPageIpBridge hardware storage must be exactly 1,296 bytes");

} // namespace agent_l1d_ns
