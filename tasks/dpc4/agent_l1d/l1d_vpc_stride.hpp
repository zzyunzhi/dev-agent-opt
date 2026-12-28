#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "address.h"
#include "berti_params.h"
#include "champsim.h"

namespace agent_l1d_ns {

// Virtual PC-Stride & 2-Delta Cross-Page Lookahead Prefetcher for L1D.
// 100% per-core member state, fixed-size std::array tables, O(1) hot path,
// zero heap allocation, zero mutable static/global state.
class L1dVpcStride {
public:
  // Table 1: 32 sets x 4 ways = 128 entries, 80 bits/entry = 10,240 bits (1,280 B)
  static constexpr std::size_t kSets = 32;
  static constexpr std::size_t kWays = 4;
  static constexpr std::size_t kEntries = kSets * kWays;
  static constexpr std::size_t kEntryBits = 1 + 2 + 11 + 37 + 10 + 8 + 3 + 2 + 1 + 3 + 2;  // 80 bits

  // Table 2: 16 sets x 2 ways = 32 entries, 23 bits/entry + 16 LRU bits = 752 bits (94 B)
  static constexpr std::size_t kFilterSets = 16;
  static constexpr std::size_t kFilterWays = 2;
  static constexpr std::size_t kFilterEntries = kFilterSets * kFilterWays;
  static constexpr std::size_t kFilterEntryBits = 1 + 1 + 14 + 7;  // 23 bits
  static constexpr std::size_t kFilterLruBits = kFilterSets;       // 16 bits

  // Global Epoch & BW Registers: 10 + 10 + 9 + 2 + 2 + 8 + 4 = 45 bits
  static constexpr std::size_t kGlobalRegBits = 10 + 10 + 9 + 2 + 2 + 8 + 4;  // 45 bits

  static constexpr std::size_t STORAGE_BITS =
      kEntries * kEntryBits + kFilterEntries * kFilterEntryBits + kFilterLruBits + kGlobalRegBits;
  static constexpr std::size_t STORAGE_BYTES = (STORAGE_BITS + 7) / 8;

  static_assert(kEntryBits == 80, "Table 1 entry width mismatch");
  static_assert(kFilterEntryBits == 23, "Table 2 entry width mismatch");
  static_assert(STORAGE_BITS == 11037, "L1dVpcStride bit accounting mismatch");
  static_assert(STORAGE_BYTES == 1380, "L1dVpcStride byte accounting mismatch");

  L1dVpcStride() { reset(); }

  void reset() {
    for (std::size_t s = 0; s < kSets; ++s) {
      for (std::size_t w = 0; w < kWays; ++w) {
        auto& e = table_[s * kWays + w];
        e = Entry{};
        e.lru = static_cast<uint8_t>(w);
        e.useful = 2u;
      }
    }
    for (std::size_t s = 0; s < kFilterSets; ++s) {
      for (std::size_t w = 0; w < kFilterWays; ++w) {
        filter_[s][w] = FilterEntry{};
      }
      filter_lru_[s] = 0u;
    }
    epoch_useful_ = 8u;
    epoch_unused_ = 4u;
    epoch_evicts_ = 0u;
    acc_mode_ = 2u;
    decay_epoch_ = 0u;
    bw_ema_ = 0u;
    access_div_ = 0u;
  }

  template <typename CacheT, typename ExternalFilterFn>
  void on_access(uint64_t addr, uint64_t ip, bool is_prefetch, uint8_t dram_bw,
                 bool berti_high_conf_active, uint64_t berti_pf_line,
                 uint64_t curr_page_u_vector, CacheT* intern,
                 std::size_t& pq_occupancy, std::size_t pq_size,
                 ExternalFilterFn&& ext_filter_contains) {
    if (is_prefetch || intern == nullptr) {
      return;
    }

    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
    const uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
    const uint8_t clamped_bw = std::min<uint8_t>(dram_bw, 15u);

    // 1. Update BW EMA every 16 demand accesses (4.4 fixed-point in 8 bits).
    access_div_ = static_cast<uint8_t>((access_div_ + 1u) & 0xFu);
    if (access_div_ == 0u) {
      const uint16_t sample = static_cast<uint16_t>(static_cast<uint16_t>(clamped_bw) << 4);
      bw_ema_ = static_cast<uint8_t>((static_cast<uint16_t>(bw_ema_) * 3u + sample) >> 2);
    }

    // 2. Feedback probe on Table 2 (recent-prefetch dedup & credit filter).
    probe_filter_hit(line_addr);

    // 3. PC Table lookup (32 sets x 4 ways).
    const std::size_t set = static_cast<std::size_t>(((ip >> 2) ^ (ip >> 9)) & 0x1Fu);
    const uint16_t pc_tag = static_cast<uint16_t>(((ip >> 7) ^ (ip >> 21)) & 0x7FFu);
    const std::size_t base = set * kWays;

    std::size_t way = kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
      if (table_[base + w].valid && table_[base + w].pc_tag == pc_tag) {
        way = w;
        break;
      }
    }

    const uint64_t line_lo = line_addr & kLineLoMask;

    if (way == kWays) {
      // Allocate invalid way or LRU way.
      std::size_t victim = 0;
      uint8_t max_lru = 0;
      bool found_invalid = false;
      for (std::size_t w = 0; w < kWays; ++w) {
        if (!table_[base + w].valid) {
          victim = w;
          found_invalid = true;
          break;
        }
        if (table_[base + w].lru >= max_lru) {
          max_lru = table_[base + w].lru;
          victim = w;
        }
      }
      (void)found_invalid;
      auto& ne = table_[base + victim];
      const uint8_t prev_lru = ne.lru;
      ne = Entry{};
      ne.valid = 1u;
      ne.lru = prev_lru;
      ne.pc_tag = pc_tag;
      ne.last_line_lo = line_lo;
      ne.useful = 2u;
      touch_lru(base, victim);
      return;
    }

    auto& e = table_[base + way];

    // Exact signed 37-bit virtual line-address delta.
    const uint64_t raw = (line_lo - e.last_line_lo) & kLineLoMask;
    const int64_t diff = (raw >= kLineLoSignBit)
                             ? (static_cast<int64_t>(raw) - static_cast<int64_t>(1ULL << 37))
                             : static_cast<int64_t>(raw);
    e.last_line_lo = line_lo;
    touch_lru(base, way);

    // Intra-line repeat hit: do not disturb stride, confidence, or frontier.
    if (diff == 0) {
      return;
    }

    // Out-of-range jump (beyond signed 10-bit [-512, +511] cache lines = +/- 8 pages).
    if (diff < -512 || diff > 511) {
      if (e.conf1 > 0u) {
        --e.conf1;
      }
      e.conf2 = 0u;
      e.pf_ahead = 0u;
      return;
    }

    // 4. Core 2-Delta & Constant-Stride State Machine with Outlier Hysteresis.
    if (e.phase == 1u && e.stride2 != 0 && e.stride2 != e.stride1 && diff == e.stride1) {
      // Completes 2-delta alternation (stride2 -> stride1).
      if (e.conf2 < 3u) {
        ++e.conf2;
      }
      e.phase = 0u;
      if (e.pf_ahead > 0u) {
        --e.pf_ahead;
      }
    } else if (e.phase == 0u && diff == e.stride1) {
      // True constant-stride match.
      if (e.conf1 < 7u) {
        ++e.conf1;
      }
      if (e.conf2 > 0u) {
        --e.conf2;
      }
      if (e.conf1 >= 3u) {
        e.stride2 = 0;
      }
      if (e.pf_ahead > 0u) {
        --e.pf_ahead;
      }
    } else if (e.phase == 0u && e.stride2 != 0 && diff == e.stride2) {
      // Enters/continues 2-delta alternation (stride1 -> stride2).
      if (e.conf2 < 3u) {
        ++e.conf2;
      }
      e.phase = 1u;
      if (e.conf1 > 1u) {
        --e.conf1;
      }
      if (e.pf_ahead > 0u) {
        --e.pf_ahead;
      }
    } else {
      // Mismatch.
      if (e.conf1 >= 2u) {
        // Hysteresis: retain stride1, attenuate conf1, record candidate stride2.
        e.conf1 = static_cast<uint8_t>((e.conf1 >= 4u) ? (e.conf1 - 1u) : (e.conf1 - 2u));
        if (diff >= -128 && diff <= 127) {
          e.stride2 = static_cast<int16_t>(diff);
          e.phase = 1u;
        } else {
          e.stride2 = 0;
          e.phase = 0u;
        }
        e.conf2 = 0u;
        e.pf_ahead = 0u;
      } else {
        // Low confidence: promote new delta to stride1, save old stride1 as stride2 if in 8-bit range.
        e.stride2 = (e.stride1 >= -128 && e.stride1 <= 127) ? e.stride1 : static_cast<int16_t>(0);
        e.stride1 = static_cast<int16_t>(diff);
        e.conf1 = 1u;
        e.conf2 = 0u;
        e.phase = 0u;
        e.pf_ahead = 0u;
      }
    }

    // 5. Timeliness-Aware, Residual-Safe, BW-Gated Emission.
    const uint8_t bw = std::max<uint8_t>(clamped_bw, static_cast<uint8_t>(bw_ema_ >> 4));
    const int abs_s1 = (e.stride1 < 0) ? -static_cast<int>(e.stride1) : static_cast<int>(e.stride1);

    const uint8_t const_min_conf = (bw >= 9u || abs_s1 >= 64 || acc_mode_ <= 1u) ? 3u : 2u;
    const bool const_ready = (e.stride1 != 0 && e.conf1 >= const_min_conf);
    const bool alt_ready = (!const_ready && e.conf2 >= 2u && bw <= 10u && e.stride1 != 0 && e.stride2 != 0);

    if (!const_ready && !alt_ready) {
      return;
    }

    const bool proven_stream = (const_ready && e.conf1 >= 6u && e.useful == 3u && acc_mode_ == 2u);
    const bool strong_stream = (const_ready && e.conf1 >= 5u && e.useful >= 2u && acc_mode_ == 2u);

    int target_depth = 0;
    if (const_ready && e.conf1 >= 4u) {
      if (bw <= 6u) {
        if (strong_stream) {
          target_depth = (abs_s1 <= 8) ? 7 : 5;
        } else {
          target_depth = (abs_s1 <= 8) ? 6 : 4;
        }
      } else if (bw <= 9u) {
        target_depth = (strong_stream && abs_s1 <= 8) ? 5 : 3;
      } else if (bw <= 12u) {
        if (proven_stream) {
          target_depth = 3;
        } else if (e.useful >= 2u && acc_mode_ >= 1u) {
          target_depth = 2;
        } else if (e.conf1 >= 6u && acc_mode_ >= 1u) {
          target_depth = 1;
        } else {
          target_depth = 0;
        }
      } else {
        target_depth = proven_stream ? 2 : 0;
      }
    } else {
      // Medium-confidence constant stride (conf1 == 2..3) or 2-delta alternating mode.
      if (bw <= 6u) {
        target_depth = 2;
      } else if (bw <= 9u) {
        target_depth = 1;
      } else {
        target_depth = 0;
      }
    }

    // Per-PC and global accuracy safety throttling.
    if (e.useful == 0u) {
      target_depth = (bw <= 5u && const_ready && e.conf1 >= 5u) ? 1 : 0;
    }
    if (acc_mode_ == 1u) {
      if (bw > 9u) {
        target_depth = 0;
      } else {
        const int cap = (e.useful == 3u && e.conf1 >= 5u && bw <= 6u) ? 3 : 2;
        target_depth = std::min(target_depth, cap);
      }
    } else if (acc_mode_ == 0u) {
      target_depth = (bw <= 7u) ? std::min(target_depth, 1) : 0;
    }
    if (target_depth <= 0) {
      return;
    }

    const bool fill_l1 =
        (acc_mode_ >= 2u && (e.conf1 >= 4u || e.conf2 >= 3u) && e.useful >= 2u && (bw <= 10u || proven_stream)) ||
        (acc_mode_ == 1u && (e.conf1 >= 5u || e.conf2 >= 3u) && e.useful == 3u && bw <= 8u);
    const uint8_t entry_idx = static_cast<uint8_t>(base + way);
    int issued_this_access = 0;

    // Non-redundant frontier lookahead loop (<= 2 prefetches per demand).
    for (int k = static_cast<int>(e.pf_ahead) + 1; k <= target_depth && issued_this_access < 2; ++k) {
      int64_t total_delta = 0;
      if (const_ready) {
        total_delta = static_cast<int64_t>(k) * static_cast<int64_t>(e.stride1);
      } else {
        const int64_t d_first = (e.phase == 0u) ? static_cast<int64_t>(e.stride2) : static_cast<int64_t>(e.stride1);
        const int64_t d_second = (e.phase == 0u) ? static_cast<int64_t>(e.stride1) : static_cast<int64_t>(e.stride2);
        total_delta = static_cast<int64_t>((k + 1) / 2) * d_first + static_cast<int64_t>(k / 2) * d_second;
      }

      if (total_delta == 0) {
        e.pf_ahead = static_cast<uint8_t>(k);
        continue;
      }

      // Virtual address safety checks (no underflow/overflow, non-zero page, matching upper bits).
      uint64_t pf_line = 0;
      if (total_delta > 0) {
        const uint64_t pos = static_cast<uint64_t>(total_delta);
        if (pos > (UINT64_MAX - line_addr)) {
          break;
        }
        pf_line = line_addr + pos;
      } else {
        const uint64_t neg = static_cast<uint64_t>(-total_delta);
        if (neg > line_addr) {
          break;
        }
        pf_line = line_addr - neg;
      }

      const uint64_t pf_page = pf_line >> L1D_PAGE_BLOCKS_BITS;
      const uint64_t pf_offset = pf_line & L1D_PAGE_OFFSET_MASK;
      if (pf_page == 0u || (pf_line >> 52) != (line_addr >> 52)) {
        break;
      }
      if (!intern->virtual_prefetch && pf_page != page_addr) {
        continue;
      }

      // Strict orthogonality & residual deduplication with Berti + recent-prefetch filter.
      const bool covered_by_berti_pf = (berti_pf_line != 0u && pf_line == berti_pf_line);
      const bool covered_by_curr_page =
          (pf_page == page_addr && (((1ULL << pf_offset) & curr_page_u_vector) != 0u));
      const bool covered_by_filter = filter_contains(pf_line) || ext_filter_contains(pf_line);
      const bool yield_unit_to_berti =
          (berti_high_conf_active && const_ready && abs_s1 == 1 && pf_page == page_addr);

      if (covered_by_berti_pf || covered_by_curr_page || covered_by_filter || yield_unit_to_berti) {
        e.pf_ahead = static_cast<uint8_t>(k);
        continue;
      }

      if (pq_occupancy >= pq_size) {
        break;
      }

      const bool accepted = intern->prefetch_line(champsim::address{pf_line << LOG2_BLOCK_SIZE}, fill_l1, 0);
      if (accepted) {
        ++pq_occupancy;
        filter_insert(pf_line, entry_idx);
        e.pf_ahead = static_cast<uint8_t>(k);
        ++issued_this_access;
      } else {
        break;
      }
    }
  }

private:
  static constexpr uint64_t kLineLoMask = (1ULL << 37) - 1ULL;
  static constexpr uint64_t kLineLoSignBit = 1ULL << 36;

  struct Entry {
    uint64_t last_line_lo = 0;  // 37 bits
    uint16_t pc_tag = 0;        // 11 bits
    int16_t stride1 = 0;        // 10 bits (signed -512..+511)
    int16_t stride2 = 0;        // 8 bits  (signed -128..+127)
    uint8_t valid = 0;          // 1 bit
    uint8_t lru = 0;            // 2 bits  (0..3)
    uint8_t conf1 = 0;          // 3 bits  (0..7)
    uint8_t conf2 = 0;          // 2 bits  (0..3)
    uint8_t phase = 0;          // 1 bit   (0..1)
    uint8_t pf_ahead = 0;       // 3 bits  (0..7)
    uint8_t useful = 2;         // 2 bits  (0..3)
  };

  struct FilterEntry {
    uint16_t line_tag = 0;  // 14 bits
    uint8_t valid = 0;      // 1 bit
    uint8_t hit = 0;        // 1 bit
    uint8_t pc_idx = 0;     // 7 bits (0..127)
  };

  static std::size_t filter_set(uint64_t line_addr) {
    return static_cast<std::size_t>((line_addr ^ (line_addr >> 4) ^ (line_addr >> 6) ^ (line_addr >> 10)) & 0xFu);
  }

  static uint16_t filter_tag(uint64_t line_addr) {
    return static_cast<uint16_t>(((line_addr >> 4) ^ (line_addr >> 18)) & 0x3FFFu);
  }

  void touch_lru(std::size_t base, std::size_t way) {
    const uint8_t old_lru = table_[base + way].lru;
    for (std::size_t w = 0; w < kWays; ++w) {
      if (table_[base + w].lru < old_lru) {
        ++table_[base + w].lru;
      }
    }
    table_[base + way].lru = 0u;
  }

  void probe_filter_hit(uint64_t line_addr) {
    const std::size_t fset = filter_set(line_addr);
    const uint16_t ftag = filter_tag(line_addr);
    for (std::size_t w = 0; w < kFilterWays; ++w) {
      auto& f = filter_[fset][w];
      if (f.valid && f.line_tag == ftag) {
        if (!f.hit) {
          f.hit = 1u;
          if (epoch_useful_ < 1023u) {
            ++epoch_useful_;
          }
          auto& owner = table_[f.pc_idx & 0x7Fu];
          if (owner.valid && owner.useful < 3u) {
            ++owner.useful;
          }
        }
        return;
      }
    }
  }

  bool filter_contains(uint64_t pf_line) const {
    const std::size_t fset = filter_set(pf_line);
    const uint16_t ftag = filter_tag(pf_line);
    for (std::size_t w = 0; w < kFilterWays; ++w) {
      const auto& f = filter_[fset][w];
      if (f.valid && f.line_tag == ftag) {
        return true;
      }
    }
    return false;
  }

  void filter_insert(uint64_t pf_line, uint8_t entry_idx) {
    const std::size_t fset = filter_set(pf_line);
    const uint16_t ftag = filter_tag(pf_line);

    std::size_t victim_way = 0;
    if (!filter_[fset][0].valid) {
      victim_way = 0;
    } else if (!filter_[fset][1].valid) {
      victim_way = 1;
    } else {
      victim_way = static_cast<std::size_t>(filter_lru_[fset] & 1u);
    }

    auto& v = filter_[fset][victim_way];
    if (v.valid) {
      if (!v.hit) {
        if (epoch_unused_ < 1023u) {
          ++epoch_unused_;
        }
        if ((epoch_evicts_ & 1u) != 0u || acc_mode_ <= 1u) {
          auto& owner = table_[v.pc_idx & 0x7Fu];
          if (owner.valid && owner.useful > 0u) {
            --owner.useful;
          }
        }
      }
      ++epoch_evicts_;
      if (epoch_evicts_ >= 256u) {
        const uint32_t total = static_cast<uint32_t>(epoch_useful_) + static_cast<uint32_t>(epoch_unused_);
        if (total > 0u) {
          const uint32_t u = static_cast<uint32_t>(epoch_useful_);
          if (u * 4u < total) {
            acc_mode_ = 0u;  // < 25%
          } else if (u * 2u < total) {
            acc_mode_ = 1u;  // 25% .. < 50%
          } else {
            acc_mode_ = 2u;  // >= 50%
          }
        }
        epoch_useful_ >>= 1;
        epoch_unused_ >>= 1;
        epoch_evicts_ = 0u;
        decay_epoch_ = static_cast<uint8_t>((decay_epoch_ + 1u) & 3u);
        if (decay_epoch_ == 0u) {
          for (auto& ent : table_) {
            if (ent.valid && ent.useful == 0u) {
              ent.useful = 1u;
            }
          }
        }
      }
    }

    v.valid = 1u;
    v.hit = 0u;
    v.line_tag = ftag;
    v.pc_idx = static_cast<uint8_t>(entry_idx & 0x7Fu);
    filter_lru_[fset] = static_cast<uint8_t>(1u - victim_way);
  }

  std::array<Entry, kEntries> table_{};
  std::array<std::array<FilterEntry, kFilterWays>, kFilterSets> filter_{};
  std::array<uint8_t, kFilterSets> filter_lru_{};

  uint16_t epoch_useful_ = 8u;  // 10 bits
  uint16_t epoch_unused_ = 4u;  // 10 bits
  uint16_t epoch_evicts_ = 0u;  // 9 bits
  uint8_t acc_mode_ = 2u;       // 2 bits
  uint8_t decay_epoch_ = 0u;    // 2 bits
  uint8_t bw_ema_ = 0u;         // 8 bits (4.4 fixed-point)
  uint8_t access_div_ = 0u;     // 4 bits
};

}  // namespace agent_l1d_ns
