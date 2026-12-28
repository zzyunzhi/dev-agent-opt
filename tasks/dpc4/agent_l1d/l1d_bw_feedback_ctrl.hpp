#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l1d_ns {

enum class BertiTier : uint8_t {
  NONE = 0,
  IP_MED = 1,
  PG_MED = 2,
  CURR_BERTI = 3,
  IP_EXACT = 4,
  PGO_EXACT = 5
};

struct SteadyDecision {
  bool allow = false;
  bool fill_l1 = false;
};

// Closed-loop DRAM-BW, global-accuracy, L1D-miss-pressure, and per-IP
// usefulness feedback controller for Berti L1D prefetching.
// 100% per-core fixed-size hardware state, zero heap allocation, O(1) hot path.
class L1dBwFeedbackCtrl {
public:
  static constexpr size_t kIpEntries = 256;
  static constexpr size_t kAttrSets = 16;
  static constexpr size_t kAttrWays = 4;
  static constexpr uint16_t kEpochLen = 4096;

  // Exact bit-level hardware storage accounting:
  //   Table 1 (Per-IP Usefulness):    256 * (4 good + 4 bad) = 2,048 bits (256 B)
  //   Table 2 (IP-Attribution Filter): 64 * (1 valid + 1 used + 2 lru + 12 tag + 8 ip_idx) = 1,536 bits (192 B)
  //   Global Epoch / BW Registers:     8 bw_ema + 12 epoch_demands + 12 epoch_misses
  //                                  + 11 epoch_useful + 11 epoch_unused + 11 epoch_pf_fills
  //                                  + 2 global_acc_tier + 2 l1d_miss_pressure
  //                                  + 8 decay_cursor + 4 access_div = 81 bits
  static constexpr size_t STORAGE_BITS =
      kIpEntries * 8u + (kAttrSets * kAttrWays) * 24u + 81u;
  static constexpr size_t STORAGE_BYTES = (STORAGE_BITS + 7u) / 8u;
  static_assert(STORAGE_BITS == 3665u, "Unexpected L1dBwFeedbackCtrl bit count");
  static_assert(STORAGE_BYTES == 459u, "Unexpected L1dBwFeedbackCtrl byte count");

  L1dBwFeedbackCtrl() { reset(); }

  void reset() {
    for (auto& e : ip_table_) {
      e.good = 4u;
      e.bad = 2u;
    }
    for (auto& set_ways : attr_table_) {
      for (size_t w = 0; w < kAttrWays; ++w) {
        set_ways[w].valid = 0u;
        set_ways[w].used = 0u;
        set_ways[w].lru = static_cast<uint8_t>(w);
        set_ways[w].line_tag = 0u;
        set_ways[w].issuer_ip_idx = 0u;
      }
    }
    bw_ema_ = 0u;
    epoch_demands_ = 0u;
    epoch_misses_ = 0u;
    epoch_useful_ = 0u;
    epoch_unused_ = 0u;
    epoch_pf_fills_ = 0u;
    global_acc_tier_ = 2u;
    l1d_miss_pressure_ = 1u;
    decay_cursor_ = 0u;
    access_div_ = 0u;
  }

  void on_operate(uint64_t line_addr, bool cache_hit, bool useful_prefetch,
                  bool is_prefetch, uint8_t dram_bw) {
    (void)useful_prefetch;
    if (is_prefetch) return;

    const uint8_t bw = clamp_bw(dram_bw);
    access_div_ = static_cast<uint8_t>((access_div_ + 1u) & 0xFu);
    if (access_div_ == 0u) {
      const uint32_t cur_fp = static_cast<uint32_t>(bw) << 4;
      bw_ema_ = static_cast<uint8_t>((static_cast<uint32_t>(bw_ema_) * 3u + cur_fp + 2u) >> 2);
    }

    const uint16_t next_demands = static_cast<uint16_t>(epoch_demands_ + 1u);
    if (!cache_hit && epoch_misses_ < 4095u) {
      ++epoch_misses_;
    }

    // Probe attribution filter on demand: captures both timely L1D prefetch hits
    // and late in-flight MSHR hits (evicted unused lines were already cleared in on_fill).
    const size_t set = attr_set(line_addr);
    const uint16_t tag = attr_tag(line_addr);
    auto& ways = attr_table_[set];
    for (size_t w = 0; w < kAttrWays; ++w) {
      if (ways[w].valid && ways[w].line_tag == tag) {
        if (!ways[w].used) {
          ways[w].used = 1u;
          credit_good(ways[w].issuer_ip_idx);
          if (epoch_useful_ < 2047u) ++epoch_useful_;
        }
        touch_lru(ways, w);
        break;
      }
    }

    if (next_demands >= kEpochLen) {
      const uint32_t miss_pct_x100 = (static_cast<uint32_t>(epoch_misses_) * 100u) / kEpochLen;
      if (miss_pct_x100 < 5u) {
        l1d_miss_pressure_ = 0u;
      } else if (miss_pct_x100 < 15u) {
        l1d_miss_pressure_ = 1u;
      } else if (miss_pct_x100 < 35u) {
        l1d_miss_pressure_ = 2u;
      } else {
        l1d_miss_pressure_ = 3u;
      }

      const uint32_t total_pf =
          static_cast<uint32_t>(epoch_useful_) + static_cast<uint32_t>(epoch_unused_);
      if (total_pf >= 16u) {
        const uint32_t u = epoch_useful_;
        if (u * 20u < total_pf * 7u) {
          global_acc_tier_ = 0u; // < 35%
        } else if (u * 20u < total_pf * 11u) {
          global_acc_tier_ = 1u; // 35..55%
        } else if (u * 5u < total_pf * 4u) {
          global_acc_tier_ = 2u; // 55..80%
        } else {
          global_acc_tier_ = 3u; // >= 80%
        }
      }

      // Gentle long-horizon per-IP recovery (32 entries per epoch -> full table every 8 epochs).
      for (size_t i = 0; i < 32u; ++i) {
        const size_t idx = (static_cast<size_t>(decay_cursor_) + i) & (kIpEntries - 1u);
        auto& e = ip_table_[idx];
        if (e.bad > e.good && e.bad > 2u) {
          --e.bad;
        }
      }
      decay_cursor_ = static_cast<uint8_t>((decay_cursor_ + 32u) & 0xFFu);

      epoch_demands_ = 0u;
      epoch_misses_ = 0u;
      epoch_pf_fills_ = 0u;
      epoch_useful_ >>= 1;
      epoch_unused_ >>= 1;
    } else {
      epoch_demands_ = next_demands;
    }
  }

  void on_fill(uint64_t evicted_addr, bool is_prefetch, unsigned log2_block_size = 6u) {
    if (is_prefetch && epoch_pf_fills_ < 2047u) {
      ++epoch_pf_fills_;
    }
    if (evicted_addr == 0u) return;

    const uint64_t ev_line = evicted_addr >> log2_block_size;
    const size_t set = attr_set(ev_line);
    const uint16_t tag = attr_tag(ev_line);
    auto& ways = attr_table_[set];
    for (size_t w = 0; w < kAttrWays; ++w) {
      if (ways[w].valid && ways[w].line_tag == tag) {
        if (!ways[w].used) {
          credit_bad(ways[w].issuer_ip_idx);
          if (epoch_unused_ < 2047u) ++epoch_unused_;
        }
        ways[w].valid = 0u;
        break;
      }
    }
  }

  void on_l1_prefetch_issued(uint64_t pf_line_addr, uint64_t ip) {
    const size_t set = attr_set(pf_line_addr);
    const uint16_t tag = attr_tag(pf_line_addr);
    const uint8_t idx = ip_index(ip);
    auto& ways = attr_table_[set];

    // Update in-place if this line is already tracked.
    for (size_t w = 0; w < kAttrWays; ++w) {
      if (ways[w].valid && ways[w].line_tag == tag) {
        ways[w].issuer_ip_idx = idx;
        ways[w].used = 0u;
        touch_lru(ways, w);
        return;
      }
    }

    // Victim preference: invalid way -> LRU already-used way -> LRU unused way.
    size_t victim = kAttrWays;
    uint8_t best_lru = 0u;
    for (size_t w = 0; w < kAttrWays; ++w) {
      if (!ways[w].valid) {
        if (victim == kAttrWays || ways[w].lru >= best_lru) {
          victim = w;
          best_lru = ways[w].lru;
        }
      }
    }
    if (victim == kAttrWays) {
      for (size_t w = 0; w < kAttrWays; ++w) {
        if (ways[w].used) {
          if (victim == kAttrWays || ways[w].lru >= best_lru) {
            victim = w;
            best_lru = ways[w].lru;
          }
        }
      }
    }
    if (victim == kAttrWays) {
      victim = 0u;
      best_lru = ways[0].lru;
      for (size_t w = 1; w < kAttrWays; ++w) {
        if (ways[w].lru > best_lru) {
          victim = w;
          best_lru = ways[w].lru;
        }
      }
      credit_bad(ways[victim].issuer_ip_idx);
      if (epoch_unused_ < 2047u) ++epoch_unused_;
    }

    ways[victim].valid = 1u;
    ways[victim].used = 0u;
    ways[victim].line_tag = tag;
    ways[victim].issuer_ip_idx = idx;
    touch_lru(ways, victim);
  }

  // Policy A: Dynamic burst cap & burst fill level.
  int burst_cap(BertiTier tier, uint64_t ip, int b, uint8_t dram_bw, int max_burst_limit) const {
    const uint8_t eff_bw = effective_bw(dram_bw);
    const bool ip_good = ip_is_good(ip);
    const bool ip_polluting = ip_is_polluting(ip);

    if (b == 0) {
      if (eff_bw >= 8u || global_acc_tier_ <= 1u || ip_polluting || !ip_good) return 0;
      if (eff_bw >= 5u) return std::min<int>(2, max_burst_limit);
      return max_burst_limit;
    }

    const bool exact = (tier == BertiTier::PGO_EXACT || tier == BertiTier::IP_EXACT);

    // Directed burst (b != 0)
    if (eff_bw <= 6u) {
      if (exact && global_acc_tier_ == 3u && ip_good) {
        return std::max<int>(5, max_burst_limit);
      }
      if (global_acc_tier_ >= 2u && !ip_polluting) return max_burst_limit;
      if (ip_polluting || global_acc_tier_ == 0u) return 1;
      return std::min<int>(2, max_burst_limit);
    }
    if (eff_bw <= 9u) {
      if (exact && global_acc_tier_ == 3u && ip_good) {
        return std::max<int>(4, max_burst_limit);
      }
      if (global_acc_tier_ >= 2u && !ip_polluting) {
        return max_burst_limit;
      }
      if (ip_polluting || global_acc_tier_ == 0u) return 0;
      return 1;
    }
    if (eff_bw <= 12u) {
      if (exact && global_acc_tier_ == 3u && ip_good) {
        return max_burst_limit;
      }
      if (global_acc_tier_ >= 2u && !ip_polluting) {
        return std::min<int>(2, max_burst_limit);
      }
      return 0;
    }
    // eff_bw >= 13
    if (exact && global_acc_tier_ == 3u && ip_good) {
      return std::min<int>(2, max_burst_limit);
    }
    return 0;
  }

  bool burst_fill_l1(uint64_t ip) const {
    return !(ip_is_polluting(ip) && (l1d_miss_pressure_ >= 2u || global_acc_tier_ <= 1u));
  }

  // Policy B: Steady-state emission & fill-level decision.
  SteadyDecision decide_steady(BertiTier tier, uint64_t ip, uint8_t dram_bw,
                               std::size_t pq_occ, std::size_t pq_size) const {
    if (pq_occ >= pq_size || tier == BertiTier::NONE) {
      return {false, false};
    }

    const uint8_t eff_bw = effective_bw(dram_bw);
    const bool ip_good = ip_is_good(ip);
    const bool ip_polluting = ip_is_polluting(ip);

    switch (tier) {
      case BertiTier::PGO_EXACT:
      case BertiTier::IP_EXACT: {
        if (ip_polluting) {
          if (eff_bw >= 9u || global_acc_tier_ == 0u ||
              (eff_bw >= 6u && global_acc_tier_ <= 1u)) {
            return {false, false};
          }
          const bool fill_l1 = (l1d_miss_pressure_ <= 1u && global_acc_tier_ >= 2u);
          return {true, fill_l1};
        }
        const bool suppress =
            (eff_bw >= 12u && global_acc_tier_ == 0u) ||
            (eff_bw >= 13u && global_acc_tier_ <= 1u && !ip_good);
        if (suppress) return {false, false};
        const bool fill_l1 = (global_acc_tier_ >= 2u || l1d_miss_pressure_ <= 1u);
        return {true, fill_l1};
      }
      case BertiTier::CURR_BERTI: {
        if (ip_polluting) {
          if (eff_bw >= 5u || global_acc_tier_ <= 1u) return {false, false};
          return {true, false};
        }
        if (global_acc_tier_ == 0u) {
          if (eff_bw >= 6u) return {false, false};
          return {true, false};
        }
        if (global_acc_tier_ == 1u) {
          if (eff_bw >= 9u || (eff_bw >= 7u && !ip_good)) return {false, false};
          const bool fill_l1 = (eff_bw <= 6u && ip_good && l1d_miss_pressure_ <= 1u);
          return {true, fill_l1};
        }
        // global_acc_tier_ >= 2
        const bool allow = (eff_bw <= 12u || (global_acc_tier_ == 3u && ip_good));
        if (!allow) return {false, false};
        const bool fill_l1 =
            (global_acc_tier_ == 3u && ip_good) || (eff_bw <= 10u && ip_good);
        return {true, fill_l1};
      }
      case BertiTier::PG_MED:
      case BertiTier::IP_MED: {
        if (ip_polluting || global_acc_tier_ == 0u) return {false, false};
        if (global_acc_tier_ == 1u) {
          if (tier == BertiTier::IP_MED || !ip_good || eff_bw >= 6u) {
            return {false, false};
          }
        }
        if (tier == BertiTier::IP_MED) {
          if (eff_bw >= 12u) return {false, false};
          if (eff_bw >= 10u && !(global_acc_tier_ == 3u && ip_good)) return {false, false};
        } else {
          if (eff_bw >= 13u && !(global_acc_tier_ == 3u && ip_good)) return {false, false};
          if (eff_bw >= 10u && !(global_acc_tier_ >= 2u && ip_good)) return {false, false};
        }
        const bool fill_l1 =
            (global_acc_tier_ == 3u && ip_good) ||
            (global_acc_tier_ >= 2u && ip_good && l1d_miss_pressure_ <= 1u);
        return {true, fill_l1};
      }
      case BertiTier::NONE:
      default:
        return {false, false};
    }
  }

  // Read-only telemetry queries for composition with other L1D specialists.
  uint8_t effective_bw(uint8_t dram_bw = 0u) const {
    const uint8_t bw = clamp_bw(dram_bw);
    const uint8_t ema_b = static_cast<uint8_t>(bw_ema_ >> 4);
    return (bw > ema_b) ? bw : ema_b;
  }

  uint8_t global_acc_tier() const { return global_acc_tier_; }

  uint8_t l1d_miss_pressure() const { return l1d_miss_pressure_; }

  bool ip_is_good(uint64_t ip) const {
    const auto& e = ip_table_[ip_index(ip)];
    return e.good >= e.bad;
  }

  bool ip_is_polluting(uint64_t ip) const {
    const auto& e = ip_table_[ip_index(ip)];
    return static_cast<uint16_t>(e.bad) >= static_cast<uint16_t>(e.good + 3u) &&
           static_cast<uint16_t>(e.bad) * 2u >= static_cast<uint16_t>(e.good) * 3u;
  }

private:
  struct IpEntry {
    uint8_t good; // 4 bits (0..15)
    uint8_t bad;  // 4 bits (0..15)
  };

  struct AttrEntry {
    uint8_t valid;         // 1 bit
    uint8_t used;          // 1 bit
    uint8_t lru;           // 2 bits (0..3)
    uint16_t line_tag;     // 12 bits
    uint8_t issuer_ip_idx; // 8 bits
  };

  static uint8_t clamp_bw(uint8_t dram_bw) {
    return (dram_bw > 15u) ? 15u : dram_bw;
  }

  static uint8_t ip_index(uint64_t ip) {
    return static_cast<uint8_t>(((ip >> 2) ^ (ip >> 10)) & 0xFFu);
  }

  // XOR with page low bits preserves conflict-free 16-line sequential spreading
  // while eliminating page-offset-0 set thrashing across concurrent pages.
  static size_t attr_set(uint64_t line_addr) {
    return static_cast<size_t>((line_addr ^ (line_addr >> 6)) & 0xFu);
  }

  static uint16_t attr_tag(uint64_t line_addr) {
    return static_cast<uint16_t>(((line_addr >> 4) ^ (line_addr >> 16)) & 0xFFFu);
  }

  static void touch_lru(std::array<AttrEntry, kAttrWays>& ways, size_t hit_w) {
    const uint8_t old_lru = ways[hit_w].lru;
    for (size_t w = 0; w < kAttrWays; ++w) {
      if (ways[w].lru < old_lru) {
        ++ways[w].lru;
      }
    }
    ways[hit_w].lru = 0u;
  }

  void credit_good(uint8_t idx) {
    auto& e = ip_table_[idx];
    if (e.good < 15u) ++e.good;
    if (e.good >= 15u) {
      e.good >>= 1;
      e.bad >>= 1;
    }
  }

  void credit_bad(uint8_t idx) {
    auto& e = ip_table_[idx];
    if (e.bad < 15u) ++e.bad;
    if (e.bad >= 15u) {
      e.good >>= 1;
      e.bad >>= 1;
    }
  }

  std::array<IpEntry, kIpEntries> ip_table_{};
  std::array<std::array<AttrEntry, kAttrWays>, kAttrSets> attr_table_{};

  uint8_t bw_ema_ = 0u;            // 8 bits (4.4 fixed-point)
  uint16_t epoch_demands_ = 0u;    // 12 bits (0..4095)
  uint16_t epoch_misses_ = 0u;     // 12 bits (0..4095)
  uint16_t epoch_useful_ = 0u;     // 11 bits (0..2047)
  uint16_t epoch_unused_ = 0u;     // 11 bits (0..2047)
  uint16_t epoch_pf_fills_ = 0u;   // 11 bits (0..2047)
  uint8_t global_acc_tier_ = 2u;   // 2 bits (0..3)
  uint8_t l1d_miss_pressure_ = 1u; // 2 bits (0..3)
  uint8_t decay_cursor_ = 0u;      // 8 bits (0..255)
  uint8_t access_div_ = 0u;        // 4 bits (0..15)
};

} // namespace agent_l1d_ns
