#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace agent_l1d_ns {

// Coordinated L1D Berti Accuracy & Cross-Level DRAM-BW Quota Guard (exact 330 B <= 512 B).
// Consumes the 0xA5-tagged LLC->L2C->L1D fair-share quota sideband from pf_metadata,
// verifies vanilla Berti prefetches with a 64-entry set-associative filter + 64-entry
// per-IP accuracy table, and dynamically gates Berti bursts, medium-conf lines, and
// intra-page single-line prefetches across FullBW, LimitBW, and 4C MC contention.
// 100% per-core fixed-size std::array state, O(1) hot path, zero heap/static mutable state.
class L1dBwAccGuard {
public:
  static constexpr size_t kFilterSets = 16;
  static constexpr size_t kFilterWays = 4;
  static constexpr size_t kFilterEntries = kFilterSets * kFilterWays;  // 64
  static constexpr size_t kIpEntries = 64;

  // Exact bit-level hardware accounting matching agent_l1d.h:
  // Table A (64 entries x 32 bits = 2,048 bits = 256 B):
  //   valid(1) + hit(1) + lru(2) + line_tag(22) + ip_idx(6) = 32 bits
  // Table B (64 entries x 8 bits = 512 bits = 64 B):
  //   useful(4) + useless(4) = 8 bits
  // Global Registers (73 bits):
  //   berti_useful(10) + berti_unused(10) + berti_evicts(8) + bw_ema(8)
  //   + llc_quota_tier(2) + is_4c_mode(1) + meta_valid(1) + meta_age(12)
  //   + hog_toggle(1) + decay_ctr(14) + probe_ctr(6) = 73 bits
  static constexpr size_t kFilterEntryBits = 1 + 1 + 2 + 22 + 6;
  static constexpr size_t kIpEntryBits = 4 + 4;
  static constexpr size_t kGlobalRegBits = 10 + 10 + 8 + 8 + 2 + 1 + 1 + 12 + 1 + 14 + 6;
  static constexpr size_t STORAGE_BITS =
      kFilterEntries * kFilterEntryBits + kIpEntries * kIpEntryBits + kGlobalRegBits;
  static constexpr size_t STORAGE_BYTES = (STORAGE_BITS + 7) / 8;

  static_assert(kFilterEntryBits == 32, "FilterEntry bit-width mismatch");
  static_assert(kIpEntryBits == 8, "IpEntry bit-width mismatch");
  static_assert(kGlobalRegBits == 73, "Global register bit-width mismatch");
  static_assert(STORAGE_BITS == 2633, "STORAGE_BITS mismatch");
  static_assert(STORAGE_BYTES == 330, "STORAGE_BYTES mismatch");
  static_assert(STORAGE_BYTES <= 512, "L1dBwAccGuard exceeds 512 B budget");

  struct BertiGate {
    uint8_t max_bursts;
    bool allow_med_conf;
    bool allow_intra_b;
    uint8_t eff_quota_tier;
    bool is_4c;
  };

  L1dBwAccGuard() noexcept { reset(); }

  void reset() noexcept {
    for (size_t s = 0; s < kFilterSets; ++s) {
      for (size_t w = 0; w < kFilterWays; ++w) {
        filter_[s * kFilterWays + w] = encode_lru_only(static_cast<uint8_t>(w));
      }
    }
    ip_stats_.fill(0u);
    berti_useful_ = 0u;
    berti_unused_ = 0u;
    berti_evicts_ = 0u;
    bw_ema_ = 0u;
    llc_quota_tier_ = 0u;
    is_4c_mode_ = false;
    meta_valid_ = false;
    meta_age_ = 0u;
    hog_toggle_ = 0u;
    decay_ctr_ = 0u;
    probe_ctr_ = 0u;
  }

  void observe_llc_metadata(uint32_t metadata_in) noexcept {
    if ((metadata_in >> 24) == 0xA5u) {
      llc_quota_tier_ = static_cast<uint8_t>((metadata_in >> 22) & 3u);
      is_4c_mode_ = ((metadata_in >> 21) & 1u) != 0u;
      meta_valid_ = true;
      meta_age_ = 0u;
    }
  }

  void on_demand(uint64_t line_addr, uint64_t /*ip*/, uint8_t dram_bw) noexcept {
    decay_ctr_ = static_cast<uint16_t>((decay_ctr_ + 1u) & 0x3FFFu);

    // Update 4.4 fixed-point DRAM BW EMA every 16 demands
    if ((decay_ctr_ & 0xFu) == 0u) {
      const uint16_t sample =
          static_cast<uint16_t>(static_cast<uint32_t>(std::min<uint8_t>(dram_bw, 15u)) << 4);
      bw_ema_ = static_cast<uint8_t>((static_cast<uint16_t>(bw_ema_) * 3u + sample) >> 2);
    }

    // Age LLC quota metadata; after 4096 demands without refresh, decay toward local BW tier
    if (meta_valid_) {
      if (meta_age_ < 4095u) {
        ++meta_age_;
      } else {
        const uint8_t eff_bw = std::max<uint8_t>(dram_bw, static_cast<uint8_t>(bw_ema_ >> 4));
        const uint8_t local_tier =
            (eff_bw <= 7u) ? 0u : (eff_bw <= 10u) ? 1u : (eff_bw <= 12u) ? 2u : 3u;
        if (llc_quota_tier_ > local_tier) {
          --llc_quota_tier_;
        } else if (llc_quota_tier_ < local_tier) {
          ++llc_quota_tier_;
        }
        meta_valid_ = false;
        meta_age_ = 0u;
      }
    }

    // Long-horizon adaptation: every 128 demands decay 1 of 64 ip_stats_ entries (full sweep 8K)
    if ((decay_ctr_ & 0x7Fu) == 0u) {
      const size_t d_idx = static_cast<size_t>((decay_ctr_ >> 7) & 63u);
      const uint8_t u = static_cast<uint8_t>((ip_stats_[d_idx] & 0xFu) >> 1);
      const uint8_t nu = static_cast<uint8_t>(((ip_stats_[d_idx] >> 4) & 0xFu) >> 1);
      ip_stats_[d_idx] = static_cast<uint8_t>(u | (nu << 4));
    }

    // Check Table A for Berti prefetch verification hit
    const size_t set = filter_set(line_addr);
    const uint32_t tag = filter_tag(line_addr);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      uint32_t& entry = filter_[base + w];
      if ((entry & kValidMask) != 0u && extract_tag(entry) == tag) {
        if ((entry & kHitMask) == 0u) {
          entry |= kHitMask;
          record_global_useful();
          credit_ip_useful(extract_ip_idx(entry));
        }
        break;
      }
    }
  }

  void on_berti_issue(uint64_t pf_line_addr, uint64_t ip) noexcept {
    const size_t set = filter_set(pf_line_addr);
    const uint32_t tag = filter_tag(pf_line_addr);
    const uint8_t ip_idx = hash_ip(ip);
    const size_t base = set * kFilterWays;

    // Coalesce if already present in Table A
    for (size_t w = 0; w < kFilterWays; ++w) {
      uint32_t& entry = filter_[base + w];
      if ((entry & kValidMask) != 0u && extract_tag(entry) == tag) {
        const uint8_t cur_lru = extract_lru(entry);
        entry = pack_entry(true, false, cur_lru, tag, ip_idx);
        touch_filter_lru(set, w);
        return;
      }
    }

    // Pick invalid or LRU victim
    size_t victim_way = 0u;
    uint8_t best_lru = 0u;
    for (size_t w = 0; w < kFilterWays; ++w) {
      const uint32_t e = filter_[base + w];
      if ((e & kValidMask) == 0u) {
        victim_way = w;
        break;
      }
      const uint8_t r = extract_lru(e);
      if (r >= best_lru) {
        best_lru = r;
        victim_way = w;
      }
    }

    uint32_t& victim = filter_[base + victim_way];
    if ((victim & kValidMask) != 0u && (victim & kHitMask) == 0u) {
      record_global_unused();
      charge_ip_useless(extract_ip_idx(victim));
      ++berti_evicts_;
    }

    const uint8_t old_lru = extract_lru(victim);
    victim = pack_entry(true, false, old_lru, tag, ip_idx);
    touch_filter_lru(set, victim_way);
  }

  void on_l1d_evict(uint64_t evicted_line_addr) noexcept {
    if (evicted_line_addr == 0u) return;
    const size_t set = filter_set(evicted_line_addr);
    const uint32_t tag = filter_tag(evicted_line_addr);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      uint32_t& entry = filter_[base + w];
      if ((entry & kValidMask) != 0u && extract_tag(entry) == tag) {
        if ((entry & kHitMask) == 0u) {
          record_global_unused();
          charge_ip_useless(extract_ip_idx(entry));
          ++berti_evicts_;
        }
        entry &= ~kValidMask;
        break;
      }
    }
  }

  uint8_t effective_quota_tier(uint8_t dram_bw) const noexcept {
    if (meta_valid_) return llc_quota_tier_;
    const uint8_t eff_bw = std::max<uint8_t>(dram_bw, static_cast<uint8_t>(bw_ema_ >> 4));
    return (eff_bw <= 7u) ? 0u : (eff_bw <= 10u) ? 1u : (eff_bw <= 12u) ? 2u : 3u;
  }

  bool is_4c() const noexcept {
    return is_4c_mode_ && meta_valid_;
  }

  BertiGate evaluate_berti(uint64_t ip, uint8_t dram_bw) noexcept {
    const uint8_t eff_bw = std::max<uint8_t>(dram_bw, static_cast<uint8_t>(bw_ema_ >> 4));
    const uint32_t total = static_cast<uint32_t>(berti_useful_) + static_cast<uint32_t>(berti_unused_);
    const uint32_t acc_pct =
        (total >= 32u) ? ((100u * static_cast<uint32_t>(berti_useful_)) / total) : 70u;

    const uint8_t ip_raw = ip_stats_[hash_ip(ip)];
    const uint8_t ip_useful = ip_raw & 0xFu;
    const uint8_t ip_useless = static_cast<uint8_t>((ip_raw >> 4) & 0xFu);
    const bool ip_noisy =
        (ip_useless >= 8u && static_cast<uint32_t>(ip_useless) >= 3u * static_cast<uint32_t>(ip_useful));

    const uint8_t eff_tier = effective_quota_tier(dram_bw);
    const bool is_4c_cur = is_4c();

    // 1. FullBW (eff_bw <= 7 && eff_tier <= 1)
    if (eff_bw <= 7u && eff_tier <= 1u) {
      if ((total >= 32u && acc_pct < 25u) || ip_noisy) {
        return BertiGate{1u, false, true, eff_tier, is_4c_cur};
      }
      return BertiGate{3u, true, true, eff_tier, is_4c_cur};
    }

    // 2. Protected 4C Victim (is_4c_mode_ && meta_valid_ && eff_tier <= 1 && eff_bw >= 8)
    if (is_4c_cur && eff_tier <= 1u && eff_bw >= 8u) {
      return BertiGate{
          static_cast<uint8_t>(acc_pct >= 55u ? 2u : 1u),
          (acc_pct >= 50u && !ip_noisy),
          !ip_noisy,
          eff_tier,
          is_4c_cur};
    }

    // 3. 4C DRAM HOG (is_4c && eff_tier == 3 && eff_bw >= 9) or Extreme Saturation (eff_bw >= 13)
    if ((is_4c_cur && eff_tier == 3u && eff_bw >= 9u) || eff_bw >= 13u) {
      hog_toggle_ ^= 1u;
      const bool allow_intra =
          !ip_noisy && acc_pct >= 65u && eff_bw <= 13u &&
          (!is_4c_cur || eff_tier != 3u || eff_bw < 11u || hog_toggle_ == 0u);
      return BertiGate{0u, false, allow_intra, eff_tier, is_4c_cur};
    }

    // 4. Moderate BW (eff_bw 8..10 && eff_tier <= 2)
    if (eff_bw >= 8u && eff_bw <= 10u && eff_tier <= 2u) {
      const uint8_t mb = (acc_pct >= 65u) ? 2u : ((acc_pct >= 35u) ? 1u : 0u);
      const bool amc = (acc_pct >= 50u && !ip_noisy);
      const bool aib = (acc_pct >= 25u || ((next_probe() & 15u) == 0u));
      return BertiGate{mb, amc, aib, eff_tier, is_4c_cur};
    }

    // 5. High BW / 1C LimitBW (eff_bw 11..12 || eff_tier == 2)
    const uint8_t mb = (acc_pct >= 75u && eff_bw <= 11u) ? 1u : 0u;
    const bool aib = (!ip_noisy && (acc_pct >= 45u || ((next_probe() & 31u) == 0u)));
    return BertiGate{mb, false, aib, eff_tier, is_4c_cur};
  }

private:
  // Table A bit packing (32 bits exact):
  // [0]=valid, [1]=hit, [3:2]=lru, [9:4]=ip_idx, [31:10]=line_tag(22)
  static constexpr uint32_t kValidMask = 0x1u;
  static constexpr uint32_t kHitMask = 0x2u;
  static constexpr uint32_t kLruMask = 0xCu;

  static inline uint32_t encode_lru_only(uint8_t lru) noexcept {
    return static_cast<uint32_t>(lru & 3u) << 2;
  }

  static inline uint32_t pack_entry(bool valid, bool hit, uint8_t lru,
                                    uint32_t tag, uint8_t ip_idx) noexcept {
    return (valid ? kValidMask : 0u) |
           (hit ? kHitMask : 0u) |
           (static_cast<uint32_t>(lru & 3u) << 2) |
           (static_cast<uint32_t>(ip_idx & 63u) << 4) |
           ((tag & 0x3FFFFFu) << 10);
  }

  static inline uint8_t extract_lru(uint32_t e) noexcept {
    return static_cast<uint8_t>((e >> 2) & 3u);
  }

  static inline void set_lru(uint32_t& e, uint8_t lru) noexcept {
    e = (e & ~kLruMask) | (static_cast<uint32_t>(lru & 3u) << 2);
  }

  static inline uint8_t extract_ip_idx(uint32_t e) noexcept {
    return static_cast<uint8_t>((e >> 4) & 63u);
  }

  static inline uint32_t extract_tag(uint32_t e) noexcept {
    return (e >> 10) & 0x3FFFFFu;
  }

  static inline size_t filter_set(uint64_t line_addr) noexcept {
    return static_cast<size_t>(line_addr & 0xFu);
  }

  static inline uint32_t filter_tag(uint64_t line_addr) noexcept {
    return static_cast<uint32_t>(((line_addr >> 4) ^ (line_addr >> 26)) & 0x3FFFFFu);
  }

  static inline uint8_t hash_ip(uint64_t ip) noexcept {
    uint64_t x = ip ^ (ip >> 12) ^ (ip >> 24) ^ (ip >> 36);
    x ^= (x >> 6);
    return static_cast<uint8_t>(x & 63u);
  }

  void touch_filter_lru(size_t set, size_t way) noexcept {
    const size_t base = set * kFilterWays;
    const uint8_t old_lru = extract_lru(filter_[base + way]);
    for (size_t w = 0; w < kFilterWays; ++w) {
      const uint8_t r = extract_lru(filter_[base + w]);
      if (r < old_lru) {
        set_lru(filter_[base + w], static_cast<uint8_t>(r + 1u));
      }
    }
    set_lru(filter_[base + way], 0u);
  }

  void record_global_useful() noexcept {
    if (berti_useful_ < 1023u) ++berti_useful_;
    if (static_cast<uint32_t>(berti_useful_) + static_cast<uint32_t>(berti_unused_) >= 256u) {
      berti_useful_ >>= 1;
      berti_unused_ >>= 1;
    }
  }

  void record_global_unused() noexcept {
    if (berti_unused_ < 1023u) ++berti_unused_;
    if (static_cast<uint32_t>(berti_useful_) + static_cast<uint32_t>(berti_unused_) >= 256u) {
      berti_useful_ >>= 1;
      berti_unused_ >>= 1;
    }
  }

  void credit_ip_useful(uint8_t idx) noexcept {
    uint8_t& raw = ip_stats_[idx & 63u];
    uint8_t u = raw & 0xFu;
    uint8_t nu = static_cast<uint8_t>((raw >> 4) & 0xFu);
    if (u < 15u) ++u;
    if (u >= 15u || nu >= 15u) {
      u >>= 1;
      nu >>= 1;
    }
    raw = static_cast<uint8_t>(u | (nu << 4));
  }

  void charge_ip_useless(uint8_t idx) noexcept {
    uint8_t& raw = ip_stats_[idx & 63u];
    uint8_t u = raw & 0xFu;
    uint8_t nu = static_cast<uint8_t>((raw >> 4) & 0xFu);
    if (nu < 15u) ++nu;
    if (u >= 15u || nu >= 15u) {
      u >>= 1;
      nu >>= 1;
    }
    raw = static_cast<uint8_t>(u | (nu << 4));
  }

  uint8_t next_probe() noexcept {
    const uint8_t cur = probe_ctr_;
    probe_ctr_ = static_cast<uint8_t>((probe_ctr_ + 1u) & 0x3Fu);
    return cur;
  }

  std::array<uint32_t, kFilterEntries> filter_{};  // Table A: 64 x 32 bits = 2,048 bits
  std::array<uint8_t, kIpEntries> ip_stats_{};     // Table B: 64 x 8 bits = 512 bits
  uint16_t berti_useful_ = 0u;                     // 10 bits
  uint16_t berti_unused_ = 0u;                     // 10 bits
  uint16_t meta_age_ = 0u;                         // 12 bits
  uint16_t decay_ctr_ = 0u;                        // 14 bits
  uint8_t berti_evicts_ = 0u;                      // 8 bits
  uint8_t bw_ema_ = 0u;                            // 8 bits (4.4 fixed-point)
  uint8_t llc_quota_tier_ = 0u;                    // 2 bits
  uint8_t hog_toggle_ = 0u;                        // 1 bit
  uint8_t probe_ctr_ = 0u;                         // 6 bits
  bool is_4c_mode_ = false;                        // 1 bit
  bool meta_valid_ = false;                        // 1 bit
};

}  // namespace agent_l1d_ns
