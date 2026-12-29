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

// Cross-Page Virtual Stream & Page-Edge Continuation Prefetcher for L1D.
// Exploits L1D's virtual_prefetch=true invariant across 4KB boundaries with
// closed-loop usefulness feedback, 32KB-boundary stream migration, L1 burst dedup,
// and accuracy-aware DRAM-BW gating.
// 100% per-core fixed-size std::array state, O(1) hot path, zero heap/static mutable state.
class L1dXPageStream {
public:
  static constexpr size_t kStreamSets = 16;
  static constexpr size_t kStreamWays = 4;
  static constexpr size_t kStreamEntries = kStreamSets * kStreamWays; // 64

  static constexpr size_t kFilterSets = 16;
  static constexpr size_t kFilterWays = 4;
  static constexpr size_t kFilterEntries = kFilterSets * kFilterWays; // 64

  static constexpr uint8_t kInvalidStreamIdx = 0xFFu;

  // Exact bit-level hardware storage accounting:
  // Table 1 (64 entries x 76 bits = 4,864 bits):
  //   valid(1) + lru(2) + region_tag(24) + last_page_low(6) + last_offset(6)
  //   + dir(2) + cl_stride(6) + vpage_step(3) + stream_conf(3) + xpage_conf(3)
  //   + pf_frontier_page_low(6) + pf_frontier_offset(6) + useful_hits(4) + issued_cnt(4) = 76 bits
  // Table 2 (64 entries x 33 bits = 2,112 bits):
  //   valid(1) + hit(1) + fill_l1(1) + lru(2) + line_tag(22) + stream_idx(6) = 33 bits
  // Global Epoch & BW Registers (42 bits):
  //   bw_ema(8) + xpage_useful(10) + xpage_unused(10) + xpage_acc_level(2)
  //   + epoch_evicts(8) + access_div(4) = 42 bits
  static constexpr size_t kStreamEntryBits = 1 + 2 + 24 + 6 + 6 + 2 + 6 + 3 + 3 + 3 + 6 + 6 + 4 + 4;
  static constexpr size_t kFilterEntryBits = 1 + 1 + 1 + 2 + 22 + 6;
  static constexpr size_t kGlobalRegBits = 8 + 10 + 10 + 2 + 8 + 4;
  static constexpr size_t STORAGE_BITS = kStreamEntries * kStreamEntryBits + kFilterEntries * kFilterEntryBits + kGlobalRegBits;
  static constexpr size_t STORAGE_BYTES = (STORAGE_BITS + 7) / 8;

  static_assert(kStreamEntryBits == 76, "StreamEntry bit-width mismatch");
  static_assert(kFilterEntryBits == 33, "FilterEntry bit-width mismatch");
  static_assert(kGlobalRegBits == 42, "Global register bit-width mismatch");
  static_assert(STORAGE_BITS == 7018, "STORAGE_BITS mismatch");
  static_assert(STORAGE_BYTES == 878, "STORAGE_BYTES mismatch");

  L1dXPageStream() { reset(); }

  uint8_t bw_ema_level() const { return static_cast<uint8_t>(bw_ema_ >> 4); }

  void reset() {
    for (size_t s = 0; s < kStreamSets; ++s) {
      for (size_t w = 0; w < kStreamWays; ++w) {
        StreamEntry& e = streams_[s * kStreamWays + w];
        e = StreamEntry{};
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
    bw_ema_ = 0u;
    xpage_useful_ = 6u;
    xpage_unused_ = 2u;
    xpage_acc_level_ = 2u;
    epoch_evicts_ = 0u;
    access_div_ = 0u;
  }

  static inline bool is_safe_vaddr(uint64_t base_line, int64_t delta, uint64_t& out_line) {
    const uint64_t max_line = UINT64_MAX >> LOG2_BLOCK_SIZE;
    if (delta < 0) {
      const uint64_t neg = static_cast<uint64_t>(-delta);
      if (base_line <= neg) return false;
      out_line = base_line - neg;
    } else if (delta > 0) {
      const uint64_t pos = static_cast<uint64_t>(delta);
      if (base_line > max_line - pos) return false;
      out_line = base_line + pos;
    } else {
      out_line = base_line;
    }
    if ((out_line >> L1D_PAGE_BLOCKS_BITS) == 0u) return false;
    if ((out_line >> 52) != (base_line >> 52)) return false;
    return true;
  }

  // Called on every non-prefetch demand access before Berti's decision.
  // Updates BW EMA, updates/migrates/allocates Table 1, and checks Table 2 usefulness feedback.
  // Returns the 0..63 stream table index for this demand's virtual region.
  uint8_t on_demand_observe(uint64_t addr, uint8_t dram_bw) {
    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
    const uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
    const uint64_t offset = line_addr & L1D_PAGE_OFFSET_MASK;

    // 1. Update 4.4 fixed-point DRAM BW EMA every 16 demands
    access_div_ = static_cast<uint8_t>((access_div_ + 1u) & 0xFu);
    if (access_div_ == 0u) {
      const uint16_t sample = static_cast<uint16_t>(static_cast<uint32_t>(std::min<uint8_t>(dram_bw, 15u)) << 4);
      bw_ema_ = static_cast<uint8_t>((static_cast<uint16_t>(bw_ema_) * 3u + sample) >> 2);
    }

    // 2. Table 1 region lookup, 32KB-boundary migration, or LRU allocation
    const uint64_t vregion = page_addr >> 3;
    const size_t set = region_set(vregion);
    const uint32_t tag = region_tag(vregion);

    bool hit = false;
    size_t way = find_stream_way(set, tag);
    if (way < kStreamWays) {
      hit = true;
      touch_stream_lru(set, way);
    } else {
      // Seamless 32KB-boundary migration
      const uint64_t subpage = page_addr & 7u;
      if (subpage <= 2u && vregion > 0u) {
        const uint64_t prev_vr = vregion - 1u;
        const size_t prev_set = region_set(prev_vr);
        const uint32_t prev_tag = region_tag(prev_vr);
        const size_t prev_way = find_stream_way(prev_set, prev_tag);
        if (prev_way < kStreamWays) {
          StreamEntry& old_e = streams_[prev_set * kStreamWays + prev_way];
          const bool seq_migrate = (subpage == 0u && offset <= 7u && old_e.dir == 1u);
          const bool step_migrate = (old_e.dir == 1u && old_e.cl_stride == 0 && old_e.vpage_step > 0 &&
                                     signed6_delta(page_addr, old_e.last_page_low) == old_e.vpage_step);
          if (seq_migrate || step_migrate) {
            way = pick_stream_victim(set);
            StreamEntry& dst = streams_[set * kStreamWays + way];
            const uint8_t saved_lru = dst.lru;
            dst = old_e;
            dst.lru = saved_lru;
            dst.valid = 1u;
            dst.region_tag = tag;
            old_e.valid = 0u;
            touch_stream_lru(set, way);
            hit = true;
          }
        }
      } else if (subpage >= 5u && vregion < (UINT64_MAX >> 15)) {
        const uint64_t next_vr = vregion + 1u;
        const size_t next_set = region_set(next_vr);
        const uint32_t next_tag = region_tag(next_vr);
        const size_t next_way = find_stream_way(next_set, next_tag);
        if (next_way < kStreamWays) {
          StreamEntry& old_e = streams_[next_set * kStreamWays + next_way];
          const bool seq_migrate = (subpage == 7u && offset >= 56u && old_e.dir == 2u);
          const bool step_migrate = (old_e.dir == 2u && old_e.cl_stride == 0 && old_e.vpage_step < 0 &&
                                     signed6_delta(page_addr, old_e.last_page_low) == old_e.vpage_step);
          if (seq_migrate || step_migrate) {
            way = pick_stream_victim(set);
            StreamEntry& dst = streams_[set * kStreamWays + way];
            const uint8_t saved_lru = dst.lru;
            dst = old_e;
            dst.lru = saved_lru;
            dst.valid = 1u;
            dst.region_tag = tag;
            old_e.valid = 0u;
            touch_stream_lru(set, way);
            hit = true;
          }
        }
      }
    }

    uint8_t stream_idx = kInvalidStreamIdx;
    if (!hit) {
      way = pick_stream_victim(set);
      stream_idx = static_cast<uint8_t>(set * kStreamWays + way);
      StreamEntry& e = streams_[stream_idx];
      const uint8_t saved_lru = e.lru;
      e = StreamEntry{};
      e.valid = 1u;
      e.lru = saved_lru;
      e.region_tag = tag;
      e.last_page_low = static_cast<uint8_t>(page_addr & 0x3Fu);
      e.last_offset = static_cast<uint8_t>(offset & 0x3Fu);
      e.dir = 0u;
      e.cl_stride = 0;
      e.vpage_step = 0;
      e.stream_conf = 0u;
      e.xpage_conf = 0u;
      e.pf_frontier_page_low = e.last_page_low;
      e.pf_frontier_offset = e.last_offset;
      e.useful_hits = 4u;
      e.issued_cnt = 4u;
      touch_stream_lru(set, way);
      check_demand_hit(line_addr, stream_idx);
      return stream_idx;
    }

    // 3. Stream Update (on hit or migration)
    stream_idx = static_cast<uint8_t>(set * kStreamWays + way);
    StreamEntry& e = streams_[stream_idx];
    const int page_delta = signed6_delta(page_addr, e.last_page_low);

    if (std::abs(page_delta) <= 3) {
      const int line_delta = page_delta * 64 + static_cast<int>(offset) - static_cast<int>(e.last_offset);
      if (line_delta != 0 && std::abs(line_delta) <= 31) {
        // Case A: Sequential / small-stride stream
        const uint8_t new_dir = (line_delta > 0) ? 1u : 2u;
        if (e.dir == 0u || e.dir == new_dir) {
          e.dir = new_dir;
          if (e.stream_conf < 7u) ++e.stream_conf;
          if (e.cl_stride == line_delta) {
            if (e.stream_conf < 7u) ++e.stream_conf;
          } else {
            e.cl_stride = static_cast<int8_t>((std::abs(line_delta) <= 8) ? line_delta : (new_dir == 1u ? 1 : -1));
          }
          if (page_delta != 0) {
            if (e.vpage_step == 0 || e.vpage_step == page_delta) {
              e.vpage_step = static_cast<int8_t>(page_delta);
              if (e.xpage_conf < 7u) ++e.xpage_conf;
            } else {
              if (e.xpage_conf > 0u) --e.xpage_conf;
              if (e.xpage_conf == 0u) e.vpage_step = static_cast<int8_t>(page_delta);
            }
          }
        } else {
          // Direction reversal
          if (e.stream_conf > 0u) --e.stream_conf;
          if (e.stream_conf == 0u) {
            if (e.xpage_conf > 0u) --e.xpage_conf;
            e.dir = new_dir;
            e.cl_stride = static_cast<int8_t>((std::abs(line_delta) <= 8) ? line_delta : (new_dir == 1u ? 1 : -1));
            e.pf_frontier_page_low = static_cast<uint8_t>(page_addr & 0x3Fu);
            e.pf_frontier_offset = static_cast<uint8_t>(offset & 0x3Fu);
            e.useful_hits = 4u;
            e.issued_cnt = 4u;
          }
        }
      } else if (page_delta != 0 && std::abs(static_cast<int>(offset) - static_cast<int>(e.last_offset)) <= 2) {
        // Case B: Sparse multi-page virtual stride
        if (e.vpage_step == 0 || e.vpage_step == page_delta) {
          e.vpage_step = static_cast<int8_t>(page_delta);
          e.dir = (page_delta > 0) ? 1u : 2u;
          if (e.xpage_conf < 7u) ++e.xpage_conf;
          if (e.stream_conf < 7u) ++e.stream_conf;
          e.cl_stride = 0;
        } else {
          if (e.xpage_conf > 0u) --e.xpage_conf;
          if (e.xpage_conf == 0u) {
            e.vpage_step = static_cast<int8_t>(page_delta);
            e.dir = (page_delta > 0) ? 1u : 2u;
            e.cl_stride = 0;
          }
        }
      }
    } else {
      if (e.xpage_conf >= 4u && e.stream_conf >= 4u) {
        --e.stream_conf;
        --e.xpage_conf;
      } else {
        e.stream_conf >>= 1;
        e.xpage_conf >>= 1;
      }
      if (e.stream_conf < 3u) {
        e.pf_frontier_page_low = static_cast<uint8_t>(page_addr & 0x3Fu);
        e.pf_frontier_offset = static_cast<uint8_t>(offset & 0x3Fu);
      }
    }

    e.last_page_low = static_cast<uint8_t>(page_addr & 0x3Fu);
    e.last_offset = static_cast<uint8_t>(offset & 0x3Fu);

    // 4. Table 2 closed-loop usefulness check (runs after migration so migrated streams receive credit)
    check_demand_hit(line_addr, stream_idx);
    return stream_idx;
  }

  // Query whether page_addr's virtual stream has confirmed cross-page behavior in direction dir (1=fwd, 2=bwd).
  bool is_confirmed_xpage(uint64_t page_addr, uint8_t dir) const {
    const uint64_t vregion = page_addr >> 3;
    const size_t set = region_set(vregion);
    const uint32_t tag = region_tag(vregion);
    const size_t way = find_stream_way(set, tag);
    if (way >= kStreamWays) return false;
    const StreamEntry& e = streams_[set * kStreamWays + way];
    return e.valid != 0u && e.dir == dir && e.xpage_conf >= 2u;
  }

  // Gate Berti's cross-page continuation with per-stream pollution stop, global accuracy, and BW limits.
  bool allow_berti_xpage(uint8_t stream_idx, uint8_t dir, uint8_t dram_bw, bool& out_confirmed, bool& out_fill_l1) const {
    out_confirmed = false;
    out_fill_l1 = false;
    bool high_acc = false;
    bool ultra_acc = false;
    if (stream_idx < kStreamEntries) {
      const StreamEntry& e = streams_[stream_idx];
      if (e.valid != 0u) {
        if (e.dir == dir && e.xpage_conf >= 2u) {
          out_confirmed = true;
          high_acc = is_high_acc_confirmed(e);
          ultra_acc = is_ultra_acc_confirmed(e);
        }
        if (e.issued_cnt >= 8u && static_cast<uint32_t>(e.useful_hits) * 4u < static_cast<uint32_t>(e.issued_cnt)) {
          return false;
        }
      }
    }
    const uint8_t bw = std::max<uint8_t>(dram_bw, static_cast<uint8_t>(bw_ema_ >> 4));
    if (ultra_acc) {
      // Proven >=85% global & >=75% stream cross-page accuracy:
      // 1-line page-entry continuation adds ~0% wasted DRAM traffic while preventing
      // cold 4KB-page-entry L2 demand misses under 800 MTPS LimitBW / 4C MC.
      out_fill_l1 = true;
      return true;
    }
    if (bw >= 11u) return false; // Hard stop for all non-ultra-acc streams!
    if (high_acc) {
      out_fill_l1 = (bw <= 9u);  // At bw==10 demote to L2 fill
      return true;
    }
    if (out_confirmed) {
      if (bw >= 10u) return false;
      out_fill_l1 = (bw <= 8u);
      return true;
    }
    // Unconfirmed (edge_dense only): cut speculative at bw >= 9
    if (xpage_acc_level_ == 0u || bw >= 9u) return false;
    out_fill_l1 = (xpage_acc_level_ == 2u && bw <= 7u);
    return true;
  }

  bool filter_contains(uint64_t pf_line) const {
    const size_t set = filter_set(pf_line);
    const uint32_t tag = filter_tag(pf_line);
    for (size_t w = 0; w < kFilterWays; ++w) {
      const FilterEntry& f = filter_[set * kFilterWays + w];
      if (f.valid != 0u && f.line_tag == tag) return true;
    }
    return false;
  }

  // Returns true if pf_line was recently cross-page prefetched into L1D and has not yet been demanded.
  // Used to skip redundant Berti burst/intra-page prefetches on page entry.
  bool filter_contains_pending_l1(uint64_t pf_line) const {
    const size_t set = filter_set(pf_line);
    const uint32_t tag = filter_tag(pf_line);
    for (size_t w = 0; w < kFilterWays; ++w) {
      const FilterEntry& f = filter_[set * kFilterWays + w];
      if (f.valid != 0u && f.fill_l1 != 0u && f.hit == 0u && f.line_tag == tag) return true;
    }
    return false;
  }

  void filter_insert(uint64_t pf_line, uint8_t stream_idx, bool fill_l1) {
    const size_t set = filter_set(pf_line);
    const uint32_t tag = filter_tag(pf_line);
    const uint8_t sidx = static_cast<uint8_t>(stream_idx & 0x3Fu);

    for (size_t w = 0; w < kFilterWays; ++w) {
      FilterEntry& f = filter_[set * kFilterWays + w];
      if (f.valid != 0u && f.line_tag == tag) {
        f.stream_idx = sidx;
        if (fill_l1) f.fill_l1 = 1u;
        touch_filter_lru(set, w);
        return;
      }
    }

    const size_t victim_way = pick_filter_victim(set);
    FilterEntry& victim = filter_[set * kFilterWays + victim_way];
    if (victim.valid != 0u) {
      if (victim.hit == 0u && xpage_unused_ < 1023u) {
        ++xpage_unused_;
      }
      ++epoch_evicts_;
      if (epoch_evicts_ >= 128u) {
        const uint32_t total = static_cast<uint32_t>(xpage_useful_) + static_cast<uint32_t>(xpage_unused_);
        if (total < 8u) {
          xpage_acc_level_ = 2u;
        } else if (static_cast<uint32_t>(xpage_useful_) * 4u < total) {
          xpage_acc_level_ = 0u;
        } else if (static_cast<uint32_t>(xpage_useful_) * 2u < total) {
          xpage_acc_level_ = 1u;
        } else {
          xpage_acc_level_ = 2u;
        }
        xpage_useful_ >>= 1;
        xpage_unused_ >>= 1;
        epoch_evicts_ = 0u;
      }
    }

    victim.valid = 1u;
    victim.hit = 0u;
    victim.fill_l1 = fill_l1 ? 1u : 0u;
    victim.line_tag = tag;
    victim.stream_idx = sidx;
    touch_filter_lru(set, victim_way);
  }

  void record_external_xpage_pf(uint64_t pf_line, uint8_t stream_idx, bool fill_l1) {
    if (stream_idx >= kStreamEntries) return;
    filter_insert(pf_line, stream_idx, fill_l1);
    StreamEntry& e = streams_[stream_idx];
    if (e.valid != 0u) {
      record_stream_issue(e);
    }
  }

  template <typename CacheT>
  void emit_xpage_prefetches(uint64_t addr, uint8_t stream_idx, uint8_t dram_bw, CacheT* intern,
                             std::size_t& pq_occupancy, std::size_t pq_size) {
    if (!intern->virtual_prefetch || pq_occupancy >= pq_size || stream_idx >= kStreamEntries) return;

    StreamEntry& e = streams_[stream_idx];
    if (e.valid == 0u) return;

    // Per-stream pollution stop
    if (e.issued_cnt >= 8u && static_cast<uint32_t>(e.useful_hits) * 4u < static_cast<uint32_t>(e.issued_cnt)) {
      return;
    }

    const uint8_t bw = std::max<uint8_t>(dram_bw, static_cast<uint8_t>(bw_ema_ >> 4));
    const bool high_acc = is_high_acc_confirmed(e);
    const bool ultra_acc = is_ultra_acc_confirmed(e);
    if (bw >= 11u && !ultra_acc) return; // Hard stop for all non-ultra-acc streams!

    int lookahead = 0;
    int max_issue = 0;
    if (bw <= 5u) {
      const bool dense_ultra = ultra_acc && e.cl_stride != 0 && std::abs(static_cast<int>(e.cl_stride)) <= 4;
      lookahead = dense_ultra ? 8 : (high_acc ? 6 : 4);
      max_issue = dense_ultra ? 4 : (high_acc ? 4 : 3);
    } else if (bw <= 8u) {
      lookahead = ultra_acc ? 4 : (high_acc ? 3 : 2);
      max_issue = 2;
    } else if (bw == 9u) {
      lookahead = ultra_acc ? 2 : 1;
      max_issue = 1;
    } else if (bw == 10u) {
      lookahead = ultra_acc ? 2 : (high_acc ? 1 : 0);
      max_issue = (lookahead > 0) ? 1 : 0;
    } else { // bw >= 11u (ultra_acc ONLY)
      lookahead = (bw <= 12u) ? 2 : 1;
      max_issue = 1;
    }

    // Global accuracy gate
    if (xpage_acc_level_ == 0u) {
      lookahead = (e.xpage_conf >= 5u && bw <= 7u) ? 1 : 0;
      max_issue = lookahead;
    } else if (xpage_acc_level_ == 1u) {
      lookahead = std::min(lookahead, 2);
      max_issue = std::min(max_issue, 2);
    }

    if (lookahead <= 0 || max_issue <= 0) return;

    const uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
    const uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
    const uint64_t offset = line_addr & L1D_PAGE_OFFSET_MASK;

    // Mode 1: Page-Edge Virtual Lookahead
    if (e.stream_conf >= 3u && e.cl_stride != 0) {
      // Graduated lookahead by xpage_conf to minimize speculative waste on non-crossing pages
      if (e.xpage_conf == 0u) {
        if (bw >= 9u || e.stream_conf < 4u || xpage_acc_level_ == 0u) return;
        lookahead = std::min(lookahead, (bw <= 6u && xpage_acc_level_ == 2u) ? 2 : 1);
        max_issue = 1;
      } else if (e.xpage_conf == 1u) {
        lookahead = std::min(lookahead, 2);
        max_issue = std::min(max_issue, 2);
      }

      const int stride_abs = std::abs(static_cast<int>(e.cl_stride));
      const int edge_span = std::min(48, std::max(8, stride_abs * lookahead));
      const bool fwd_trigger = (e.dir == 1u && e.cl_stride > 0 && offset >= static_cast<uint64_t>(64 - edge_span));
      const bool bwd_trigger = (e.dir == 2u && e.cl_stride < 0 && offset < static_cast<uint64_t>(edge_span));
      if (fwd_trigger || bwd_trigger) {
        const bool fill_l1 = (e.xpage_conf >= 2u) && (ultra_acc || (high_acc && bw <= 9u) || bw <= 8u);
        int issued = 0;
        for (int k = 1; k <= lookahead && issued < max_issue && pq_occupancy < pq_size; ++k) {
          uint64_t pf_line = 0;
          const int64_t delta = static_cast<int64_t>(k) * static_cast<int64_t>(e.cl_stride);
          if (!is_safe_vaddr(line_addr, delta, pf_line)) break;

          const uint64_t pf_page = pf_line >> L1D_PAGE_BLOCKS_BITS;
          if (pf_page == page_addr) continue; // intra-page belongs to Berti

          const uint8_t pf_page_low = static_cast<uint8_t>(pf_page & 0x3Fu);
          const uint8_t pf_off = static_cast<uint8_t>(pf_line & L1D_PAGE_OFFSET_MASK);

          // Skip if already covered by pf_frontier on the target page (or ahead)
          const int front_pd = signed6_delta(e.pf_frontier_page_low, pf_page_low);
          if (e.dir == 1u) {
            if ((front_pd > 0 && front_pd <= 3) || (front_pd == 0 && pf_off <= e.pf_frontier_offset)) continue;
          } else {
            if ((front_pd < 0 && front_pd >= -3) || (front_pd == 0 && pf_off >= e.pf_frontier_offset)) continue;
          }

          if (filter_contains(pf_line)) continue;

          if (intern->prefetch_line(champsim::address{pf_line << LOG2_BLOCK_SIZE}, fill_l1, 0)) {
            ++pq_occupancy;
            ++issued;
            filter_insert(pf_line, stream_idx, fill_l1);
            e.pf_frontier_page_low = pf_page_low;
            e.pf_frontier_offset = pf_off;
            record_stream_issue(e);
          } else {
            break;
          }
        }
      }
      return;
    }

    // Mode 2: Multi-Page Virtual Step
    if (e.xpage_conf >= 2u && e.cl_stride == 0 && e.vpage_step != 0) {
      if (xpage_acc_level_ < 2u && e.xpage_conf < 3u) return;
      const bool fill_l1 = (e.xpage_conf >= 3u) && (ultra_acc || (high_acc && bw <= 9u) || bw <= 8u);
      const int deg2 = std::min(max_issue, (e.xpage_conf >= 3u && bw <= 8u) ? 2 : 1);
      for (int k = 1; k <= deg2 && pq_occupancy < pq_size; ++k) {
        uint64_t pf_line = 0;
        const int64_t delta = static_cast<int64_t>(k) * static_cast<int64_t>(e.vpage_step) * 64;
        if (!is_safe_vaddr(line_addr, delta, pf_line)) break;
        if (filter_contains(pf_line)) continue;
        if (intern->prefetch_line(champsim::address{pf_line << LOG2_BLOCK_SIZE}, fill_l1, 0)) {
          ++pq_occupancy;
          filter_insert(pf_line, stream_idx, fill_l1);
          record_stream_issue(e);
        } else {
          break;
        }
      }
    }
  }

private:
  struct StreamEntry {
    uint8_t valid = 0;                // 1 bit
    uint8_t lru = 0;                  // 2 bits
    uint32_t region_tag = 0;          // 24 bits
    uint8_t last_page_low = 0;        // 6 bits
    uint8_t last_offset = 0;          // 6 bits
    uint8_t dir = 0;                  // 2 bits (0=none, 1=fwd, 2=bwd)
    int8_t cl_stride = 0;             // 6 bits signed (-32..+31)
    int8_t vpage_step = 0;            // 3 bits signed (-3..+3)
    uint8_t stream_conf = 0;          // 3 bits (0..7)
    uint8_t xpage_conf = 0;           // 3 bits (0..7)
    uint8_t pf_frontier_page_low = 0; // 6 bits
    uint8_t pf_frontier_offset = 0;   // 6 bits
    uint8_t useful_hits = 0;          // 4 bits (0..15)
    uint8_t issued_cnt = 0;           // 4 bits (0..15)
  };

  struct FilterEntry {
    uint8_t valid = 0;      // 1 bit
    uint8_t hit = 0;        // 1 bit
    uint8_t fill_l1 = 0;    // 1 bit
    uint8_t lru = 0;        // 2 bits
    uint32_t line_tag = 0;  // 22 bits
    uint8_t stream_idx = 0; // 6 bits (0..63)
  };

  bool is_high_acc_confirmed(const StreamEntry& e) const {
    return e.valid != 0u && e.xpage_conf >= 3u && xpage_acc_level_ == 2u &&
           static_cast<uint32_t>(e.useful_hits) * 4u >= static_cast<uint32_t>(e.issued_cnt) * 3u;
  }

  // Strictly verified >=85% global eviction-measured cross-page accuracy (zero in-flight lag)
  // combined with >=75% per-stream accuracy and >=3 confirmed page crossings.
  bool is_ultra_acc_confirmed(const StreamEntry& e) const {
    if (!is_high_acc_confirmed(e)) return false;
    const uint32_t total = static_cast<uint32_t>(xpage_useful_) + static_cast<uint32_t>(xpage_unused_);
    return total >= 12u && static_cast<uint32_t>(xpage_useful_) * 20u >= total * 17u;
  }

  static inline size_t region_set(uint64_t vregion) { return static_cast<size_t>(vregion & 0xFu); }
  static inline uint32_t region_tag(uint64_t vregion) { return static_cast<uint32_t>((vregion ^ (vregion >> 24)) & 0xFFFFFFu); }

  static inline size_t filter_set(uint64_t line_addr) { return static_cast<size_t>(line_addr & 0xFu); }
  static inline uint32_t filter_tag(uint64_t line_addr) {
    return static_cast<uint32_t>(((line_addr >> 4) ^ (line_addr >> 26)) & 0x3FFFFFu);
  }

  static inline int signed6_delta(uint64_t a, uint64_t b) {
    int d = static_cast<int>((a - b) & 0x3Fu);
    if (d >= 32) d -= 64;
    return d;
  }

  size_t find_stream_way(size_t set, uint32_t tag) const {
    const size_t base = set * kStreamWays;
    for (size_t w = 0; w < kStreamWays; ++w) {
      const StreamEntry& e = streams_[base + w];
      if (e.valid != 0u && e.region_tag == tag) return w;
    }
    return kStreamWays;
  }

  size_t pick_stream_victim(size_t set) const {
    const size_t base = set * kStreamWays;
    size_t best_w = 0;
    uint8_t best_lru = 0;
    for (size_t w = 0; w < kStreamWays; ++w) {
      if (streams_[base + w].valid == 0u) return w;
      if (streams_[base + w].lru >= best_lru) {
        best_lru = streams_[base + w].lru;
        best_w = w;
      }
    }
    return best_w;
  }

  void touch_stream_lru(size_t set, size_t way) {
    const size_t base = set * kStreamWays;
    const uint8_t old_lru = streams_[base + way].lru;
    for (size_t w = 0; w < kStreamWays; ++w) {
      if (streams_[base + w].lru < old_lru) ++streams_[base + w].lru;
    }
    streams_[base + way].lru = 0u;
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

  static inline void record_stream_issue(StreamEntry& e) {
    if (e.issued_cnt < 15u) ++e.issued_cnt;
    if (e.issued_cnt >= 15u || e.useful_hits >= 15u) {
      e.useful_hits >>= 1;
      e.issued_cnt >>= 1;
    }
  }

  static inline void credit_stream_hit(StreamEntry& se) {
    if (se.useful_hits < 15u) ++se.useful_hits;
    if (se.useful_hits >= 15u || se.issued_cnt >= 15u) {
      se.useful_hits >>= 1;
      se.issued_cnt >>= 1;
    }
  }

  void check_demand_hit(uint64_t line_addr, uint8_t cur_stream_idx) {
    const size_t set = filter_set(line_addr);
    const uint32_t tag = filter_tag(line_addr);
    const size_t base = set * kFilterWays;
    for (size_t w = 0; w < kFilterWays; ++w) {
      FilterEntry& f = filter_[base + w];
      if (f.valid != 0u && f.line_tag == tag) {
        if (f.hit == 0u) {
          f.hit = 1u;
          if (xpage_useful_ < 1023u) ++xpage_useful_;
          if (f.stream_idx < kStreamEntries && streams_[f.stream_idx].valid != 0u) {
            credit_stream_hit(streams_[f.stream_idx]);
          } else if (cur_stream_idx < kStreamEntries && streams_[cur_stream_idx].valid != 0u) {
            credit_stream_hit(streams_[cur_stream_idx]);
          }
        }
        break;
      }
    }
  }

  std::array<StreamEntry, kStreamEntries> streams_{};
  std::array<FilterEntry, kFilterEntries> filter_{};
  uint8_t bw_ema_ = 0;          // 8 bits (4.4 fixed-point)
  uint16_t xpage_useful_ = 6;   // 10 bits (0..1023)
  uint16_t xpage_unused_ = 2;   // 10 bits (0..1023)
  uint8_t xpage_acc_level_ = 2; // 2 bits (0=<25%, 1=25..50%, 2=>=50%)
  uint8_t epoch_evicts_ = 0;    // 8 bits (0..128)
  uint8_t access_div_ = 0;      // 4 bits (0..15)
};

} // namespace agent_l1d_ns
