//=======================================================================================//
// File             : berti/berti_helper.h
// Author           : Rahul Bera, SAFARI Research Group (write2bera@gmail.com)
// Date             : 12/OCT/2025
// Description      : Implements Berti
//=======================================================================================//

#include "agent_l1d.h"
#include <cstdlib>
#include "dpc_api.h"

#include <iostream>

#include "cache.h"

void agent_l1d::prefetcher_initialize()
{
  if (const char* w = std::getenv("AGENTOPT_WARMUP_HINT")) warmup_hint_ = std::strtoull(w, nullptr, 10);
  if (const char* out = std::getenv("AGENTOPT_L1D_RESIDUAL_OUT")) {
    if (out[0] != '\0') {
      std::string p(out);
      if (NUM_CPUS > 1) p += ".cpu" + std::to_string(intern_->cpu);
      probe_ = std::make_unique<agent_l1d_ns::L1dResidualProbe>(p);
    }
  }

  l1d_init_current_pages_table();
  l1d_init_prev_requests_table();
  l1d_init_prev_prefetches_table();
  l1d_init_record_pages_table();
  l1d_init_ip_table();
  xpage_stream_.reset();
  bw_guard_.reset();
}

uint32_t agent_l1d::prefetcher_cache_operate(champsim::address address, champsim::address ip_addr, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                         uint32_t metadata_in)
{
  uint64_t addr = address.to<uint64_t>();
  uint64_t ip = ip_addr.to<uint64_t>();
  const uint8_t dram_bw = get_dram_bw();
  const bool is_prefetch = (type == access_type::PREFETCH);
  if (probe_) {
    const bool in_roi = (get_retired_insts(static_cast<uint8_t>(intern_->cpu)) >= static_cast<long long>(warmup_hint_));
    probe_->on_access(addr, ip, cache_hit, useful_prefetch, dram_bw, is_prefetch, in_roi);
  }

  uint64_t line_addr = addr >> LOG2_BLOCK_SIZE;
  uint8_t stream_idx = agent_l1d_ns::L1dXPageStream::kInvalidStreamIdx;
  if (!is_prefetch) {
    stream_idx = xpage_stream_.on_demand_observe(addr, dram_bw);
    bw_guard_.on_demand(line_addr, ip, dram_bw);
  }

  // get current CPU cycle
  auto current_core_cycle = intern_->current_time.time_since_epoch() / intern_->clock_period;

  uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
  uint64_t offset = line_addr & L1D_PAGE_OFFSET_MASK;

  std::size_t pq_size = intern_->get_pq_size().back();
  std::size_t pq_occupancy = intern_->get_pq_occupancy().back();

  // Update current pages table
  // Find the entry
  uint64_t index = l1d_get_current_pages_entry(page_addr);

  // If not accessed recently
  if (index == L1D_CURRENT_PAGES_TABLE_ENTRIES || !l1d_requested_offset_current_pages_table(index, offset)) {
    // cout << "OFFSETS: " << hex << ip << " " << page_addr << " " << dec << offset << endl;

    if (index < L1D_CURRENT_PAGES_TABLE_ENTRIES) { // Found
      // cout << " FOUND" << endl;

      // If offset found, already requested, so return;
      if (l1d_requested_offset_current_pages_table(index, offset))
        return 0;

      uint64_t first_ip = l1d_update_demand_current_pages_table(index, offset);
      assert(l1d_ip_table[first_ip & L1D_IP_TABLE_INDEX_MASK] != L1D_IP_TABLE_NULL_POINTER);

      // Update berti
      if (cache_hit) {
        uint64_t pref_latency = l1d_get_latency_prev_prefetches_table(index, offset);
        if (pref_latency != 0) {
          // Find berti distance from pref_latency cycles before
          int b[L1D_CURRENT_PAGES_TABLE_NUM_BERTI_PER_ACCESS];
          l1d_get_berti_prev_requests_table(index, offset, current_core_cycle - pref_latency, b);
          for (int i = 0; i < L1D_CURRENT_PAGES_TABLE_NUM_BERTI_PER_ACCESS; i++) {
            if (b[i] == 0)
              break;
            assert(abs(b[i]) < L1D_PAGE_BLOCKS);
            l1d_add_berti_current_pages_table(index, b[i]);
          }

          // Eliminate a prev prefetch since it has been used
          l1d_reset_entry_prev_prefetches_table(index, offset);
        }
      }

      if (first_ip != ip) {
        // Assign same pointer to group IPs
        l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK] = l1d_ip_table[first_ip & L1D_IP_TABLE_INDEX_MASK];
      }
    } else { // Not found: Add entry

      // Find victim and clear pointers to it
      uint64_t victim_index = l1d_get_lru_current_pages_entry(); // already updates lru
      assert(victim_index < L1D_CURRENT_PAGES_TABLE_ENTRIES);
      l1d_reset_pointer_prev_requests(victim_index);   // Not valid anymore
      l1d_reset_pointer_prev_prefetches(victim_index); // Not valid anymore

      // Copy victim to record table
      l1d_record_current_page(victim_index);

      // Add new current page
      index = victim_index;
      l1d_add_current_pages_table(index, page_addr, ip & L1D_IP_TABLE_INDEX_MASK, offset);

      // Set pointer in IP table
      uint64_t index_record = l1d_get_entry_record_pages_table(page_addr, offset);
      // The ip pointer is null
      if (l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK] == L1D_IP_TABLE_NULL_POINTER) {
        if (index_record == L1D_RECORD_PAGES_TABLE_ENTRIES) { // Page not recorded
          // Get free record page pointer.
          uint64_t new_pointer = l1d_get_lru_record_pages_entry();
          l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK] = new_pointer;
        } else {
          l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK] = index_record;
        }
      } else if (l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK] != index_record) {
        // If the current IP is valid, but points to another address
        // we replicate it in another record entry (lru)
        // such that the recorded page is not deleted when the current entry summarizes
        uint64_t new_pointer = l1d_get_lru_record_pages_entry();
        l1d_copy_entries_record_pages_table(l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK], new_pointer);
        l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK] = new_pointer;
      }
    }

    l1d_add_prev_requests_table(index, offset, current_core_cycle);

    // PREDICT
    uint64_t u_vector = 0;
    uint64_t first_offset = l1d_current_pages_table[index].first_offset;
    int b = 0;
    bool recorded = false;

    uint64_t ip_pointer = l1d_ip_table[ip & L1D_IP_TABLE_INDEX_MASK];
    uint64_t pgo_pointer = l1d_get_entry_record_pages_table(page_addr, first_offset);
    uint64_t pg_pointer = l1d_get_entry_record_pages_table(page_addr);
    uint64_t berti_confidence = 0;
    int current_berti = l1d_get_berti_current_pages_table(index, berti_confidence);
    uint64_t match_confidence = 0;

    // If match with current page+first_offset, use record
    if (pgo_pointer != L1D_RECORD_PAGES_TABLE_ENTRIES
        && (l1d_record_pages_table[pgo_pointer].u_vector | l1d_current_pages_table[index].u_vector) == l1d_record_pages_table[pgo_pointer].u_vector) {
      u_vector = l1d_record_pages_table[pgo_pointer].u_vector;
      b = l1d_record_pages_table[pgo_pointer].berti;
      match_confidence = 1; // High confidence
      recorded = true;
    } else
      // If match with current ip+first_offset, use record
      if (l1d_record_pages_table[ip_pointer].first_offset == first_offset
          && (l1d_record_pages_table[ip_pointer].u_vector | l1d_current_pages_table[index].u_vector) == l1d_record_pages_table[ip_pointer].u_vector) {
        u_vector = l1d_record_pages_table[ip_pointer].u_vector;
        b = l1d_record_pages_table[ip_pointer].berti;
        match_confidence = 1; // High confidence
        recorded = true;
      } else
        // If no exact match, trust current if it has already a berti
        if (current_berti != 0 && berti_confidence >= L1D_BERTI_CTR_MED_HIGH_CONFIDENCE) { // Medium-High confidence
          u_vector = l1d_current_pages_table[index].u_vector;
          b = current_berti;
        } else
          // If match with current page, use record
          if (pg_pointer != L1D_RECORD_PAGES_TABLE_ENTRIES) { // Medium confidence
            u_vector = l1d_record_pages_table[pg_pointer].u_vector;
            b = l1d_record_pages_table[pg_pointer].berti;
            recorded = true;
          } else
            // If match with current ip, use record
            if (l1d_record_pages_table[ip_pointer].u_vector) { // Medium confidence
              u_vector = l1d_record_pages_table[ip_pointer].u_vector;
              b = l1d_record_pages_table[ip_pointer].berti;
              recorded = true;
            }

    const auto gate = bw_guard_.evaluate_berti(ip, dram_bw);

    // Burst for the first access of a page or if pending bursts
    if (first_offset == offset || l1d_current_pages_table[index].last_burst != 0) {
      uint64_t first_burst;
      if (l1d_current_pages_table[index].last_burst != 0) {
        first_burst = l1d_current_pages_table[index].last_burst;
        l1d_current_pages_table[index].last_burst = 0;
      } else if (b >= 0) {
        first_burst = offset + 1;
      } else {
        first_burst = offset - 1;
      }
      if (recorded && match_confidence && gate.max_bursts > 0u) {
        const int max_bursts = std::min<int>(L1D_MAX_NUM_BURST_PREFETCHES, static_cast<int>(gate.max_bursts));
        int bursts = 0;
        if (b > 0) {
          for (uint64_t i = first_burst; i < offset + b; i++) {
            if ((int)i >= L1D_PAGE_BLOCKS)
              break; // Stay in the page
            // Only if previously requested and not demanded
            uint64_t pf_line_addr = (page_addr << L1D_PAGE_BLOCKS_BITS) | i;
            uint64_t pf_addr = pf_line_addr << LOG2_BLOCK_SIZE;
            uint64_t pf_page_addr = pf_line_addr >> L1D_PAGE_BLOCKS_BITS;
            uint64_t pf_offset = pf_line_addr & L1D_PAGE_OFFSET_MASK;
            if ((((uint64_t)1 << i) & u_vector) && !l1d_requested_offset_current_pages_table(index, pf_offset)
                && !xpage_stream_.filter_contains_pending_l1(pf_line_addr)) {
              if (pq_occupancy < pq_size && bursts < max_bursts) {
                if (intern_->virtual_prefetch
                    || pf_page_addr == page_addr) { // either Berti is prefetching in virtual addr space, or it needs to obey page boundary
                  bool prefetched = intern_->prefetch_line(champsim::address{pf_addr}, true, 0);
                  if (prefetched) {
                    ++pq_occupancy;
                    l1d_add_prev_prefetches_table(index, pf_offset, current_core_cycle);
                    bw_guard_.on_berti_issue(pf_line_addr, ip);
                    bursts++;
                  }
                }
              } else { // record last burst
                l1d_current_pages_table[index].last_burst = i;
                break;
              }
            }
          }
        } else if (b < 0) {
          for (int i = (int)first_burst; i > ((int)offset) + b; i--) {
            if (i < 0)
              break; // Stay in the page
            // Only if previously requested and not demanded
            uint64_t pf_line_addr = (page_addr << L1D_PAGE_BLOCKS_BITS) | i;
            uint64_t pf_addr = pf_line_addr << LOG2_BLOCK_SIZE;
            uint64_t pf_page_addr = pf_line_addr >> L1D_PAGE_BLOCKS_BITS;
            uint64_t pf_offset = pf_line_addr & L1D_PAGE_OFFSET_MASK;
            if ((((uint64_t)1 << i) & u_vector) && !l1d_requested_offset_current_pages_table(index, pf_offset)
                && !xpage_stream_.filter_contains_pending_l1(pf_line_addr)) {
              if (pq_occupancy < pq_size && bursts < max_bursts) {
                if (intern_->virtual_prefetch || pf_page_addr == page_addr) {
                  bool prefetched = intern_->prefetch_line(champsim::address{pf_addr}, true, 0);
                  if (prefetched) {
                    ++pq_occupancy;
                    l1d_add_prev_prefetches_table(index, pf_offset, current_core_cycle);
                    bw_guard_.on_berti_issue(pf_line_addr, ip);
                    bursts++;
                  }
                }
              } else { // record last burst
                l1d_current_pages_table[index].last_burst = i;
                break;
              }
            }
          }
        } else { // berti == 0 (zig zag of all)
          for (int i = (int)first_burst, j = (int)((first_offset << 1) - i); i < L1D_PAGE_BLOCKS || j >= 0; i++, j = (int)((first_offset << 1) - i)) {
            // Only if previously requested and not demanded
            // Dir ++
            if (i >= 0 && i < L1D_PAGE_BLOCKS) {
              uint64_t pf_line_addr = (page_addr << L1D_PAGE_BLOCKS_BITS) | i;
              uint64_t pf_addr = pf_line_addr << LOG2_BLOCK_SIZE;
              uint64_t pf_page_addr = pf_line_addr >> L1D_PAGE_BLOCKS_BITS;
              uint64_t pf_offset = pf_line_addr & L1D_PAGE_OFFSET_MASK;
              if ((((uint64_t)1 << i) & u_vector) && !l1d_requested_offset_current_pages_table(index, pf_offset)
                  && !xpage_stream_.filter_contains_pending_l1(pf_line_addr)) {
                if (pq_occupancy < pq_size && bursts < max_bursts) {
                  if (intern_->virtual_prefetch || pf_page_addr == page_addr) {
                    bool prefetched = intern_->prefetch_line(champsim::address{pf_addr}, true, 0);
                    if (prefetched) {
                      ++pq_occupancy;
                      l1d_add_prev_prefetches_table(index, pf_offset, current_core_cycle);
                      bw_guard_.on_berti_issue(pf_line_addr, ip);
                      bursts++;
                    }
                  }
                } else { // record last burst
                  l1d_current_pages_table[index].last_burst = i;
                  break;
                }
              }
            }
            // Dir --
            if (j >= 0 && j < L1D_PAGE_BLOCKS) {
              uint64_t pf_line_addr = (page_addr << L1D_PAGE_BLOCKS_BITS) | j;
              uint64_t pf_addr = pf_line_addr << LOG2_BLOCK_SIZE;
              uint64_t pf_page_addr = pf_line_addr >> L1D_PAGE_BLOCKS_BITS;
              uint64_t pf_offset = pf_line_addr & L1D_PAGE_OFFSET_MASK;
              if ((((uint64_t)1 << j) & u_vector) && !l1d_requested_offset_current_pages_table(index, pf_offset)
                  && !xpage_stream_.filter_contains_pending_l1(pf_line_addr)) {
                if (pq_occupancy < pq_size && bursts < max_bursts) {
                  if (intern_->virtual_prefetch || pf_page_addr == page_addr) {
                    bool prefetched = intern_->prefetch_line(champsim::address{pf_addr}, true, 0);
                    if (prefetched) {
                      ++pq_occupancy;
                      l1d_add_prev_prefetches_table(index, pf_offset, current_core_cycle);
                      bw_guard_.on_berti_issue(pf_line_addr, ip);
                      bursts++;
                    }
                  }
                } else {
                  // record only positive burst
                }
              }
            }
          }
        }
      } else { // not recorded
      }
    }

    if (b != 0 && pq_occupancy < pq_size) {
      uint64_t pf_line_addr = 0;
      if (agent_l1d_ns::L1dXPageStream::is_safe_vaddr(line_addr, static_cast<int64_t>(b), pf_line_addr)) {
        uint64_t pf_addr = pf_line_addr << LOG2_BLOCK_SIZE;
        uint64_t pf_page_addr = pf_line_addr >> L1D_PAGE_BLOCKS_BITS;
        uint64_t pf_offset = pf_line_addr & L1D_PAGE_OFFSET_MASK;
        if (pf_page_addr == page_addr) {
          // Vanilla Berti intra-page logic with L1 cross-page dedup & coordinated BW/accuracy guard
          const bool allow_single =
              gate.allow_intra_b && (match_confidence != 0 || gate.allow_med_conf);
          if (allow_single
              && !l1d_requested_offset_current_pages_table(index, pf_offset)          // Only prefetch if not demanded
              && (!match_confidence || (((uint64_t)1 << pf_offset) & u_vector))    // And prev. accessed
              && !xpage_stream_.filter_contains_pending_l1(pf_line_addr)) {        // Skip if already L1-prefetched cross-page
            bool prefetched = intern_->prefetch_line(champsim::address{pf_addr}, true, 0);
            if (prefetched) {
              ++pq_occupancy;
              l1d_add_prev_prefetches_table(index, pf_offset, current_core_cycle);
              bw_guard_.on_berti_issue(pf_line_addr, ip);
            }
          }
        } else if (intern_->virtual_prefetch && !is_prefetch) {
          // Surgical fix for Berti cross-4KB-page continuation:
          // Check next page's u_vector (never old page's u_vector) and gate by confirmation/edge density & BW.
          const uint64_t next_idx = l1d_get_current_pages_entry(pf_page_addr);
          const bool already_requested_next =
              (next_idx < L1D_CURRENT_PAGES_TABLE_ENTRIES) &&
              l1d_requested_offset_current_pages_table(next_idx, pf_offset);
          if (!already_requested_next &&
              (match_confidence == 1 || berti_confidence >= L1D_BERTI_CTR_MED_HIGH_CONFIDENCE)) {
            const uint8_t dir = (b > 0) ? 1u : 2u;
            bool confirmed = false;
            bool fill_l1 = false;
            if (xpage_stream_.allow_berti_xpage(stream_idx, dir, dram_bw, gate.eff_quota_tier, gate.is_4c, confirmed, fill_l1)) {
              const uint64_t curr_u_vector = l1d_current_pages_table[index].u_vector;
              const uint64_t edge_mask = (b > 0) ? (curr_u_vector >> 48) : (curr_u_vector & 0xFFFFULL);
              const bool edge_dense = (__builtin_popcountll(edge_mask) >= 4);
              if ((confirmed || edge_dense) && !xpage_stream_.filter_contains(pf_line_addr)) {
                bool prefetched = intern_->prefetch_line(champsim::address{pf_addr}, fill_l1, 0);
                if (prefetched) {
                  ++pq_occupancy;
                  xpage_stream_.record_external_xpage_pf(pf_line_addr, stream_idx, fill_l1);
                  if (fill_l1 && next_idx < L1D_CURRENT_PAGES_TABLE_ENTRIES) {
                    l1d_add_prev_prefetches_table(next_idx, pf_offset, static_cast<uint64_t>(current_core_cycle));
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  if (!is_prefetch && stream_idx != agent_l1d_ns::L1dXPageStream::kInvalidStreamIdx) {
    xpage_stream_.emit_xpage_prefetches(addr, stream_idx, dram_bw,
                                        bw_guard_.effective_quota_tier(dram_bw),
                                        bw_guard_.is_4c(), intern_, pq_occupancy, pq_size);
  }
  return 0;
}

uint32_t agent_l1d::prefetcher_cache_fill(champsim::address address, long set, long way, uint8_t prefetch, champsim::address evicted_address, uint32_t metadata_in)
{
  uint64_t addr = address.to<uint64_t>();
  uint64_t evicted_addr = evicted_address.to<uint64_t>();
  bw_guard_.observe_llc_metadata(metadata_in);
  if (evicted_addr != 0u) {
    bw_guard_.on_l1d_evict(evicted_addr >> LOG2_BLOCK_SIZE);
  }
  auto current_core_cycle = intern_->current_time.time_since_epoch() / intern_->clock_period;

  uint64_t line_addr = (addr >> LOG2_BLOCK_SIZE);
  uint64_t page_addr = line_addr >> L1D_PAGE_BLOCKS_BITS;
  uint64_t offset = line_addr & L1D_PAGE_OFFSET_MASK;

  uint64_t pointer_prev = l1d_get_current_pages_entry(page_addr);

  if (pointer_prev < L1D_CURRENT_PAGES_TABLE_ENTRIES) { // Not found, not entry in prev requests
    uint64_t pref_latency = l1d_get_and_set_latency_prev_prefetches_table(pointer_prev, offset, current_core_cycle);
    uint64_t demand_latency = l1d_get_latency_prev_requests_table(pointer_prev, offset, current_core_cycle);

    // First look in prefetcher, since if there is a hit, it is the time the miss started
    // If no prefetch, then its latency is the demand one
    if (pref_latency == 0) {
      pref_latency = demand_latency;
    }

    if (demand_latency != 0) { // Not found, berti will not be found neither

      // Find berti (distance from pref_latency + demand_latency cycles before
      int b[L1D_CURRENT_PAGES_TABLE_NUM_BERTI_PER_ACCESS];
      l1d_get_berti_prev_requests_table(pointer_prev, offset, current_core_cycle - (pref_latency + demand_latency), b);
      for (int i = 0; i < L1D_CURRENT_PAGES_TABLE_NUM_BERTI_PER_ACCESS; i++) {
        if (b[i] == 0)
          break;
        assert(abs(b[i]) < L1D_PAGE_BLOCKS);
        l1d_add_berti_current_pages_table(pointer_prev, b[i]);
      }
    }
  }

  uint64_t victim_index = l1d_get_current_pages_entry(evicted_addr >> LOG2_PAGE_SIZE);
  if (victim_index < L1D_CURRENT_PAGES_TABLE_ENTRIES) {
    // Copy victim to record table
    l1d_record_current_page(victim_index);
    l1d_remove_current_table_entry(victim_index);
  }

  return 0;
}

void agent_l1d::prefetcher_cycle_operate() {}
void agent_l1d::prefetcher_final_stats() {
  if (probe_) probe_->flush();
}
