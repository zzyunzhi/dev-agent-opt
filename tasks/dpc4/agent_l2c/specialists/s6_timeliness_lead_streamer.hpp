#ifndef AGENT_L2C_S6_TIMELINESS_LEAD_STREAMER_HPP
#define AGENT_L2C_S6_TIMELINESS_LEAD_STREAMER_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../types.hpp"

namespace agent_l2c_ns {

// Spec ID = 6 in CreditTracker.
// Physics-Based Timeliness Lead Engine & Zero-PC Bi-Directional Page Streamer (7,296 bytes exact):
//  (1) PageLeadTable (64 sets x 4 ways = 256 active 4KB physical pages, 6,208 B):
//      tracks exact 64-bit intra-page touched_mask (dedup + L2 eviction coherent),
//      per-page inter-line velocity (ema_dt), signed dominant delta [-8, +8] (bi-directional
//      and L1D-OoO monotone resilient), pf_frontier, and dense_count.
//  (2) StreamDensityTable (128 direct-mapped entries, 1,024 B):
//      slots 0..111 indexed by PC hash; slots 112..127 dedicated to zero-PC (ip == 0)
//      indexed by dom_delta. Enables immediate 2nd-access page-entry ramp-up on dense pages.
//  (3) TimelinessState (64 B): global velocity fallback and timely/late telemetry.
class TimelinessLeadStreamer {
public:
    static constexpr const char* NAME = "s6_timeliness_lead_streamer";
    static constexpr uint8_t SPEC_ID = 6;

    static constexpr size_t PAGE_SETS = 64;
    static constexpr size_t PAGE_WAYS = 4;
    static constexpr size_t PAGE_ENTRIES = PAGE_SETS * PAGE_WAYS;  // 256
    static constexpr size_t DENSITY_ENTRIES = 128;
    static constexpr size_t ZEROPC_DENSITY_BASE = 112;             // slots 112..127

    struct PageLeadEntry {
        uint64_t touched_mask = 0;  // 8 B: 64-bit bitmap of demanded or prefetched lines on this 4KB page
        uint32_t page_tag = 0;      // 4 B: (hash64(ev.page) >> 6) & 0xFFFFFFFFu
        uint32_t last_cycle = 0;    // 4 B: cycle of last distinct demand access on this page
        uint16_t ema_dt = 0;        // 2 B: EWMA cycles between distinct cache-line accesses (0=unmeasured)
        int8_t dom_delta = 0;       // 1 B: dominant signed intra-page delta [-8, +8]
        uint8_t delta_conf = 0;     // 1 B: 0..15 confidence counter
        uint8_t last_offset = 0;    // 1 B: last demanded cache-line offset [0..63]
        uint8_t pf_frontier = 0;    // 1 B: [5:0]=furthest prefetched offset, [7:6]=ctx_idx[1:0]
        uint8_t dense_count = 0;    // 1 B: [5:0]=unique demand lines (0..63), [6]=ctx_idx[2], [7]=mid_flushed
        uint8_t flags = 0;          // 1 B: [0]=valid, [1]=zero_pc_seen, [2]=monotone_fwd, [3]=monotone_rev, [7:4]=ctx_idx[6:3]

        bool valid() const { return (flags & 0x01u) != 0u; }
        bool zero_pc_seen() const { return (flags & 0x02u) != 0u; }
        uint8_t frontier() const { return static_cast<uint8_t>(pf_frontier & 0x3Fu); }
        uint8_t get_dense_count() const { return static_cast<uint8_t>(dense_count & 0x3Fu); }
        bool mid_flushed() const { return (dense_count & 0x80u) != 0u; }

        void set_frontier(uint8_t off) {
            pf_frontier = static_cast<uint8_t>((pf_frontier & 0xC0u) | (off & 0x3Fu));
        }

        void set_dense_count(uint8_t dc) {
            dense_count = static_cast<uint8_t>((dense_count & 0xC0u) | (dc & 0x3Fu));
        }

        void set_mid_flushed(bool v) {
            if (v) dense_count |= 0x80u;
            else dense_count &= static_cast<uint8_t>(~0x80u);
        }

        uint8_t ctx_idx() const {
            return static_cast<uint8_t>((((flags >> 4) & 0x0Fu) << 3) |
                                        (((dense_count >> 6) & 0x01u) << 2) |
                                        ((pf_frontier >> 6) & 0x03u));
        }

        void set_ctx_idx(uint8_t idx) {
            const uint8_t v = static_cast<uint8_t>(idx & 0x7Fu);
            flags = static_cast<uint8_t>((flags & 0x0Fu) | (((v >> 3) & 0x0Fu) << 4));
            dense_count = static_cast<uint8_t>((dense_count & 0xBFu) | (((v >> 2) & 0x01u) << 6));
            pf_frontier = static_cast<uint8_t>((pf_frontier & 0x3Fu) | ((v & 0x03u) << 6));
        }
    };
    static_assert(sizeof(PageLeadEntry) == 24, "PageLeadEntry must be exactly 24 bytes");

    struct StreamDensityEntry {
        uint16_t ctx_tag = 0;     // 2 B
        uint8_t ema_density = 0;  // 1 B
        int8_t ema_delta = 0;     // 1 B
        uint8_t pf_useful = 0;    // 1 B
        uint8_t pf_total = 0;     // 1 B
        uint8_t late_cnt = 0;     // 1 B
        uint8_t hit_cnt = 0;      // 1 B
    };
    static_assert(sizeof(StreamDensityEntry) == 8, "StreamDensityEntry must be exactly 8 bytes");

    struct TimelinessState {
        uint32_t global_ema_dt = 64;
        uint32_t zero_pc_ema_density = 0;
        uint32_t late_events = 0;
        uint32_t timely_events = 0;
        uint32_t access_cnt = 0;
        uint32_t s6_throttled_cnt = 0;
        uint32_t pad[10]{};
    };
    static_assert(sizeof(TimelinessState) == 64, "TimelinessState must be exactly 64 bytes");

    static constexpr size_t STORAGE_BYTES =
        PAGE_ENTRIES * sizeof(PageLeadEntry) +       // 6,144 B
        PAGE_SETS * sizeof(uint8_t) +                //    64 B
        DENSITY_ENTRIES * sizeof(StreamDensityEntry) +  // 1,024 B
        sizeof(TimelinessState);                     //    64 B
    static_assert(STORAGE_BYTES == 7296, "TimelinessLeadStreamer must be exactly 7,296 bytes");

    struct LeadWindow {
        uint8_t start_k = 1;
        uint8_t end_k = 1;
        uint8_t max_issue = 1;
    };

    TimelinessLeadStreamer() { reset(); }

    void reset() {
        for (auto& e : page_table_) e = PageLeadEntry{};
        for (auto& r : page_rr_) r = 0;
        for (auto& d : density_table_) d = StreamDensityEntry{};
        state_ = TimelinessState{};
    }

    // Method 1: Called on every prefetcher_cache_operate
    void observe(const AccessEvent& ev, uint32_t avg_fill_lat) {
        (void)avg_fill_lat;
        // Long-horizon O(1) half-life aging: decay 1 density slot every 256 accesses
        // (full 128-slot sweep every 32,768 accesses) so phase changes over 25M-100M never lock stale.
        ++state_.access_cnt;
        if ((state_.access_cnt & 255u) == 0u) {
            const size_t decay_idx = static_cast<size_t>((state_.access_cnt >> 8) & 127u);
            auto& d = density_table_[decay_idx];
            d.pf_useful = static_cast<uint8_t>(d.pf_useful >> 1);
            d.pf_total = static_cast<uint8_t>(d.pf_total >> 1);
            d.late_cnt = static_cast<uint8_t>(d.late_cnt >> 1);
        }

        const uint64_t h = hash64(ev.page);
        const size_t set_idx = static_cast<size_t>(h & (PAGE_SETS - 1u));
        const uint32_t ptag = static_cast<uint32_t>((h >> 6) & 0xFFFFFFFFu);
        const uint8_t off = static_cast<uint8_t>(ev.page_offset & 63u);
        const uint32_t now32 = static_cast<uint32_t>(ev.cycle);
        const size_t base = set_idx * PAGE_WAYS;

        size_t hit_way = PAGE_WAYS;
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            const auto& e = page_table_[base + w];
            if (e.valid() && e.page_tag == ptag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way == PAGE_WAYS) {
            // Miss: pick invalid way, else true LRU (oldest last_cycle), tie-break by page_rr_
            size_t vic = PAGE_WAYS;
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                if (!page_table_[base + w].valid()) {
                    vic = w;
                    break;
                }
            }
            if (vic == PAGE_WAYS) {
                const uint8_t start_w = static_cast<uint8_t>(page_rr_[set_idx] & 3u);
                vic = start_w;
                uint32_t max_age = now32 - page_table_[base + start_w].last_cycle;
                for (size_t k = 1; k < PAGE_WAYS; ++k) {
                    const size_t w = (static_cast<size_t>(start_w) + k) & 3u;
                    const uint32_t age = now32 - page_table_[base + w].last_cycle;
                    if (age > max_age) {
                        max_age = age;
                        vic = w;
                    }
                }
                page_rr_[set_idx] = static_cast<uint8_t>((vic + 1u) & 3u);
                flush_density_on_evict(page_table_[base + vic]);
            }
            init_page_entry(page_table_[base + vic], ptag, off, now32, ev.ip);
            return;
        }

        auto& e = page_table_[base + hit_way];

        // If all prior lines on this page were evicted from L2 (or page sat idle >16K cycles and now misses),
        // treat as a clean new visit so early page-entry ramp-up works on subsequent passes.
        if (e.touched_mask == 0ULL || ((now32 - e.last_cycle) > 16384u && ev.cache_hit == 0u)) {
            flush_density_on_evict(e);
            init_page_entry(e, ptag, off, now32, ev.ip);
            return;
        }

        const bool bit_was_zero = ((e.touched_mask >> off) & 1ULL) == 0ULL;
        e.touched_mask |= (uint64_t{1} << off);

        // Track timely vs late demand hits on previously touched (prefetched) lines
        // both globally and in per-stream density_table_ counters.
        if (!bit_was_zero) {
            auto& d = density_table_[e.ctx_idx()];
            if (ev.useful_prefetch) {
                ++state_.timely_events;
                if (d.pf_useful < d.pf_total) ++d.pf_useful;
            } else if (ev.cache_hit == 0u && off != e.last_offset) {
                ++state_.late_events;
                if (d.pf_useful < d.pf_total) ++d.pf_useful;
                if (d.late_cnt < d.pf_useful) ++d.late_cnt;
            }
        }

        if (ev.ip == 0u) {
            e.flags |= 0x02u;
            e.set_ctx_idx(zero_pc_density_idx(e.dom_delta));
        }

        // Distinguish genuine stream progression (including timely L2 prefetch hits & L1D prefetch triggers)
        // from repeat L2 demand hits to already-demanded lines.
        const bool is_new_line = (off != e.last_offset) &&
                                 (bit_was_zero || (ev.cache_hit == 0u) ||
                                  ev.useful_prefetch || ev.is_prefetch_trigger);
        if (!is_new_line) return;

        // 1. Update unique demand line counter (capped at 63)
        uint8_t dc = e.get_dense_count();
        if (dc < 63u) {
            ++dc;
            e.set_dense_count(dc);
        }

        // 2. Measure per-page velocity (ema_dt) & global velocity fallback
        const uint32_t dt_raw = now32 - e.last_cycle;
        const uint32_t dt = std::clamp<uint32_t>(dt_raw, 1u, 1024u);
        e.ema_dt = (e.ema_dt == 0u)
                       ? static_cast<uint16_t>(dt)
                       : static_cast<uint16_t>((3u * static_cast<uint32_t>(e.ema_dt) + dt) >> 2);
        state_.global_ema_dt =
            std::clamp<uint32_t>((15u * state_.global_ema_dt + dt) >> 4, 4u, 1024u);
        e.last_cycle = now32;

        // 3. Update signed dominant delta & confidence (bi-directional + OoO monotone resilient)
        const int32_t d = static_cast<int32_t>(off) - static_cast<int32_t>(e.last_offset);
        const int32_t abs_d = (d < 0) ? -d : d;
        if (d >= 1 && d <= 3) {
            e.flags = static_cast<uint8_t>((e.flags | 0x04u) & ~0x08u);  // monotone_fwd
        } else if (d <= -1 && d >= -3) {
            e.flags = static_cast<uint8_t>((e.flags | 0x08u) & ~0x04u);  // monotone_rev
        }

        if (e.dom_delta != 0 && d == static_cast<int32_t>(e.dom_delta) && abs_d <= 8) {
            e.delta_conf = static_cast<uint8_t>(std::min<uint32_t>(15u, static_cast<uint32_t>(e.delta_conf) + 2u));
        } else if ((e.dom_delta == 1 && d >= 1 && d <= 3) ||
                   (e.dom_delta == -1 && d <= -1 && d >= -3)) {
            // Resilient to L1D OoO / L1D-prefetcher small-gap jumps on dense unit streams
            e.delta_conf = static_cast<uint8_t>(std::min<uint32_t>(15u, static_cast<uint32_t>(e.delta_conf) + 1u));
        } else {
            if (e.delta_conf > 0u) --e.delta_conf;
            if (e.delta_conf == 0u && abs_d >= 1 && abs_d <= 8) {
                e.dom_delta = static_cast<int8_t>(d);
                if (e.zero_pc_seen()) {
                    e.set_ctx_idx(zero_pc_density_idx(e.dom_delta));
                }
                // Check historical density for immediate 2nd-access page-entry ramp-up
                int8_t hist_delta = 0;
                const uint8_t hist_dens = query_hist_density(ev.ip, e.dom_delta, &hist_delta);
                const bool fast_confirm =
                    (hist_dens >= 24u) &&
                    ((hist_delta == e.dom_delta) || (ev.ip == 0u && (d == 1 || d == -1)));
                e.delta_conf = fast_confirm ? 2u : 1u;
            }
        }
        e.last_offset = off;

        // 4. Mid-page density warm-up milestones (enables immediate ramp-up before 256-page eviction)
        if (dc == 16u || dc == 32u || dc == 48u) {
            update_density_milestone(ev.ip, e, dc);
        }
    }

    // Method 2: O(4) per-page 64-bit touched_mask dedup & L2 eviction coherency hooks
    bool is_touched(uint64_t page, uint8_t offset) const {
        const PageLeadEntry* e = find_page(page);
        if (e == nullptr) return false;
        return ((e->touched_mask >> (offset & 63u)) & 1ULL) != 0ULL;
    }

    void mark_prefetched(uint64_t page, uint8_t offset) {
        PageLeadEntry* e = find_page_mut(page);
        if (e == nullptr) return;
        const uint8_t off = static_cast<uint8_t>(offset & 63u);
        const uint64_t bit = (uint64_t{1} << off);
        if ((e->touched_mask & bit) != 0ULL) return;  // Prevent double-counting
        e->touched_mask |= bit;
        const uint8_t cur_f = e->frontier();
        if (e->dom_delta < 0) {
            if (off < cur_f) e->set_frontier(off);
        } else {
            if (off > cur_f) e->set_frontier(off);
        }
        auto& d = density_table_[e->ctx_idx()];
        if (d.pf_total >= 120u) {
            d.pf_useful = static_cast<uint8_t>(d.pf_useful >> 1);
            d.pf_total = static_cast<uint8_t>(d.pf_total >> 1);
            d.late_cnt = static_cast<uint8_t>(d.late_cnt >> 1);
        }
        ++d.pf_total;
    }

    // Per-stream closed-loop accuracy & late-rate lookup from density_table_
    void query_stream_perf(uint64_t ip, int8_t dom_delta,
                           double& out_acc, double& out_late, uint8_t& out_tot) const {
        if (ip == 0u) {
            const auto& d = density_table_[zero_pc_density_idx(dom_delta)];
            out_tot = d.pf_total;
            out_acc = (d.pf_total > 0u)
                          ? (static_cast<double>(d.pf_useful) / static_cast<double>(d.pf_total))
                          : 0.5;
            out_late = (d.pf_useful >= 4u)
                           ? (static_cast<double>(d.late_cnt) / static_cast<double>(d.pf_useful))
                           : 0.0;
            return;
        }
        uint8_t idx = 0;
        uint16_t tag = 0;
        pc_density_slot(ip, idx, tag);
        const auto& d = density_table_[idx];
        if (d.ctx_tag == tag && d.pf_total > 0u) {
            out_tot = d.pf_total;
            out_acc = static_cast<double>(d.pf_useful) / static_cast<double>(d.pf_total);
            out_late = (d.pf_useful >= 4u)
                           ? (static_cast<double>(d.late_cnt) / static_cast<double>(d.pf_useful))
                           : 0.0;
            return;
        }
        out_tot = 0u;
        out_acc = 0.5;
        out_late = 0.0;
    }

    void on_evict_l2(uint64_t evicted_cl) {
        if (evicted_cl == 0u) return;
        const uint64_t page = evicted_cl >> 6;
        const uint8_t off = static_cast<uint8_t>(evicted_cl & 63u);
        PageLeadEntry* e = find_page_mut(page);
        if (e != nullptr) {
            e->touched_mask &= ~(uint64_t{1} << off);
        }
    }

    // Method 3: Physics-based lead-distance & anti-late window for s1_ip_stride and s0_next_line
    LeadWindow compute_lead_window(const AccessEvent& ev, int16_t stride,
                                   uint8_t base_max_la, uint8_t base_max_issue,
                                   uint32_t avg_fill_lat, double prec, double late_rate,
                                   uint16_t samples, uint8_t bw_pressure, bool /*bw_hi*/) const {
        if (base_max_la == 0u || base_max_issue == 0u) {
            return LeadWindow{1u, base_max_la, base_max_issue};
        }

        const PageLeadEntry* e = find_page(ev.page);
        const uint32_t entry_ema_dt =
            (e != nullptr && e->ema_dt > 0u) ? static_cast<uint32_t>(e->ema_dt) : state_.global_ema_dt;
        const uint8_t dense_count = (e != nullptr) ? e->get_dense_count() : 1u;

        // Sparse / Low-Accuracy Safety Gate (protects mcf_s & LimitBW)
        if (entry_ema_dt > 200u || (samples >= 16u && prec < 0.55)) {
            return LeadWindow{1u, base_max_la, base_max_issue};
        }

        const uint32_t dt = std::max<uint32_t>(entry_ema_dt, 4u);
        const uint32_t fill = std::clamp<uint32_t>(avg_fill_lat, 32u, 400u);
        const uint32_t raw_lead = (fill + dt - 1u) / dt;

        const int8_t eff_delta = (stride != 0 && stride >= -8 && stride <= 8)
                                     ? static_cast<int8_t>(stride)
                                     : ((e != nullptr && e->dom_delta != 0) ? e->dom_delta : int8_t{1});
        double st_acc = 0.5;
        double st_late = 0.0;
        uint8_t st_tot = 0u;
        query_stream_perf(ev.ip, eff_delta, st_acc, st_late, st_tot);
        const double eff_late = (st_tot >= 16u && st_acc >= 0.60) ? std::max(late_rate, st_late) : late_rate;

        // Dynamic Accuracy & BW-Aware Lead Cap (unlocks 20-24 lead on verified late streams at bp<=1, dram_bw<9)
        uint8_t max_lead = base_max_la;
        if (samples >= 16u) {
            if (bw_pressure == 0u && prec >= 0.80 && eff_late >= 0.50) {
                max_lead = 24u;
            } else if (bw_pressure == 0u && prec >= 0.72) {
                max_lead = 16u;
            } else if (bw_pressure == 1u && prec >= 0.82 && eff_late >= 0.50 && ev.dram_bw < 9u) {
                max_lead = 20u;
            } else if (bw_pressure == 1u && prec >= 0.75) {
                max_lead = 14u;
            } else if (bw_pressure == 2u && prec >= 0.78) {
                max_lead = 8u;
            } else if (bw_pressure >= 3u && prec >= 0.82) {
                max_lead = 5u;
            }
        }

        const uint32_t hi_cap = std::max<uint32_t>(base_max_la, max_lead);
        const uint8_t end_k = static_cast<uint8_t>(
            std::clamp<uint32_t>(std::max<uint32_t>(base_max_la, raw_lead), base_max_la, hi_cap));

        // Controlled Anti-Late Frontier Jump: never skip >3 lines or create page-entry dead zones
        // (touched_mask already jumps straight to the frontier in O(1) during steady state)
        uint8_t start_k = 1u;
        if (samples >= 16u && eff_late > 0.50 && prec >= 0.72 && bw_pressure <= 1u &&
            dt * 3u < fill && end_k >= 6u && dense_count >= 4u) {
            const uint32_t skip = (eff_late >= 0.70) ? std::min<uint32_t>(3u, raw_lead >> 2)
                                                     : std::min<uint32_t>(2u, raw_lead >> 3);
            const uint32_t max_skip = std::min<uint32_t>(3u, static_cast<uint32_t>(end_k - 1u));
            start_k = static_cast<uint8_t>(std::clamp<uint32_t>(skip, 1u, max_skip));
        }

        // Early Dense Page-Entry Ramp-Up (rapidly builds lead from k=1..20 without skipping near lines)
        const uint8_t hist_ema_density = query_hist_density(ev.ip, eff_delta, nullptr);

        uint8_t max_issue = base_max_issue;
        if (dense_count <= 4u && hist_ema_density >= 20u && samples >= 16u &&
            prec >= 0.72 && bw_pressure <= 1u && ev.dram_bw < 9u) {
            const uint8_t ramp_deg =
                (bw_pressure == 0u || (prec >= 0.82 && eff_late >= 0.50)) ? 5u : 4u;
            max_issue = std::max<uint8_t>(base_max_issue, ramp_deg);
        } else if (samples >= 16u && eff_late > 0.50 && prec >= 0.78 &&
                   bw_pressure <= 1u && ev.dram_bw < 9u) {
            max_issue = std::min<uint8_t>(static_cast<uint8_t>(base_max_issue + 1u), 5u);
        }

        return LeadWindow{start_k, end_k, max_issue};
    }

    // Method 4: Zero-PC / Bi-Directional Page-Velocity Streamer + Multi-Specialist Late-Offset Lead Booster.
    // Returns number of high-confidence proposals emitted under SPEC_ID = 6.
    template <typename CreditT>
    size_t operate_zeropc_and_spatial_boost(const AccessEvent& ev, uint8_t bw_pressure, bool bw_hi,
                                            uint32_t avg_fill_lat,
                                            double s6_hi_prec, double s6_hi_late, uint16_t s6_hi_samples,
                                            double s6_lo_prec, double s6_lo_late, uint16_t s6_lo_samples,
                                            uint8_t s1_issued,
                                            const CreditT& credit,
                                            ProposalList& spatial_proposals) {
        const PageLeadEntry* e = find_page(ev.page);
        if (e == nullptr) return 0u;

        const size_t orig_prop_count = spatial_proposals.count;
        const uint32_t entry_ema_dt =
            (e->ema_dt > 0u) ? static_cast<uint32_t>(e->ema_dt) : state_.global_ema_dt;
        const uint32_t dt = std::max<uint32_t>(entry_ema_dt, 4u);
        const uint32_t fill = std::clamp<uint32_t>(avg_fill_lat, 32u, 400u);
        const uint32_t raw_lead = (fill + dt - 1u) / dt;

        size_t hiconf_emitted = 0u;

        // -------------------------------------------------------------------------
        // Part A: Zero-PC (ev.ip == 0) & Bi-Directional Page-Velocity Streamer
        // -------------------------------------------------------------------------
        const bool hi_conf = (e->delta_conf >= 5u);
        const double s6_prec = hi_conf ? s6_hi_prec : s6_lo_prec;
        const double s6_late = hi_conf ? s6_hi_late : s6_lo_late;
        const uint16_t s6_samples = hi_conf ? s6_hi_samples : s6_lo_samples;

        const int32_t dom_d = static_cast<int32_t>(e->dom_delta);
        const int32_t abs_d = (dom_d < 0) ? -dom_d : dom_d;
        const uint8_t hist_ema_density = query_hist_density(ev.ip, e->dom_delta, nullptr);
        const bool trigger = (ev.ip == 0u) || (s1_issued == 0u && e->delta_conf >= 3u);
        const bool conf_ok = (e->delta_conf >= 3u) ||
                             (e->delta_conf >= 2u && hist_ema_density >= 24u && bw_pressure <= 1u);

        if (trigger && e->ema_dt > 0u && e->ema_dt <= 200u &&
            dom_d != 0 && abs_d <= 4 && conf_ok) {
            double st_acc = 0.5;
            double st_late = 0.0;
            uint8_t st_tot = 0u;
            query_stream_perf(ev.ip, e->dom_delta, st_acc, st_late, st_tot);
            const double eff_late = (st_tot >= 16u && st_acc >= 0.60) ? std::max(s6_late, st_late) : s6_late;

            const bool bucket_verified_hi = (s6_samples >= 16u && s6_prec >= 0.72);
            const double suppress_lo_th = bucket_verified_hi ? 0.18 : 0.28;
            const double suppress_hi_th = bucket_verified_hi ? 0.35 : 0.50;
            const double marginal_th = bucket_verified_hi ? 0.32 : 0.45;

            const bool stream_suppress =
                (st_tot >= 16u) &&
                ((bw_pressure >= 2u && st_acc < suppress_hi_th) ||
                 (bw_pressure <= 1u && st_acc < suppress_lo_th));
            const bool bucket_suppress = (s6_samples >= 16u) && (s6_prec < 0.35);

            bool is_probe = false;
            bool allow_part_a = true;
            if (stream_suppress || bucket_suppress) {
                ++state_.s6_throttled_cnt;
                if (bw_pressure == 0u && ((state_.s6_throttled_cnt & 31u) == 0u)) {
                    is_probe = true;
                } else {
                    allow_part_a = false;
                }
            }

            if (allow_part_a) {
                const bool verified = (s6_samples >= 16u);
                uint8_t max_lead = 4u;
                uint8_t budget = 2u;
                bool force_no_l2 = false;

                if (is_probe) {
                    max_lead = 1u;
                    budget = 1u;
                    force_no_l2 = true;
                } else if (bw_pressure == 0u) {
                    if (verified && s6_prec >= 0.80 && eff_late >= 0.50) {
                        max_lead = 24u;
                        budget = 5u;
                    } else if (verified && s6_prec >= 0.72) {
                        max_lead = 16u;
                        budget = 4u;
                    } else if (!verified || s6_prec >= 0.55) {
                        max_lead = hi_conf ? 8u : 6u;
                        budget = hi_conf ? 3u : 2u;
                    } else {
                        max_lead = 4u;
                        budget = 1u;
                    }
                } else if (bw_pressure == 1u) {
                    if (verified && s6_prec >= 0.82 && eff_late >= 0.50 && ev.dram_bw < 9u) {
                        max_lead = 20u;
                        budget = 4u;
                    } else if (verified && s6_prec >= 0.75) {
                        max_lead = 14u;
                        budget = 3u;
                    } else if (!verified || s6_prec >= 0.55) {
                        max_lead = 6u;
                        budget = 2u;
                    } else {
                        max_lead = 3u;
                        budget = 1u;
                    }
                } else if (bw_pressure == 2u) {
                    if (verified && s6_prec >= 0.78) {
                        max_lead = 8u;
                        budget = 2u;
                    } else if (verified && s6_prec >= 0.60) {
                        max_lead = 4u;
                        budget = 2u;
                    } else if (!verified) {
                        max_lead = 3u;
                        budget = 1u;
                    } else {
                        max_lead = 0u;
                        budget = 0u;
                    }
                } else {  // bw_pressure >= 3u (saturated LimitBW)
                    if (verified && s6_prec >= 0.82) {
                        max_lead = 5u;
                        budget = 1u;
                    } else if (verified && s6_prec >= 0.78) {
                        max_lead = 4u;
                        budget = 1u;
                    } else {
                        max_lead = 0u;
                        budget = 0u;
                    }
                }

                // Per-stream marginal accuracy cap
                if (!is_probe && st_tot >= 16u && st_acc < marginal_th) {
                    max_lead = std::min<uint8_t>(max_lead, 4u);
                    budget = std::min<uint8_t>(budget, 1u);
                    force_no_l2 = true;
                }

                if (max_lead > 0u && budget > 0u) {
                    const uint8_t min_lead = std::min<uint8_t>(2u, max_lead);
                    const uint8_t end_k = is_probe
                                              ? 1u
                                              : static_cast<uint8_t>(std::clamp<uint32_t>(raw_lead, min_lead, max_lead));

                    uint8_t start_k = 1u;
                    if (!is_probe && !force_no_l2 && verified && eff_late > 0.50 &&
                        s6_prec >= 0.72 && bw_pressure <= 1u && dt * 3u < fill &&
                        end_k >= 6u && e->get_dense_count() >= 4u) {
                        const uint32_t skip = (eff_late >= 0.70) ? std::min<uint32_t>(3u, raw_lead >> 2)
                                                                 : std::min<uint32_t>(2u, raw_lead >> 3);
                        const uint32_t max_skip = std::min<uint32_t>(3u, static_cast<uint32_t>(end_k - 1u));
                        start_k = static_cast<uint8_t>(std::clamp<uint32_t>(skip, 1u, max_skip));
                    }

                    // Immediate page-entry ramp-up on historically dense pages
                    if (!is_probe && !force_no_l2 && e->get_dense_count() <= 4u &&
                        hist_ema_density >= 24u && bw_pressure <= 1u && ev.dram_bw < 9u &&
                        (!verified || s6_prec >= 0.72)) {
                        const uint8_t ramp_b =
                            (bw_pressure == 0u || (verified && s6_prec >= 0.82 && eff_late >= 0.50)) ? 5u : 4u;
                        budget = std::max<uint8_t>(budget, ramp_b);
                    }

                    const bool fill_l2 = !force_no_l2 && (e->delta_conf >= 4u && bw_pressure <= 2u);
                    const uint8_t priority = (hi_conf && !force_no_l2) ? 170u : 145u;
                    const uint8_t zbit = (ev.ip == 0u) ? 4u : 0u;
                    const uint8_t cbit = hi_conf ? 1u : 0u;

                    uint8_t emitted = 0u;
                    for (uint8_t k = start_k; k <= end_k && emitted < budget; ++k) {
                        const int32_t target_off =
                            static_cast<int32_t>(ev.page_offset) + static_cast<int32_t>(k) * dom_d;
                        if (target_off < 0 || target_off >= 64) break;  // STRICT 4KB physical page invariant
                        if (((e->touched_mask >> static_cast<uint32_t>(target_off)) & 1ULL) != 0ULL) {
                            continue;
                        }
                        const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(target_off);
                        if ((pf_cl >> 6) != ev.page) break;

                        const uint8_t bkt = static_cast<uint8_t>(zbit | cbit | ((k >= 3u) ? 2u : 0u));
                        if (spatial_proposals.push(pf_cl, SPEC_ID, bkt, fill_l2, priority)) {
                            ++emitted;
                            if (hi_conf && !force_no_l2) ++hiconf_emitted;
                        }
                    }
                }
            }
        }

        // -------------------------------------------------------------------------
        // Part B: Expanded Multi-Specialist Late-Offset Lead Booster (s2/s3/s4/s5)
        // Strictly gated to non-congested DRAM BW (bp <= 1 && dram_bw < 9) and monotone stride coherence for s2/s4.
        // -------------------------------------------------------------------------
        const uint8_t boost_bkt = (ev.ip == 0u) ? 7u : 3u;
        const bool boost_prec_ok =
            (credit.sample_count(SPEC_ID, boost_bkt, bw_hi) < 16u) ||
            (credit.precision(SPEC_ID, boost_bkt, bw_hi) >= 0.45);

        if (bw_pressure <= 1u && ev.dram_bw < 9u && boost_prec_ok && orig_prop_count > 0u &&
            e->ema_dt > 0u && static_cast<uint32_t>(e->ema_dt) < (fill >> 1)) {
            int32_t best_d = 0;
            double best_score = -1.0;
            int32_t best_abs_d = 0;
            double best_prec = 0.0;
            double best_late = 0.0;

            for (size_t i = 0; i < orig_prop_count; ++i) {
                const auto& p = spatial_proposals.items[i];
                bool is_s2_s4 = false;
                bool eligible = false;
                if (p.specialist_id == 3u || p.specialist_id == 5u) {
                    // Strided BOP (s3 bit1==0) or Velocity (s5 bit1==0)
                    eligible = ((p.bucket_id & 2u) == 0u);
                } else if (p.specialist_id == 2u || p.specialist_id == 4u) {
                    // High-confidence s2 (page_delta_sig) or s4 (rl_tile_offset)
                    eligible = ((p.bucket_id & 1u) != 0u);
                    is_s2_s4 = true;
                }
                if (!eligible) continue;
                if ((p.pf_cl_addr >> 6) != ev.page) continue;

                const int32_t p_off = static_cast<int32_t>(p.pf_cl_addr & 63u);
                const int32_t d = p_off - static_cast<int32_t>(ev.page_offset);
                const int32_t ad = (d < 0) ? -d : d;
                if (ad < 1 || ad > 8) continue;

                // For s2/s4, only extrapolate when the active page is genuinely striding in direction d
                if (is_s2_s4) {
                    const bool stride_coherent =
                        (e->dom_delta == d) ||
                        (e->delta_conf >= 2u &&
                         ((d > 0 && e->dom_delta > 0) || (d < 0 && e->dom_delta < 0)));
                    if (!stride_coherent) continue;
                }

                if (credit.sample_count(p.specialist_id, p.bucket_id, bw_hi) < 12u) continue;
                const double p_prec = credit.precision(p.specialist_id, p.bucket_id, bw_hi);
                const double p_late = credit.late_rate(p.specialist_id, p.bucket_id, bw_hi);
                if (is_s2_s4) {
                    const double min_p = (bw_pressure == 0u) ? 0.72 : 0.78;
                    if (p_prec < min_p || p_late < 0.50) continue;
                } else if (bw_pressure == 0u) {
                    if (p_prec < 0.68 || p_late < 0.48) continue;
                } else {
                    if (p_prec < 0.72 || p_late <= 0.45) continue;
                }

                const double sc = p_prec * static_cast<double>(p.priority);
                if (sc > best_score || (sc == best_score && ad > best_abs_d)) {
                    best_score = sc;
                    best_d = d;
                    best_abs_d = ad;
                    best_prec = p_prec;
                    best_late = p_late;
                }
            }

            if (best_d != 0) {
                auto try_push_mult = [&](int32_t mult, uint8_t prio) {
                    const int32_t t_off = static_cast<int32_t>(ev.page_offset) + mult * best_d;
                    if (t_off < 0 || t_off >= 64) return;  // STRICT 4KB physical page invariant
                    if (((e->touched_mask >> static_cast<uint32_t>(t_off)) & 1ULL) != 0ULL) return;
                    const uint64_t pf_cl = (ev.page << 6) | static_cast<uint64_t>(t_off);
                    if ((pf_cl >> 6) != ev.page) return;
                    if (spatial_proposals.push(pf_cl, SPEC_ID, boost_bkt, true, prio)) {
                        ++hiconf_emitted;
                    }
                };
                try_push_mult(2, 165u);
                if (raw_lead >= 5u) {
                    try_push_mult(3, 160u);
                }
                if (bw_pressure == 0u && ev.dram_bw <= 5u && best_prec >= 0.80 &&
                    best_late >= 0.60 && raw_lead >= 8u) {
                    try_push_mult(4, 155u);
                }
            }
        }

        return hiconf_emitted;
    }

private:
    static uint64_t hash64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }

    static uint8_t zero_pc_density_idx(int8_t dom_delta) {
        return static_cast<uint8_t>(ZEROPC_DENSITY_BASE +
                                    (static_cast<uint32_t>(static_cast<int32_t>(dom_delta) + 8) & 15u));
    }

    static void pc_density_slot(uint64_t ip, uint8_t& out_idx, uint16_t& out_tag) {
        const uint64_t h = hash64(ip);
        uint32_t idx = static_cast<uint32_t>(h & (DENSITY_ENTRIES - 1u));
        if (idx >= ZEROPC_DENSITY_BASE) {
            idx = static_cast<uint32_t>((h >> 7) % ZEROPC_DENSITY_BASE);
        }
        uint16_t tag = static_cast<uint16_t>((h >> 16) & 0xFFFFu);
        if (tag == 0u || tag == 0xFFFFu) tag = 1u;
        out_idx = static_cast<uint8_t>(idx);
        out_tag = tag;
    }

    const PageLeadEntry* find_page(uint64_t page) const {
        const uint64_t h = hash64(page);
        const size_t base = static_cast<size_t>(h & (PAGE_SETS - 1u)) * PAGE_WAYS;
        const uint32_t ptag = static_cast<uint32_t>((h >> 6) & 0xFFFFFFFFu);
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            const auto& e = page_table_[base + w];
            if (e.valid() && e.page_tag == ptag) return &e;
        }
        return nullptr;
    }

    PageLeadEntry* find_page_mut(uint64_t page) {
        const uint64_t h = hash64(page);
        const size_t base = static_cast<size_t>(h & (PAGE_SETS - 1u)) * PAGE_WAYS;
        const uint32_t ptag = static_cast<uint32_t>((h >> 6) & 0xFFFFFFFFu);
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            auto& e = page_table_[base + w];
            if (e.valid() && e.page_tag == ptag) return &e;
        }
        return nullptr;
    }

    void init_page_entry(PageLeadEntry& e, uint32_t ptag, uint8_t off, uint32_t now32, uint64_t ip) {
        e = PageLeadEntry{};
        e.touched_mask = (uint64_t{1} << off);
        e.page_tag = ptag;
        e.last_cycle = now32;
        e.ema_dt = 0u;
        e.dom_delta = 0;
        e.delta_conf = 0u;
        e.last_offset = off;
        e.pf_frontier = off;
        e.dense_count = 1u;
        e.flags = static_cast<uint8_t>(0x01u | ((ip == 0u) ? 0x02u : 0x00u));

        if (ip == 0u) {
            e.set_ctx_idx(zero_pc_density_idx(0));
        } else {
            uint8_t idx = 0;
            uint16_t tag = 0;
            pc_density_slot(ip, idx, tag);
            e.set_ctx_idx(idx);
            auto& d = density_table_[idx];
            if (d.ctx_tag == 0u) {
                d = StreamDensityEntry{};
                d.ctx_tag = tag;
            } else if (d.ctx_tag != tag) {
                if (d.hit_cnt <= 2u) {
                    d = StreamDensityEntry{};
                    d.ctx_tag = tag;
                } else {
                    --d.hit_cnt;
                }
            }
        }
    }

    uint8_t query_hist_density(uint64_t ip, int8_t dom_delta, int8_t* out_delta) const {
        if (ip == 0u) {
            const uint8_t zidx = zero_pc_density_idx(dom_delta);
            const auto& d = density_table_[zidx];
            if (d.hit_cnt > 0u) {
                if (out_delta != nullptr) *out_delta = d.ema_delta;
                return d.ema_density;
            }
            if (out_delta != nullptr) *out_delta = dom_delta;
            return static_cast<uint8_t>(std::min<uint32_t>(state_.zero_pc_ema_density, 63u));
        }
        uint8_t idx = 0;
        uint16_t tag = 0;
        pc_density_slot(ip, idx, tag);
        const auto& d = density_table_[idx];
        if (d.ctx_tag == tag && d.hit_cnt > 0u) {
            if (out_delta != nullptr) *out_delta = d.ema_delta;
            return d.ema_density;
        }
        if (out_delta != nullptr) *out_delta = 0;
        return 0u;
    }

    void update_density_milestone(uint64_t ip, PageLeadEntry& e, uint8_t dc) {
        if (ip == 0u || e.zero_pc_seen()) {
            const uint8_t zidx = zero_pc_density_idx(e.dom_delta);
            auto& d = density_table_[zidx];
            d.ctx_tag = 0xFFFFu;
            if (d.hit_cnt == 0u) {
                d.ema_density = dc;
            } else {
                const uint8_t next = static_cast<uint8_t>((3u * static_cast<uint32_t>(d.ema_density) + dc) >> 2);
                if (next > d.ema_density) d.ema_density = next;
                else if (d.hit_cnt == 1u && dc >= 32u && d.ema_density < 24u) d.ema_density = 24u;
            }
            if (e.delta_conf >= 2u && e.dom_delta != 0) d.ema_delta = e.dom_delta;
            if (!e.mid_flushed() && d.hit_cnt < 255u) ++d.hit_cnt;

            if (state_.zero_pc_ema_density == 0u) {
                state_.zero_pc_ema_density = dc;
            } else {
                const uint32_t next_z = (3u * state_.zero_pc_ema_density + dc) >> 2;
                if (next_z > state_.zero_pc_ema_density) state_.zero_pc_ema_density = next_z;
            }
            e.set_mid_flushed(true);
            return;
        }

        uint8_t idx = 0;
        uint16_t tag = 0;
        pc_density_slot(ip, idx, tag);
        e.set_ctx_idx(idx);
        auto& d = density_table_[idx];
        if (d.ctx_tag != tag) {
            d = StreamDensityEntry{};
            d.ctx_tag = tag;
        }
        if (d.hit_cnt == 0u) {
            d.ema_density = dc;
        } else {
            const uint8_t next = static_cast<uint8_t>((3u * static_cast<uint32_t>(d.ema_density) + dc) >> 2);
            if (next > d.ema_density) d.ema_density = next;
            else if (d.hit_cnt == 1u && dc >= 32u && d.ema_density < 24u) d.ema_density = 24u;
        }
        if (e.delta_conf >= 2u && e.dom_delta != 0) d.ema_delta = e.dom_delta;
        if (!e.mid_flushed() && d.hit_cnt < 255u) ++d.hit_cnt;
        e.set_mid_flushed(true);
    }

    void flush_density_on_evict(const PageLeadEntry& e) {
        if (!e.valid()) return;
        const uint8_t dc = e.get_dense_count();
        if (dc == 0u) return;

        if (e.zero_pc_seen()) {
            const uint8_t zidx = zero_pc_density_idx(e.dom_delta);
            auto& d = density_table_[zidx];
            d.ctx_tag = 0xFFFFu;
            d.ema_density = (d.hit_cnt == 0u)
                                ? dc
                                : static_cast<uint8_t>((3u * static_cast<uint32_t>(d.ema_density) + dc) >> 2);
            if (e.delta_conf >= 2u && e.dom_delta != 0) d.ema_delta = e.dom_delta;
            if (!e.mid_flushed() && d.hit_cnt < 255u) ++d.hit_cnt;

            state_.zero_pc_ema_density = (state_.zero_pc_ema_density == 0u)
                                             ? dc
                                             : ((3u * state_.zero_pc_ema_density + dc) >> 2);
            return;
        }

        const uint8_t idx = e.ctx_idx();
        if (idx < ZEROPC_DENSITY_BASE) {
            auto& d = density_table_[idx];
            if (d.ctx_tag != 0u) {
                d.ema_density = (d.hit_cnt == 0u)
                                    ? dc
                                    : static_cast<uint8_t>((3u * static_cast<uint32_t>(d.ema_density) + dc) >> 2);
                if (e.delta_conf >= 2u && e.dom_delta != 0) d.ema_delta = e.dom_delta;
                if (!e.mid_flushed() && d.hit_cnt < 255u) ++d.hit_cnt;
            }
        }
    }

    // Ordered by descending alignment (8, 4, 2, 1) -> zero struct padding, exact 7,296 bytes.
    std::array<PageLeadEntry, PAGE_ENTRIES> page_table_{};           // 6,144 B
    TimelinessState state_{};                                        //    64 B
    std::array<StreamDensityEntry, DENSITY_ENTRIES> density_table_{}; // 1,024 B
    std::array<uint8_t, PAGE_SETS> page_rr_{};                       //    64 B
};

static_assert(sizeof(TimelinessLeadStreamer) == TimelinessLeadStreamer::STORAGE_BYTES,
              "TimelinessLeadStreamer sizeof must match STORAGE_BYTES (7,296 bytes) exactly");

}  // namespace agent_l2c_ns

#endif  // AGENT_L2C_S6_TIMELINESS_LEAD_STREAMER_HPP
