#include "agent_l2c.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>

#include "cache.h"
#include "dpc_api.h"

void agent_l2c::load_env_knobs() {
    if (const char* m = std::getenv("AGENTOPT_ENABLE_MASK")) {
        knobs_.enable_mask = static_cast<uint32_t>(std::strtoul(m, nullptr, 0));
    }
    if (const char* w = std::getenv("AGENTOPT_WARMUP_HINT")) {
        warmup_hint_ = std::strtoull(w, nullptr, 10);
    }
    if (const char* p = std::getenv("AGENTOPT_KNOBS")) {
        // Format: "k1=v1,k2=v2" (used by evolutionary baseline & ablation harness)
        std::stringstream ss(p);
        std::string item;
        while (std::getline(ss, item, ',')) {
            const auto eq = item.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = item.substr(0, eq);
            const std::string v = item.substr(eq + 1);
            if (k == "deg_low") knobs_.max_degree_low_bw = static_cast<uint8_t>(std::stoi(v));
            else if (k == "deg_mid") knobs_.max_degree_mid_bw = static_cast<uint8_t>(std::stoi(v));
            else if (k == "deg_hi") knobs_.max_degree_high_bw = static_cast<uint8_t>(std::stoi(v));
            else if (k == "hi_bw") knobs_.high_bw_thresh = static_cast<uint8_t>(std::stoi(v));
            else if (k == "mid_bw") knobs_.mid_bw_thresh = static_cast<uint8_t>(std::stoi(v));
            else if (k == "prec_low") knobs_.min_prec_low_bw = std::stod(v);
            else if (k == "prec_hi") knobs_.min_prec_high_bw = std::stod(v);
            else if (k == "mshr_cap") knobs_.mshr_fill_l2_cap = std::stod(v);
        }
    }
}

void agent_l2c::prefetcher_initialize() {
    access_seq_ = 0;
    load_env_knobs();
    credit_.reset();
    pc_filter_.reset();
    bw_mon_.reset();
    lookahead_ctrl_.reset();
    s0_next_line_.reset();
    s1_ip_stride_.reset();

    if (const char* out = std::getenv("AGENTOPT_RESIDUAL_OUT")) {
        if (out[0] != '\0') {
            probe_ = std::make_unique<agent_l2c_ns::ResidualProbe>(out);
        }
    }
}

uint32_t agent_l2c::prefetcher_cache_operate(champsim::address addr, champsim::address ip,
                                             uint8_t cache_hit, bool useful_prefetch,
                                             access_type type, uint32_t metadata_in) {
    ++access_seq_;
    const uint64_t raw_addr = addr.to<uint64_t>();
    const uint64_t cl_addr = raw_addr >> LOG2_BLOCK_SIZE;
    const uint8_t bw = get_dram_bw();
    const double mshr_occ = intern_->get_mshr_occupancy_ratio();

    // Update real-time BW congestion monitor & intra-4KB-page sequentiality filter
    bw_mon_.on_access(bw, mshr_occ, cache_hit == 0);
    lookahead_ctrl_.observe_mshr(mshr_occ);
    const uint8_t seq_conf = lookahead_ctrl_.update_page_seq(cl_addr);
    const uint8_t bw_pressure = bw_mon_.bw_pressure();
    const bool bw_hi = (bw_pressure >= 2u) || (bw >= knobs_.high_bw_thresh);
    const uint64_t now_cycle = bw_mon_.current_cycle();

    agent_l2c_ns::AccessEvent ev;
    ev.addr = raw_addr;
    ev.cl_addr = cl_addr;
    ev.page = raw_addr >> LOG2_PAGE_SIZE;
    ev.page_offset = static_cast<uint32_t>((raw_addr >> LOG2_BLOCK_SIZE) & 63u);
    ev.ip = ip.to<uint64_t>();
    ev.cycle = now_cycle;
    ev.cache_hit = cache_hit;
    ev.useful_prefetch = useful_prefetch;
    ev.dram_bw = bw;
    ev.mshr_occ = mshr_occ;
    ev.is_prefetch_trigger = (type == access_type::PREFETCH);

    // 1. Update closed-loop credit, timeliness, and per-PC throttle tracker on demand access
    credit_.on_demand(cl_addr, now_cycle, cache_hit != 0, useful_prefetch,
                      bw_mon_.avg_fill_lat(), pc_filter_);

    // Out-of-band residual probe (only active on train_mine; NEVER read by prefetcher!)
    const long long retired = get_retired_insts(0);
    const bool in_roi = (retired >= static_cast<long long>(warmup_hint_));
    if (probe_) {
        probe_->on_demand_outcome(cl_addr, cache_hit != 0, useful_prefetch, in_roi);
        probe_->on_access(ev, static_cast<uint64_t>(std::max<long long>(0, retired)), warmup_hint_);
    }

    // 2. Specialists observe current access
    if (knobs_.enable_mask & (1u << 0)) s0_next_line_.observe(ev);
    if (knobs_.enable_mask & (1u << 1)) s1_ip_stride_.observe(ev);

    // 3. Query per-PC throttle state & dispatch via AdaptiveLookaheadController
    const bool pc_throttled = pc_filter_.is_throttled(ev.ip);
    const bool pc_noisy = pc_filter_.is_noisy(ev.ip);
    const uint16_t pc_sig = agent_l2c_ns::PcThrottleFilter::encode_pc_sig(ev.ip);

    auto issue_step = [&](uint64_t pf_cl, uint8_t spec_id, uint8_t bucket_id, bool fill_l2) -> bool {
        // Strict hardware invariant: NEVER cross a 4 KB physical page boundary at L2C!
        if ((pf_cl >> 6) != ev.page) return false;
        if (credit_.is_inflight(pf_cl)) return false;
        const champsim::address pf_addr{pf_cl << LOG2_BLOCK_SIZE};
        if (intern_->prefetch_line(pf_addr, fill_l2, 0)) {
            const uint16_t tracked_pc_sig = (spec_id <= 1u) ? pc_sig : 0u;
            if (spec_id <= 1u) pc_filter_.on_issue(ev.ip);
            credit_.record_issue(pf_cl, spec_id, bucket_id, bw_hi, fill_l2,
                                 tracked_pc_sig, now_cycle, pc_filter_);
            bw_mon_.on_prefetch_issue();
            if (probe_) {
                probe_->on_prefetch_issued(spec_id, bucket_id, bw, pf_cl, in_roi);
            }
            return true;
        }
        return false;
    };

    // 4. Specialist 1: IP-Stride with closed-loop adaptive lookahead (+4..+8)
    bool ip_stride_matched = false;
    if (knobs_.enable_mask & (1u << 1)) {
        const uint8_t ip_min_conf = pc_throttled ? 4u : 2u;
        int16_t stride = 0;
        uint8_t conf = 0;
        if (s1_ip_stride_.lookup(ev.ip, ip_min_conf, stride, conf)) {
            ip_stride_matched = true;
            const bool hi_conf = (conf >= 5u);
            const uint8_t bucket = hi_conf ? 2u : 1u;
            const double prec = credit_.precision(1, bucket, bw_hi);
            const double late = credit_.late_rate(1, bucket, bw_hi);
            const uint16_t samples = credit_.sample_count(1, bucket, bw_hi);

            auto dec = lookahead_ctrl_.decide(1, ev.ip, cl_addr, bw_hi, prec, late, samples, seq_conf);

            // Preserve medium-confidence stride caps
            if (!hi_conf) {
                const uint8_t med_cap = bw_hi ? 2u : 4u;
                if (dec.max_lookahead > med_cap) dec.max_lookahead = med_cap;
                if (bw_pressure >= 2u) dec.fill_l2 = false;
            }

            // Anti-deadlock sparse LLC probe when suppressed so CreditTracker catches phase shifts
            if (dec.max_lookahead == 0u) {
                const uint8_t mask = (bw_pressure >= 3u) ? 31u : (bw_hi ? 15u : 7u);
                if (!pc_noisy && (bw_mon_.next_probe_ctr() & mask) == 0u) {
                    const int64_t pf_cl_s = static_cast<int64_t>(cl_addr) + static_cast<int64_t>(stride);
                    if (pf_cl_s > 0 && (static_cast<uint64_t>(pf_cl_s) >> 6) == ev.page) {
                        issue_step(static_cast<uint64_t>(pf_cl_s), 1, bucket, false);
                    }
                }
                return metadata_in;
            }

            // Per-PC noisy filter: never escalate lookahead or fill L2 for a PC with <50% own accuracy!
            if (pc_noisy) {
                if (bw_hi && prec < 0.75) return metadata_in;
                if (!bw_hi && (prec < 0.55 || mshr_occ >= 0.50)) return metadata_in;
                dec.max_lookahead = 1u;
                dec.max_issue = 1u;
                dec.fill_l2 = false;
            }

            // Saturated-BW / MSHR LLC routing
            if (bw_pressure >= 3u && samples >= 16u && prec < 0.50) {
                if ((bw_mon_.next_probe_ctr() & 31u) != 0u) return metadata_in;
                dec.max_lookahead = 1u;
                dec.max_issue = 1u;
                dec.fill_l2 = false;
            }
            bool fill_l2 = dec.fill_l2;
            if (mshr_occ >= knobs_.mshr_fill_l2_cap || (bw_pressure >= 3u && prec < 0.65)) {
                fill_l2 = false;
            }

            uint8_t issued = 0;
            for (uint8_t k = 1; k <= dec.max_lookahead && issued < dec.max_issue; ++k) {
                const int64_t pf_cl_s =
                    static_cast<int64_t>(cl_addr) + static_cast<int64_t>(k) * static_cast<int64_t>(stride);
                if (pf_cl_s <= 0) break;
                const uint64_t pf_cl = static_cast<uint64_t>(pf_cl_s);
                if ((pf_cl >> 6) != ev.page) break;  // Strictly within same 4 KB physical page!
                if (issue_step(pf_cl, 1, bucket, fill_l2)) ++issued;
            }
            return metadata_in;
        }
    }

    // 5. Specialist 0: Next-Line with PageSeqFilter pollution gating & adaptive lookahead (+4..+8)
    // Skip next_line when ip_stride already matched this PC (avoids +1 pollution on non-unit strides)
    if ((knobs_.enable_mask & (1u << 0)) && !ip_stride_matched && !pc_throttled) {
        const uint8_t nl_base_b = (cache_hit != 0) ? 0u : 1u;
        const uint8_t nl_deep_b = (cache_hit != 0) ? 2u : 3u;
        const uint16_t base_samples = credit_.sample_count(0, nl_base_b, bw_hi);
        const uint16_t deep_samples = credit_.sample_count(0, nl_deep_b, bw_hi);
        const double base_prec = credit_.precision(0, nl_base_b, bw_hi);
        const double deep_prec = credit_.precision(0, nl_deep_b, bw_hi);

        // Select active telemetry bucket cleanly across late-miss -> timely-hit transitions
        double eff_prec = base_prec;
        double eff_late = credit_.late_rate(0, nl_base_b, bw_hi);
        uint16_t eff_samples = base_samples;

        if (deep_samples >= 16u && deep_prec >= 0.30) {
            eff_prec = deep_prec;
            eff_late = credit_.late_rate(0, nl_deep_b, bw_hi);
            eff_samples = deep_samples;
        } else if (base_samples >= 16u) {
            eff_prec = base_prec;
            eff_late = credit_.late_rate(0, nl_base_b, bw_hi);
            eff_samples = base_samples;
        } else if (cache_hit != 0) {
            // Inherit miss-side stats briefly when transitioning from late misses to timely hits
            const uint16_t dm_samples = credit_.sample_count(0, 3u, bw_hi);
            const uint16_t bm_samples = credit_.sample_count(0, 1u, bw_hi);
            if (dm_samples >= 16u && credit_.precision(0, 3u, bw_hi) >= 0.30) {
                eff_prec = credit_.precision(0, 3u, bw_hi);
                eff_late = credit_.late_rate(0, 3u, bw_hi);
                eff_samples = dm_samples;
            } else if (bm_samples >= 16u) {
                eff_prec = credit_.precision(0, 1u, bw_hi);
                eff_late = credit_.late_rate(0, 1u, bw_hi);
                eff_samples = bm_samples;
            }
        }

        // Guard against speculative next_line double-prefetching on top of L1D prefetches
        if (ev.is_prefetch_trigger && seq_conf < 3u) {
            if (bw_pressure >= 2u && eff_prec < 0.65) return metadata_in;
            if (eff_samples >= 16u && eff_prec < 0.55 && (bw_pressure >= 1u || mshr_occ >= 0.40)) {
                return metadata_in;
            }
        }

        auto dec = lookahead_ctrl_.decide(0, ev.ip, cl_addr, bw_hi, eff_prec, eff_late,
                                          eff_samples, seq_conf);

        // Gate deep next-line lookahead (>2) on either intra-page sequentiality or very high accuracy
        if (dec.max_lookahead > 2u && seq_conf < 3u && (bw_hi || eff_prec < 0.85)) {
            dec.max_lookahead = bw_hi ? 1u : 2u;
        }
        if (deep_samples >= 16u && deep_prec < 0.30 && dec.max_lookahead > 1u) {
            dec.max_lookahead = 1u;
        }
        if (dec.max_lookahead <= 1u && dec.max_issue > 1u) {
            dec.max_issue = dec.max_lookahead;
        }

        // Anti-deadlock sparse LLC probe when suppressed (only on sequential-leaning pages)
        if (dec.max_lookahead == 0u) {
            const bool allow_probe =
                !pc_noisy &&
                ((!bw_hi && seq_conf >= 2u && (bw_mon_.next_probe_ctr() & 7u) == 0u) ||
                 (bw_hi && bw_pressure < 3u && seq_conf >= 2u &&
                  (bw_mon_.next_probe_ctr() & 15u) == 0u) ||
                 (bw_pressure >= 3u && seq_conf >= 4u && (bw_mon_.next_probe_ctr() & 31u) == 0u));
            if (allow_probe) {
                const uint64_t pf_cl = cl_addr + 1u;
                if ((pf_cl >> 6) == ev.page) {
                    issue_step(pf_cl, 0, nl_base_b, false);
                }
            }
            return metadata_in;
        }

        // Per-PC noisy filter: never escalate lookahead or fill L2 for a PC with <50% own accuracy!
        if (pc_noisy) {
            if (bw_hi && eff_prec < 0.75) return metadata_in;
            if (!bw_hi && (eff_prec < 0.55 || mshr_occ >= 0.50)) return metadata_in;
            dec.max_lookahead = 1u;
            dec.max_issue = 1u;
            dec.fill_l2 = false;
        }

        // Saturated-BW / MSHR LLC routing
        if (bw_pressure >= 3u && eff_samples >= 16u && eff_prec < 0.50) {
            if (seq_conf < 3u || (bw_mon_.next_probe_ctr() & 31u) != 0u) return metadata_in;
            dec.max_lookahead = 1u;
            dec.max_issue = 1u;
            dec.fill_l2 = false;
        }
        bool fill_l2 = dec.fill_l2;
        if (mshr_occ >= knobs_.mshr_fill_l2_cap || (bw_pressure >= 3u && eff_prec < 0.65)) {
            fill_l2 = false;
        }

        uint8_t issued = 0;
        for (uint8_t k = 1; k <= dec.max_lookahead && issued < dec.max_issue; ++k) {
            const int64_t pf_cl_s = static_cast<int64_t>(cl_addr) + static_cast<int64_t>(k);
            if (pf_cl_s <= 0) break;
            const uint64_t pf_cl = static_cast<uint64_t>(pf_cl_s);
            if ((pf_cl >> 6) != ev.page) break;  // Strictly within same 4 KB physical page!
            const uint8_t bkt = (k == 1u) ? nl_base_b : nl_deep_b;
            bool step_fill_l2 = fill_l2;
            if (k >= 2u && deep_samples >= 16u && deep_prec < 0.45) {
                step_fill_l2 = false;
            }
            if (issue_step(pf_cl, 0, bkt, step_fill_l2)) ++issued;
        }
    }

    return metadata_in;
}

uint32_t agent_l2c::prefetcher_cache_fill(champsim::address addr, long, long,
                                          uint8_t prefetch, champsim::address evicted_addr,
                                          uint32_t metadata_in) {
    const uint64_t fill_cl = addr.to<uint64_t>() >> LOG2_BLOCK_SIZE;
    const uint64_t evicted_cl = evicted_addr.to<uint64_t>() >> LOG2_BLOCK_SIZE;
    const uint64_t now_cycle = bw_mon_.current_cycle();

    const uint32_t measured_lat = credit_.on_cache_fill(fill_cl, prefetch != 0, now_cycle);
    bw_mon_.on_fill(measured_lat);
    lookahead_ctrl_.observe_fill_latency(measured_lat);
    credit_.on_evict_l2(evicted_cl, pc_filter_);

    if (probe_) {
        const bool in_roi = (get_retired_insts(0) >= static_cast<long long>(warmup_hint_));
        probe_->on_evict_unused(evicted_cl, in_roi);
    }
    return metadata_in;
}

void agent_l2c::prefetcher_cycle_operate() {
    bw_mon_.on_cycle();
}

void agent_l2c::prefetcher_final_stats() {
    if (probe_) {
        probe_->flush({
            agent_l2c_ns::NextLineSpecialist::NAME,
            agent_l2c_ns::IpStrideSpecialist::NAME,
            agent_l2c_ns::BwTimelinessController::NAME,
            agent_l2c_ns::AdaptiveLookaheadController::NAME,
        });
    }
}
