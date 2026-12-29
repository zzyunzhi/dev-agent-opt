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
    bw_policy_.reset();
    lookahead_ctrl_.reset();
    s0_next_line_.reset();
    s1_ip_stride_.reset();
    s2_page_delta_sig_.reset();
    s3_page_bop_spatial_.reset();
    s4_rl_tile_offset_.reset();
    s5_page_footprint_velocity_.reset();
    s6_lead_streamer_.reset();

    if (const char* out = std::getenv("AGENTOPT_RESIDUAL_OUT")) {
        if (out[0] != '\0') {
            std::string p(out);
            if (NUM_CPUS > 1) p += ".cpu" + std::to_string(intern_->cpu);
            probe_ = std::make_unique<agent_l2c_ns::ResidualProbe>(p);
        }
    }
}

uint32_t agent_l2c::prefetcher_cache_operate(champsim::address addr, champsim::address ip,
                                             uint8_t cache_hit, bool useful_prefetch,
                                             access_type type, uint32_t metadata_in) {
    ++access_seq_;
    pc_filter_.periodic_decay(access_seq_);
    credit_.periodic_decay(access_seq_);
    bw_policy_.periodic_decay(access_seq_);
    const uint64_t raw_addr = addr.to<uint64_t>();
    const uint64_t cl_addr = raw_addr >> LOG2_BLOCK_SIZE;
    const uint8_t bw = get_dram_bw();
    const double mshr_occ = intern_->get_mshr_occupancy_ratio();

    // Update real-time BW congestion monitor, true-DRAM-BW policy & intra-4KB-page sequentiality filter
    bw_mon_.on_access(bw, mshr_occ, cache_hit == 0);
    bw_policy_.on_access(bw, mshr_occ);
    bw_policy_.on_demand_access();
    lookahead_ctrl_.observe_mshr(mshr_occ);
    const uint8_t seq_conf = lookahead_ctrl_.update_page_seq(cl_addr);
    const uint8_t raw_bw = bw_policy_.raw_bw_est(bw);
    bool victim_relief = false;
    const uint8_t eff_bw = bw_policy_.compute_effective_bw(bw, victim_relief);
    const uint8_t bw_pressure = bw_policy_.compute_bw_pressure(eff_bw, mshr_occ);
    const bool bw_hi = (bw_pressure >= 2u) || (eff_bw >= knobs_.high_bw_thresh);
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
    const bool tracked_zero_pc_hit = credit_.on_demand(
        cl_addr, now_cycle, cache_hit != 0, useful_prefetch,
        bw_mon_.avg_fill_lat(), pc_filter_, bw_policy_);
    if (!tracked_zero_pc_hit && ev.ip == 0u && useful_prefetch) {
        bw_policy_.record_zero_pc_outcome(true);
    }
    bw_policy_.on_demand(ev.ip, cache_hit != 0, useful_prefetch);
    const bool s4_enabled =
        (knobs_.enable_mask & (1u << agent_l2c_ns::RLTileOffsetSpecialist::SPEC_ID)) != 0u;
    if (s4_enabled) {
        s4_rl_tile_offset_.on_demand(ev, bw_mon_.avg_fill_lat());
    }

    // Out-of-band residual probe (only active on train_mine; NEVER read by prefetcher!)
    bool in_roi = false;
    if (probe_) {
        const long long retired = get_retired_insts(static_cast<uint8_t>(intern_->cpu));
        in_roi = (retired >= static_cast<long long>(warmup_hint_));
        probe_->on_demand_outcome(cl_addr, cache_hit != 0, useful_prefetch, in_roi);
        probe_->on_access(ev, static_cast<uint64_t>(std::max<long long>(0, retired)), warmup_hint_);
    }

    // 2. Always let ALL enabled specialists observe every access so their tables stay warm
    const bool s6_enabled =
        (knobs_.enable_mask & (1u << agent_l2c_ns::TimelinessLeadStreamer::SPEC_ID)) != 0u;
    if (s6_enabled) s6_lead_streamer_.observe(ev, bw_mon_.avg_fill_lat());
    if (knobs_.enable_mask & (1u << 0)) s0_next_line_.observe(ev);
    if (knobs_.enable_mask & (1u << 1)) s1_ip_stride_.observe(ev);

    agent_l2c_ns::ProposalList spatial_proposals;
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageDeltaSigSpecialist::SPEC_ID)) {
        s2_page_delta_sig_.operate(ev, bw_pressure, bw_hi, credit_, spatial_proposals);
    }

    size_t s3_spht_emitted = 0;
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID)) {
        const uint8_t s3_spht_bkt =
            static_cast<uint8_t>(((ev.ip == 0) ? 4u : 0u) | 2u | (bw_hi ? 1u : 0u));
        const uint16_t s3_spht_samples =
            credit_.sample_count(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, s3_spht_bkt, bw_hi);
        double s3_spht_prec =
            credit_.precision(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, s3_spht_bkt, bw_hi);
        if (s3_spht_samples < 12u) {
            const uint8_t lo_bkt = static_cast<uint8_t>(s3_spht_bkt & ~1u);
            if (bw_hi &&
                credit_.sample_count(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, lo_bkt, false) >= 12u) {
                s3_spht_prec =
                    credit_.precision(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, lo_bkt, false);
            } else {
                s3_spht_prec = 0.45;
            }
        }
        std::array<agent_l2c_ns::PageBopSpatialSpecialist::Candidate, 8> s3_cands{};
        const size_t n_s3 = s3_page_bop_spatial_.operate(cl_addr, ev.ip, bw_hi, s3_spht_prec, s3_cands);
        size_t bop_seen = 0;
        for (size_t i = 0; i < n_s3; ++i) {
            const auto& c = s3_cands[i];
            if (c.pf_cl_addr == 0 || (c.pf_cl_addr >> 6) != ev.page) continue;
            const bool is_spht = (c.bucket_id & 2u) != 0u;
            uint8_t prio = is_spht ? (c.fill_l2 ? 165u : 130u) : ((bop_seen == 0u) ? 145u : 120u);
            if (is_spht) ++s3_spht_emitted;
            else ++bop_seen;
            spatial_proposals.push(c.pf_cl_addr, agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID,
                                   c.bucket_id, c.fill_l2, prio);
        }
    }

    std::array<agent_l2c_ns::RLTileOffsetSpecialist::Candidate, 6> s4_cands{};
    size_t n_s4 = 0;
    size_t s4_hiconf_emitted = 0;
    if (s4_enabled) {
        n_s4 = s4_rl_tile_offset_.operate(ev, bw_mon_.avg_fill_lat(), s4_cands);
        for (size_t i = 0; i < n_s4; ++i) {
            const auto& c = s4_cands[i];
            if (c.pf_cl_addr == 0 || (c.pf_cl_addr >> 6) != ev.page) continue;
            if ((c.bucket_id & 1u) != 0u) ++s4_hiconf_emitted;
            spatial_proposals.push_distinct_spec(c.pf_cl_addr,
                                                 agent_l2c_ns::RLTileOffsetSpecialist::SPEC_ID,
                                                 c.bucket_id, c.fill_l2, c.priority);
        }
    }

    size_t s5_hiconf_emitted = 0;
    const bool s5_enabled = (knobs_.enable_mask & (1u << agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID)) != 0u;
    if (s5_enabled) {
        using S5Stats = agent_l2c_ns::PageFootprintVelocitySpecialist::BucketStats;
        constexpr uint8_t S5_ID = agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID;
        const uint8_t zbit = (ev.ip == 0u) ? 4u : 0u;
        auto query_s5_bucket = [&](uint8_t bkt, double cold_default) -> S5Stats {
            const uint16_t sc = credit_.sample_count(S5_ID, bkt, bw_hi);
            if (sc >= 12u) {
                return S5Stats{credit_.precision(S5_ID, bkt, bw_hi),
                               credit_.late_rate(S5_ID, bkt, bw_hi), sc};
            }
            if (bw_hi) {
                const uint16_t lo_sc = credit_.sample_count(S5_ID, bkt, false);
                if (lo_sc >= 12u) {
                    return S5Stats{credit_.precision(S5_ID, bkt, false),
                                   credit_.late_rate(S5_ID, bkt, false), lo_sc};
                }
            }
            return S5Stats{cold_default, 0.25, sc};
        };
        const S5Stats vel_hi = query_s5_bucket(static_cast<uint8_t>(zbit | 1u), 0.55);
        const S5Stats vel_lo = query_s5_bucket(static_cast<uint8_t>(zbit | 0u), 0.50);
        const S5Stats sfpt_hi = query_s5_bucket(static_cast<uint8_t>(zbit | 3u), 0.55);
        const S5Stats sfpt_lo = query_s5_bucket(static_cast<uint8_t>(zbit | 2u), 0.45);
        s5_hiconf_emitted = s5_page_footprint_velocity_.operate(
            ev, bw_pressure, bw_hi, bw_mon_.avg_fill_lat(),
            vel_hi, vel_lo, sfpt_hi, sfpt_lo,
            spatial_proposals);
    }

    const bool pc_throttled = pc_filter_.is_throttled(ev.ip);
    const bool pc_noisy = pc_filter_.is_noisy(ev.ip);
    const uint16_t pc_sig = agent_l2c_ns::PcThrottleFilter::encode_pc_sig(ev.ip);

    // Closed-loop zero-PC (ip == 0) accuracy & saturation gate (specialists already observed ev)
    uint8_t zero_pc_max_deg = 255u;
    bool zero_pc_forbid_llc = false;
    if (ev.ip == 0u &&
        !bw_policy_.allow_zero_pc_issue(eff_bw, zero_pc_max_deg, zero_pc_forbid_llc)) {
        return metadata_in;
    }
    const bool strict_forbid_llc = victim_relief || zero_pc_forbid_llc;

    auto issue_step = [&](uint64_t pf_cl, uint8_t spec_id, uint8_t bucket_id, bool fill_l2) -> bool {
        // Strict hardware invariant: NEVER cross a 4 KB physical page boundary at L2C!
        if ((pf_cl >> 6) != ev.page) return false;
        if (credit_.is_inflight(pf_cl)) return false;
        if (s6_enabled &&
            s6_lead_streamer_.is_touched(ev.page, static_cast<uint8_t>(pf_cl & 63u))) {
            return false;
        }
        if (s5_enabled && s5_page_footprint_velocity_.is_recently_demanded(pf_cl, now_cycle)) {
            return false;
        }
        const champsim::address pf_addr{pf_cl << LOG2_BLOCK_SIZE};
        if (intern_->prefetch_line(pf_addr, fill_l2, 0)) {
            const uint16_t tracked_pc_sig =
                (ev.ip == 0u) ? agent_l2c_ns::TrueBwL2Policy::kZeroPcSig
                              : ((spec_id <= 1u) ? pc_sig : 0u);
            if (spec_id <= 1u) pc_filter_.on_issue(ev.ip);
            credit_.record_issue(pf_cl, spec_id, bucket_id, bw_hi, fill_l2,
                                 tracked_pc_sig, now_cycle, bw_mon_.avg_fill_lat(),
                                 pc_filter_, bw_policy_);
            if (s4_enabled && spec_id == agent_l2c_ns::RLTileOffsetSpecialist::SPEC_ID) {
                for (size_t i = 0; i < n_s4; ++i) {
                    if (s4_cands[i].pf_cl_addr == pf_cl) {
                        s4_rl_tile_offset_.on_issue_confirmed(s4_cands[i], now_cycle, fill_l2);
                        break;
                    }
                }
            }
            if (s5_enabled) s5_page_footprint_velocity_.mark_prefetched(pf_cl);
            if (s6_enabled) {
                s6_lead_streamer_.mark_prefetched(ev.page, static_cast<uint8_t>(pf_cl & 63u));
            }
            bw_mon_.on_prefetch_issue();
            bw_policy_.on_pf_issued();
            if (victim_relief) bw_policy_.record_victim_relief_save();
            if (probe_) {
                probe_->on_prefetch_issued(spec_id, bucket_id, bw, pf_cl, in_roi);
            }
            return true;
        }
        return false;
    };

    uint8_t total_issued = 0;

    // 3. Specialist 1: IP-Stride with physics-based lead window (up to +16) & closed-loop lookahead
    bool ip_stride_matched = false;
    uint8_t s1_issued = 0;
    if ((knobs_.enable_mask & (1u << 1)) && total_issued < zero_pc_max_deg) {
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

            auto dec = lookahead_ctrl_.decide(1, ev.ip, cl_addr, bw_hi, eff_bw, prec, late, samples, seq_conf);
            bool s1_hi_acc_preserve = false;
            if (bw_pressure >= 2u && hi_conf && samples >= 16u && prec >= 0.75) {
                const uint8_t target_la = (late >= 0.50) ? 6u : 4u;
                dec.max_lookahead =
                    std::min<uint8_t>(std::max<uint8_t>(dec.max_lookahead, target_la), 6u);
                dec.max_issue = (eff_bw >= 14u) ? 2u : 3u;
                dec.fill_l2 = true;
                s1_hi_acc_preserve = true;
            }
            if (!hi_conf) {
                const uint8_t med_cap =
                    bw_hi ? 2u : ((samples >= 16u && prec >= 0.55 && late >= 0.45) ? 6u : 4u);
                if (dec.max_lookahead > med_cap) dec.max_lookahead = med_cap;
                if (bw_pressure >= 2u && prec < 0.75) dec.fill_l2 = false;
            }

            const bool bw_shared_guard = (eff_bw >= 11u || bw_pressure >= 3u);
            const bool noisy_neighbor = bw_policy_.is_noisy_neighbor(eff_bw, bw_pressure);
            if (dec.max_lookahead == 0u) {
                const bool can_probe =
                    !pc_noisy && !victim_relief &&
                    (!strict_forbid_llc || bw_shared_guard) &&
                    ((!bw_hi && (bw_policy_.next_probe_ctr() & 15u) == 0u) ||
                     (bw_pressure == 2u && eff_bw < 11u && (samples < 16u || prec >= 0.25) &&
                      (bw_policy_.next_probe_ctr() & 31u) == 0u) ||
                     (bw_shared_guard && eff_bw < 13u && !noisy_neighbor &&
                      (samples < 16u || prec >= 0.30) && mshr_occ < 0.80 &&
                      (bw_policy_.next_probe_ctr() & 127u) == 0u));
                if (can_probe) {
                    const int64_t pf_cl_s = static_cast<int64_t>(cl_addr) + static_cast<int64_t>(stride);
                    if (pf_cl_s > 0 && (static_cast<uint64_t>(pf_cl_s) >> 6) == ev.page) {
                        if (issue_step(static_cast<uint64_t>(pf_cl_s), 1, bucket, bw_shared_guard)) {
                            ++s1_issued;
                            ++total_issued;
                        }
                    }
                } else if (bw_pressure >= 2u) {
                    bw_policy_.record_hi_bw_drop();
                }
            } else {
                bool allow_s1 = true;
                bool s1_throttled = false;
                bool s1_recovery_probe = false;
                const bool s1_verified_hi = (hi_conf && samples >= 16u && prec >= 0.75);
                const bool stride_late_hibw =
                    (eff_bw >= 9u && bw_policy_.stride_is_late() && !s1_verified_hi);
                if (stride_late_hibw && bw_policy_.core_hibw_accuracy() < 0.50) {
                    bw_policy_.record_hi_bw_drop();
                    allow_s1 = false;
                }
                if (allow_s1 && victim_relief && samples >= 16u && prec < 0.45) {
                    bw_policy_.record_hi_bw_drop();
                    allow_s1 = false;
                }
                if (allow_s1 && pc_noisy) {
                    if ((bw_hi && prec < 0.75) || (!bw_hi && prec < 0.40)) {
                        allow_s1 = false;
                    } else {
                        dec.max_lookahead = 1u;
                        dec.max_issue = 1u;
                        dec.fill_l2 = (!bw_hi && (prec >= 0.45 || bw_policy_.pc_benefits_l2(ev.ip)));
                        s1_throttled = true;
                    }
                }
                if (allow_s1 && bw_shared_guard && samples >= 16u && prec < 0.45) {
                    if (victim_relief || eff_bw >= 13u || prec < 0.30 || mshr_occ >= 0.80 ||
                        noisy_neighbor || (bw_policy_.next_probe_ctr() & 127u) != 0u) {
                        bw_policy_.record_hi_bw_drop();
                        allow_s1 = false;
                    } else {
                        dec.max_lookahead = 1u;
                        dec.max_issue = 1u;
                        dec.fill_l2 = true;
                        s1_throttled = true;
                        s1_recovery_probe = true;
                    }
                }
                if (allow_s1 && bw_shared_guard && noisy_neighbor && prec < 0.65) {
                    bw_policy_.record_mc_neighbor_drop();
                    allow_s1 = false;
                }
                if (allow_s1) {
                    bool fill_l2 = s1_recovery_probe
                        ? true
                        : bw_policy_.decide_fill_l2(
                              prec, samples, eff_bw, bw_pressure, dec.fill_l2, mshr_occ,
                              knobs_.mshr_fill_l2_cap, ev.ip, victim_relief);
                    if (s1_hi_acc_preserve && !s1_throttled) {
                        fill_l2 = true;
                    }
                    if (!s1_recovery_probe) {
                        if (!hi_conf && bw_pressure == 2u && eff_bw < 11u && prec < 0.75) {
                            fill_l2 = false;
                        } else if (!hi_conf && bw_shared_guard && prec < 0.65) {
                            fill_l2 = false;
                        }
                    }
                    if (!fill_l2 && (bw_shared_guard || strict_forbid_llc)) {
                        bw_policy_.record_llc_pollute_drop();
                        allow_s1 = false;
                    }
                    if (allow_s1) {
                        agent_l2c_ns::TimelinessLeadStreamer::LeadWindow win{
                            1u, dec.max_lookahead, dec.max_issue};
                        if (s6_enabled && !s1_throttled) {
                            win = s6_lead_streamer_.compute_lead_window(
                                ev, stride, dec.max_lookahead, dec.max_issue, bw_mon_.avg_fill_lat(),
                                prec, late, samples, bw_pressure, bw_hi);
                            if (!hi_conf) {
                                const uint8_t med_cap =
                                    bw_hi ? 2u : ((samples >= 16u && prec >= 0.55 && late >= 0.45) ? 6u : 4u);
                                if (win.end_k > med_cap) win.end_k = med_cap;
                                if (win.start_k > win.end_k) win.start_k = 1u;
                            }
                        }
                        // BW-conditioned ip_stride timeliness adaptation (strictly intra-4KB-page)
                        if (eff_bw <= 6u && bw_policy_.stride_boost() > 0u &&
                            conf >= 3u && !s1_throttled) {
                            const uint8_t boost = bw_policy_.stride_boost();
                            win.start_k = std::max<uint8_t>(
                                win.start_k, static_cast<uint8_t>(1u + boost));
                            win.end_k = std::min<uint8_t>(
                                24u, static_cast<uint8_t>(win.end_k + boost));
                            if (win.start_k > win.end_k) win.end_k = win.start_k;
                        } else if (stride_late_hibw) {
                            win.max_issue = std::min<uint8_t>(win.max_issue, 1u);
                        }
                        uint8_t s1_cap = zero_pc_max_deg;
                        if (victim_relief) {
                            const uint8_t vr_s1_cap =
                                s1_verified_hi ? ((raw_bw >= 12u) ? 2u : 3u) : 1u;
                            if (s1_cap > vr_s1_cap) s1_cap = vr_s1_cap;
                        }
                        if (total_issued >= s1_cap) {
                            win.max_issue = 0u;
                        } else {
                            const uint8_t rem_cap = static_cast<uint8_t>(s1_cap - total_issued);
                            if (win.max_issue > rem_cap) win.max_issue = rem_cap;
                        }
                        uint8_t issued = 0;
                        for (uint8_t k = win.start_k; k <= win.end_k && issued < win.max_issue; ++k) {
                            const int64_t pf_cl_s =
                                static_cast<int64_t>(cl_addr) + static_cast<int64_t>(k) * static_cast<int64_t>(stride);
                            if (pf_cl_s <= 0) break;
                            const uint64_t pf_cl = static_cast<uint64_t>(pf_cl_s);
                            if ((pf_cl >> 6) != ev.page) break;
                            if (issue_step(pf_cl, 1, bucket, fill_l2)) {
                                ++issued;
                                ++s1_issued;
                                ++total_issued;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3b. Specialist 6: Zero-PC / Bi-Directional Page-Velocity Streamer & Multi-Specialist Late Booster
    size_t s6_hiconf_emitted = 0;
    if (s6_enabled) {
        constexpr uint8_t S6_ID = agent_l2c_ns::TimelinessLeadStreamer::SPEC_ID;
        const uint8_t zbit = (ev.ip == 0u) ? 4u : 0u;
        auto query_s6_pair = [&](uint8_t b_far, uint8_t b_near,
                                 double& out_prec, double& out_late, uint16_t& out_samples) {
            auto try_tier = [&](bool tier_bw_hi) -> bool {
                const uint16_t sf = credit_.sample_count(S6_ID, b_far, tier_bw_hi);
                const uint16_t sn = credit_.sample_count(S6_ID, b_near, tier_bw_hi);
                const bool has_f = (sf >= 12u);
                const bool has_n = (sn >= 12u);
                if (has_f && has_n) {
                    const double tot = static_cast<double>(sf) + static_cast<double>(sn);
                    out_prec = (credit_.precision(S6_ID, b_far, tier_bw_hi) * sf +
                                credit_.precision(S6_ID, b_near, tier_bw_hi) * sn) / tot;
                    out_late = (credit_.late_rate(S6_ID, b_far, tier_bw_hi) * sf +
                                credit_.late_rate(S6_ID, b_near, tier_bw_hi) * sn) / tot;
                    out_samples = static_cast<uint16_t>(
                        std::min<uint32_t>(65535u, static_cast<uint32_t>(sf) + sn));
                    return true;
                }
                if (has_f) {
                    out_prec = credit_.precision(S6_ID, b_far, tier_bw_hi);
                    out_late = credit_.late_rate(S6_ID, b_far, tier_bw_hi);
                    out_samples = sf;
                    return true;
                }
                if (has_n) {
                    out_prec = credit_.precision(S6_ID, b_near, tier_bw_hi);
                    out_late = credit_.late_rate(S6_ID, b_near, tier_bw_hi);
                    out_samples = sn;
                    return true;
                }
                return false;
            };
            out_prec = 0.25;
            out_late = 0.25;
            out_samples = 0;
            if (!try_tier(bw_hi) && bw_hi) {
                try_tier(false);
            }
        };
        double s6_hi_prec = 0.25, s6_hi_late = 0.25;
        uint16_t s6_hi_samples = 0;
        query_s6_pair(static_cast<uint8_t>(zbit | 3u), static_cast<uint8_t>(zbit | 1u),
                      s6_hi_prec, s6_hi_late, s6_hi_samples);
        double s6_lo_prec = 0.25, s6_lo_late = 0.25;
        uint16_t s6_lo_samples = 0;
        query_s6_pair(static_cast<uint8_t>(zbit | 2u), static_cast<uint8_t>(zbit | 0u),
                      s6_lo_prec, s6_lo_late, s6_lo_samples);
        s6_hiconf_emitted = s6_lead_streamer_.operate_zeropc_and_spatial_boost(
            ev, bw_pressure, bw_hi, bw_mon_.avg_fill_lat(),
            s6_hi_prec, s6_hi_late, s6_hi_samples,
            s6_lo_prec, s6_lo_late, s6_lo_samples,
            s1_issued, credit_, spatial_proposals);
    }

    // 4. Specialists 2, 3, 5, 6: unified credit-ranked arbitration
    if (spatial_proposals.count > 0) {
        struct Ranked {
            size_t idx;
            double score;
            double decision_prec;
        };
        std::array<Ranked, agent_l2c_ns::MAX_PROPOSALS> order{};
        for (size_t i = 0; i < spatial_proposals.count; ++i) {
            const auto& p = spatial_proposals.items[i];
            const double prec = credit_.precision(p.specialist_id, p.bucket_id, bw_hi);
            double dec_prec = prec;
            if (p.specialist_id == agent_l2c_ns::PageDeltaSigSpecialist::SPEC_ID &&
                (p.bucket_id & 1u) != 0u &&
                credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi) < 12u) {
                dec_prec = std::max(prec, 0.52);
            } else if (p.specialist_id == agent_l2c_ns::RLTileOffsetSpecialist::SPEC_ID &&
                       credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi) < 12u) {
                dec_prec = ((p.bucket_id & 1u) != 0u) ? 0.72 : 0.55;
            } else if ((p.specialist_id == agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID ||
                        p.specialist_id == agent_l2c_ns::TimelinessLeadStreamer::SPEC_ID) &&
                       credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi) < 12u) {
                if (bw_hi && credit_.sample_count(p.specialist_id, p.bucket_id, false) >= 12u) {
                    dec_prec = credit_.precision(p.specialist_id, p.bucket_id, false);
                } else {
                    dec_prec = std::max(prec, ((p.bucket_id & 1u) != 0u) ? 0.55 : 0.45);
                }
            }
            order[i] = {i, dec_prec * static_cast<double>(p.priority), dec_prec};
        }
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(spatial_proposals.count),
                  [](const Ranked& a, const Ranked& b) { return a.score > b.score; });

        uint8_t max_spatial = knobs_.max_degree_low_bw;
        if (bw_pressure >= 3u || eff_bw >= knobs_.high_bw_thresh) {
            max_spatial = knobs_.max_degree_high_bw;
        } else if (bw_pressure >= 2u || eff_bw >= knobs_.mid_bw_thresh) {
            max_spatial = knobs_.max_degree_mid_bw;
        }
        if (s3_spht_emitted > 0 && bw_pressure == 0u && eff_bw < knobs_.mid_bw_thresh) {
            max_spatial = std::max<uint8_t>(max_spatial, 6u);
        }
        if ((s5_hiconf_emitted > 0 || s6_hiconf_emitted > 0) && bw_pressure <= 1u) {
            max_spatial = std::max<uint8_t>(max_spatial, 6u);
        }
        if (s4_hiconf_emitted > 0) {
            if (eff_bw < 11u) {
                max_spatial = std::max<uint8_t>(max_spatial, 6u);
            } else if (bw_policy_.is_high_acc_core()) {
                max_spatial = std::max<uint8_t>(max_spatial, (eff_bw >= 12u) ? 4u : 6u);
            } else {
                const uint8_t s4_sat_cap = (eff_bw >= 14u) ? 1u : 2u;
                max_spatial = std::max<uint8_t>(max_spatial, s4_sat_cap);
            }
        }
        if (ip_stride_matched) {
            if (s4_hiconf_emitted > 0) {
                max_spatial = std::min<uint8_t>(max_spatial, (eff_bw >= 12u) ? 2u : 4u);
            } else if (s5_hiconf_emitted > 0 || s6_hiconf_emitted > 0) {
                max_spatial = (bw_pressure >= 2u) ? std::min<uint8_t>(max_spatial, 1u)
                                                  : std::min<uint8_t>(max_spatial, 4u);
            } else {
                // If IP-stride already issued, allow only high-value companion/SPHT lines under non-saturated BW
                max_spatial = (bw_pressure >= 2u) ? 0u : std::min<uint8_t>(max_spatial, 2u);
            }
        }
        const bool noisy_neighbor = bw_policy_.is_noisy_neighbor(eff_bw, bw_pressure);
        if (noisy_neighbor && max_spatial > 1u) {
            max_spatial = 1u;
        }

        // LimitBW High-Accuracy Multi-Degree Preservation:
        // Under bw_pressure >= 2, allow up to high_acc_cap (2 at eff_bw>=14, 3 otherwise) issues
        // ONLY for proposals with individual decision_prec >= 0.75.
        const uint8_t high_acc_cap = (bw_pressure >= 2u) ? ((eff_bw >= 14u) ? 2u : 3u) : max_spatial;
        uint8_t loop_cap = max_spatial;
        if (bw_pressure >= 2u) {
            if (!ip_stride_matched) {
                loop_cap = std::max<uint8_t>(max_spatial, high_acc_cap);
            } else if (s1_issued < high_acc_cap &&
                       (s4_hiconf_emitted > 0 || s5_hiconf_emitted > 0 || s6_hiconf_emitted > 0)) {
                loop_cap = std::max<uint8_t>(max_spatial,
                                             static_cast<uint8_t>(high_acc_cap - s1_issued));
            }
        }
        if (victim_relief) {
            // Victim relief safety cap: cap saved (<75% or cold-start) issues strictly to 1 total
            // per demand while preserving verified >=75% high-accuracy multi-degree allowed at raw_bw.
            const uint8_t vr_hi_cap = (raw_bw >= 12u) ? 2u : 3u;
            const uint8_t eff_cap = std::min<uint8_t>(zero_pc_max_deg, vr_hi_cap);
            if (total_issued >= eff_cap) {
                loop_cap = 0u;
                max_spatial = 0u;
            } else {
                const uint8_t rem_cap = static_cast<uint8_t>(eff_cap - total_issued);
                if (loop_cap > rem_cap) loop_cap = rem_cap;
                max_spatial = (total_issued == 0u) ? std::min<uint8_t>(max_spatial, 1u) : 0u;
            }
        } else if (total_issued >= zero_pc_max_deg) {
            loop_cap = 0u;
            max_spatial = 0u;
        } else {
            const uint8_t rem_cap = static_cast<uint8_t>(zero_pc_max_deg - total_issued);
            if (loop_cap > rem_cap) loop_cap = rem_cap;
            if (max_spatial > rem_cap) max_spatial = rem_cap;
        }

        uint8_t sp_issued = 0;
        for (size_t i = 0; i < spatial_proposals.count && sp_issued < loop_cap; ++i) {
            const auto& r = order[i];
            const auto& p = spatial_proposals.items[r.idx];
            if ((p.pf_cl_addr >> 6) != ev.page) continue;
            if (credit_.is_inflight(p.pf_cl_addr)) continue;

            const uint16_t raw_samples = credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi);
            uint16_t eff_p_samples = raw_samples;
            if ((p.specialist_id == agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID ||
                 p.specialist_id == agent_l2c_ns::TimelinessLeadStreamer::SPEC_ID) &&
                raw_samples < 12u && bw_hi &&
                credit_.sample_count(p.specialist_id, p.bucket_id, false) >= 12u) {
                eff_p_samples = credit_.sample_count(p.specialist_id, p.bucket_id, false);
            }

            if ((bw_pressure >= 2u || victim_relief) && sp_issued >= max_spatial) {
                const bool is_cold_hiconf_s456 =
                    !victim_relief && !noisy_neighbor && raw_samples < 16u &&
                    (p.specialist_id == agent_l2c_ns::RLTileOffsetSpecialist::SPEC_ID ||
                     p.specialist_id == agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID ||
                     p.specialist_id == agent_l2c_ns::TimelinessLeadStreamer::SPEC_ID) &&
                    ((p.bucket_id & 1u) != 0u);
                if (r.decision_prec < 0.75 || (eff_p_samples < 16u && !is_cold_hiconf_s456)) {
                    continue;
                }
            }

            auto action = agent_l2c_ns::BwTimelinessController::decide_issue_action(
                r.decision_prec, eff_p_samples, p.specialist_id, p.bucket_id, eff_bw, bw_pressure,
                ev.is_prefetch_trigger, p.fill_l2, mshr_occ, knobs_.mshr_fill_l2_cap, bw_policy_,
                ev.ip, victim_relief, strict_forbid_llc);

            // Cold-start LLC probe for specialist 3 under saturated BW (disabled when eff_bw >= 11, noisy neighbor, or LLC fills forbidden)
            if (action == agent_l2c_ns::BwTimelinessController::IssueAction::Drop &&
                !strict_forbid_llc &&
                p.specialist_id == agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID &&
                bw_pressure >= 3u && eff_bw < 11u && !noisy_neighbor &&
                raw_samples < 10u) {
                if ((bw_mon_.next_probe_ctr() & 3u) == 0u) {
                    action = agent_l2c_ns::BwTimelinessController::IssueAction::FillLLC;
                }
            }
            if (action == agent_l2c_ns::BwTimelinessController::IssueAction::Drop) continue;

            const bool fill_l2 =
                (action == agent_l2c_ns::BwTimelinessController::IssueAction::FillL2);
            if (issue_step(p.pf_cl_addr, p.specialist_id, p.bucket_id, fill_l2)) {
                ++sp_issued;
                ++total_issued;
            }
        }
    }

    // 5. Specialist 0: Next-Line fallback with AdaptiveLookaheadController (+4..+8)
    const uint8_t s0_issue_cap = victim_relief ? 1u : zero_pc_max_deg;
    if ((knobs_.enable_mask & (1u << 0)) && !ip_stride_matched && total_issued == 0 &&
        s0_issue_cap > 0u && !pc_throttled) {
        const uint8_t nl_base_b = (cache_hit != 0) ? 0u : 1u;
        const uint8_t nl_deep_b = (cache_hit != 0) ? 2u : 3u;
        const uint16_t base_samples = credit_.sample_count(0, nl_base_b, bw_hi);
        const uint16_t deep_samples = credit_.sample_count(0, nl_deep_b, bw_hi);
        const double base_prec = credit_.precision(0, nl_base_b, bw_hi);
        const double deep_prec = credit_.precision(0, nl_deep_b, bw_hi);

        double eff_prec = base_prec;
        double eff_late = credit_.late_rate(0, nl_base_b, bw_hi);
        uint16_t eff_samples = base_samples;

        if (deep_samples >= 16u && deep_prec >= 0.30) {
            eff_prec = deep_prec;
            eff_late = credit_.late_rate(0, nl_deep_b, bw_hi);
            eff_samples = deep_samples;
        } else if (base_samples >= 16u) {
            eff_prec = base_prec;
        } else if (cache_hit != 0) {
            const uint16_t bm_samples = credit_.sample_count(0, 1u, bw_hi);
            if (bm_samples >= 16u) {
                eff_prec = credit_.precision(0, 1u, bw_hi);
                eff_late = credit_.late_rate(0, 1u, bw_hi);
                eff_samples = bm_samples;
            }
        }

        if (ev.is_prefetch_trigger && seq_conf < 3u) {
            if (bw_pressure >= 2u && eff_prec < 0.65) return metadata_in;
            if (bw_pressure == 1u && eff_samples >= 16u && eff_prec < 0.50) return metadata_in;
            if (bw_pressure == 0u && eff_samples >= 16u && eff_prec < 0.45) return metadata_in;
        }

        auto dec = lookahead_ctrl_.decide(0, ev.ip, cl_addr, bw_hi, eff_bw, eff_prec, eff_late,
                                          eff_samples, seq_conf);
        bool s0_capped = false;
        // Un-kill s0_next_line on low-BW multi-page PCs (seq_conf < 3u), never under victim_relief
        if (!victim_relief && eff_bw < 10u && bw_pressure <= 1u && seq_conf < 3u) {
            if (eff_samples >= 16u &&
                (eff_prec >= 0.60 || (eff_prec >= 0.50 && eff_late >= 0.50))) {
                if (dec.max_lookahead < 2u) dec.max_lookahead = 2u;
                if (dec.max_issue < 2u) dec.max_issue = 2u;
                dec.fill_l2 = true;
            } else if (eff_samples < 16u || eff_prec >= 0.35 || bw_policy_.pc_benefits_l2(ev.ip)) {
                if (dec.max_lookahead < 1u) dec.max_lookahead = 1u;
                if (dec.max_issue < 1u) dec.max_issue = 1u;
                if (eff_samples >= 16u && eff_prec < 0.50) {
                    dec.max_lookahead = 1u;
                    dec.max_issue = 1u;
                }
                dec.fill_l2 = true;
            }
        }
        if (dec.max_lookahead > 2u && seq_conf < 3u && (bw_hi || eff_prec < 0.85)) {
            dec.max_lookahead = bw_hi ? 1u : 2u;
            if (dec.max_issue > dec.max_lookahead) dec.max_issue = dec.max_lookahead;
            s0_capped = true;
        }
        if (deep_samples >= 16u && deep_prec < 0.30 && dec.max_lookahead > 1u) {
            dec.max_lookahead = 1u;
            s0_capped = true;
        }
        if (dec.max_lookahead <= 1u && dec.max_issue > 1u) {
            dec.max_issue = dec.max_lookahead;
        }

        const bool bw_shared_guard = (eff_bw >= 11u || bw_pressure >= 3u);
        const bool noisy_neighbor = bw_policy_.is_noisy_neighbor(eff_bw, bw_pressure);
        if (dec.max_lookahead == 0u) {
            const bool allow_probe =
                !pc_noisy && !victim_relief &&
                (!strict_forbid_llc || bw_shared_guard) &&
                ((!bw_hi && (seq_conf >= 2u || eff_samples < 24u) &&
                  (bw_policy_.next_probe_ctr() & 15u) == 0u) ||
                 (bw_pressure == 2u && eff_bw < 11u && seq_conf >= 2u &&
                  (eff_samples < 16u || eff_prec >= 0.25) &&
                  (bw_policy_.next_probe_ctr() & 31u) == 0u) ||
                 (bw_shared_guard && eff_bw < 13u && !noisy_neighbor && seq_conf >= 4u &&
                  (eff_samples < 16u || eff_prec >= 0.30) && mshr_occ < 0.80 &&
                  (bw_policy_.next_probe_ctr() & 127u) == 0u));
            if (allow_probe) {
                const uint64_t pf_cl = cl_addr + 1u;
                if ((pf_cl >> 6) == ev.page) {
                    issue_step(pf_cl, 0, nl_base_b, bw_shared_guard);
                }
            } else if (bw_pressure >= 2u) {
                bw_policy_.record_hi_bw_drop();
            }
            return metadata_in;
        }

        if (victim_relief && eff_samples >= 16u && eff_prec < 0.45) {
            bw_policy_.record_hi_bw_drop();
            return metadata_in;
        }

        if (pc_noisy) {
            if (bw_hi && eff_prec < 0.75) return metadata_in;
            if (!bw_hi && eff_prec < 0.40) return metadata_in;
            dec.max_lookahead = 1u;
            dec.max_issue = 1u;
            dec.fill_l2 = (!bw_hi && (eff_prec >= 0.45 || bw_policy_.pc_benefits_l2(ev.ip)));
            s0_capped = true;
        }

        bool s0_recovery_probe = false;
        if (bw_shared_guard && eff_samples >= 16u && eff_prec < 0.45) {
            if (victim_relief || eff_bw >= 13u || seq_conf < 3u || eff_prec < 0.30 ||
                mshr_occ >= 0.80 || noisy_neighbor ||
                (bw_policy_.next_probe_ctr() & 127u) != 0u) {
                bw_policy_.record_hi_bw_drop();
                return metadata_in;
            }
            dec.max_lookahead = 1u;
            dec.max_issue = 1u;
            dec.fill_l2 = true;
            s0_capped = true;
            s0_recovery_probe = true;
        }
        if (bw_shared_guard && noisy_neighbor && eff_prec < 0.65) {
            bw_policy_.record_mc_neighbor_drop();
            return metadata_in;
        }
        const bool fill_l2 = s0_recovery_probe
            ? true
            : bw_policy_.decide_fill_l2(
                  eff_prec, eff_samples, eff_bw, bw_pressure, dec.fill_l2, mshr_occ,
                  knobs_.mshr_fill_l2_cap, ev.ip, victim_relief);
        if (!fill_l2 && (bw_shared_guard || strict_forbid_llc)) {
            bw_policy_.record_llc_pollute_drop();
            return metadata_in;
        }

        agent_l2c_ns::TimelinessLeadStreamer::LeadWindow win{
            1u, dec.max_lookahead, dec.max_issue};
        if (s6_enabled && !s0_capped) {
            win = s6_lead_streamer_.compute_lead_window(
                ev, 1, dec.max_lookahead, dec.max_issue, bw_mon_.avg_fill_lat(),
                eff_prec, eff_late, eff_samples, bw_pressure, bw_hi);
        }
        if (win.max_issue > s0_issue_cap) win.max_issue = s0_issue_cap;

        uint8_t issued = 0;
        for (uint8_t k = win.start_k; k <= win.end_k && issued < win.max_issue; ++k) {
            const int64_t pf_cl_s = static_cast<int64_t>(cl_addr) + static_cast<int64_t>(k);
            if (pf_cl_s <= 0) break;
            const uint64_t pf_cl = static_cast<uint64_t>(pf_cl_s);
            if ((pf_cl >> 6) != ev.page) break;
            const uint8_t bkt = (k == 1u) ? nl_base_b : nl_deep_b;
            bool step_fill_l2 = fill_l2;
            const double deep_l2_thresh = bw_hi ? 0.55 : 0.35;
            if (k >= 2u && deep_samples >= 16u && deep_prec < deep_l2_thresh) {
                if (bw_shared_guard || strict_forbid_llc) {
                    bw_policy_.record_llc_pollute_drop();
                    break;
                }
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
    const uint16_t unused_pc_sig = credit_.on_evict_l2(evicted_cl, pc_filter_, bw_policy_);
    if (unused_pc_sig != 0u) {
        bw_policy_.on_unused_evict_pc_sig(unused_pc_sig);
    }
    if (knobs_.enable_mask & (1u << agent_l2c_ns::RLTileOffsetSpecialist::SPEC_ID)) {
        s4_rl_tile_offset_.on_cache_fill(fill_cl, prefetch != 0, now_cycle);
        s4_rl_tile_offset_.on_evict_l2(evicted_cl);
    }
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID)) {
        s5_page_footprint_velocity_.on_evict_l2(evicted_cl);
    }
    if (knobs_.enable_mask & (1u << agent_l2c_ns::TimelinessLeadStreamer::SPEC_ID)) {
        s6_lead_streamer_.on_evict_l2(evicted_cl);
    }

    if (probe_) {
        const bool in_roi = (get_retired_insts(static_cast<uint8_t>(intern_->cpu)) >= static_cast<long long>(warmup_hint_));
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
            agent_l2c_ns::PageDeltaSigSpecialist::NAME,
            agent_l2c_ns::PageBopSpatialSpecialist::NAME,
            agent_l2c_ns::RLTileOffsetSpecialist::NAME,
            agent_l2c_ns::PageFootprintVelocitySpecialist::NAME,
            agent_l2c_ns::TimelinessLeadStreamer::NAME,
        });
    }
}
