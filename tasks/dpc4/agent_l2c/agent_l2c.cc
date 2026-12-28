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
    poll_guard_.reset();
    lookahead_ctrl_.reset();
    s0_next_line_.reset();
    s1_ip_stride_.reset();
    s2_page_delta_sig_.reset();
    s3_page_bop_spatial_.reset();
    s5_page_footprint_velocity_.reset();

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

    // 1. Update closed-loop credit, timeliness, per-PC throttle, and universal pollution guard
    credit_.on_demand(cl_addr, now_cycle, cache_hit != 0, useful_prefetch,
                      bw_mon_.avg_fill_lat(), pc_filter_, poll_guard_);
    const auto ctx_info = poll_guard_.observe_demand(ev.ip, ev.page);
    const auto guard_level = poll_guard_.query(ctx_info);

    // Out-of-band residual probe (only active on train_mine; NEVER read by prefetcher!)
    const long long retired = get_retired_insts(0);
    const bool in_roi = (retired >= static_cast<long long>(warmup_hint_));
    if (probe_) {
        probe_->on_demand_outcome(cl_addr, cache_hit != 0, useful_prefetch, in_roi);
        probe_->on_access(ev, static_cast<uint64_t>(std::max<long long>(0, retired)), warmup_hint_);
    }

    // 2. Always let ALL enabled specialists observe every access so their tables stay warm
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
        if (s3_spht_samples < 6u) {
            const uint8_t lo_bkt = static_cast<uint8_t>(s3_spht_bkt & ~1u);
            if (bw_hi &&
                credit_.sample_count(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, lo_bkt, false) >= 6u) {
                s3_spht_prec =
                    credit_.precision(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, lo_bkt, false);
            } else {
                s3_spht_prec = 0.40;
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

    size_t s5_hiconf_emitted = 0;
    const bool s5_enabled = (knobs_.enable_mask & (1u << agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID)) != 0u;
    if (s5_enabled) {
        const uint8_t zbit = (ev.ip == 0u) ? 4u : 0u;
        auto query_s5_prec = [&](uint8_t hi_bkt, uint8_t lo_bkt, double cold_default) -> double {
            constexpr uint8_t S5_ID = agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID;
            if (credit_.sample_count(S5_ID, hi_bkt, bw_hi) >= 8u) {
                return credit_.precision(S5_ID, hi_bkt, bw_hi);
            }
            if (credit_.sample_count(S5_ID, lo_bkt, bw_hi) >= 8u) {
                return credit_.precision(S5_ID, lo_bkt, bw_hi);
            }
            if (bw_hi) {
                if (credit_.sample_count(S5_ID, hi_bkt, false) >= 8u) {
                    return credit_.precision(S5_ID, hi_bkt, false);
                }
                if (credit_.sample_count(S5_ID, lo_bkt, false) >= 8u) {
                    return credit_.precision(S5_ID, lo_bkt, false);
                }
            }
            return cold_default;
        };
        const double vel_prec = query_s5_prec(static_cast<uint8_t>(zbit | 1u),
                                              static_cast<uint8_t>(zbit | 0u), 0.40);
        const double sfpt_prec = query_s5_prec(static_cast<uint8_t>(zbit | 3u),
                                               static_cast<uint8_t>(zbit | 2u), 0.40);
        s5_hiconf_emitted = s5_page_footprint_velocity_.operate(
            ev, bw_pressure, bw_hi, bw_mon_.avg_fill_lat(), vel_prec, sfpt_prec, spatial_proposals);
    }

    const bool pc_throttled = pc_filter_.is_throttled(ev.ip);
    const bool pc_noisy = pc_filter_.is_noisy(ev.ip);

    auto issue_step = [&](uint64_t pf_cl, uint8_t spec_id, uint8_t bucket_id, bool fill_l2) -> bool {
        // Strict hardware invariant: NEVER cross a 4 KB physical page boundary at L2C!
        if ((pf_cl >> 6) != ev.page) return false;
        if (credit_.is_inflight(pf_cl)) return false;
        if (s5_enabled && s5_page_footprint_velocity_.is_recently_demanded(pf_cl, now_cycle)) {
            return false;
        }
        const champsim::address pf_addr{pf_cl << LOG2_BLOCK_SIZE};
        if (intern_->prefetch_line(pf_addr, fill_l2, 0)) {
            if (!ctx_info.is_zero_pc && spec_id <= 1u) {
                pc_filter_.on_issue(ev.ip);
            }
            credit_.record_issue(pf_cl, spec_id, bucket_id, bw_hi, fill_l2,
                                 ctx_info.ctx_sig, ctx_info.is_zero_pc, ctx_info.way,
                                 now_cycle, bw_mon_.avg_fill_lat(), pc_filter_, poll_guard_);
            if (s5_enabled) s5_page_footprint_velocity_.mark_prefetched(pf_cl);
            bw_mon_.on_prefetch_issue();
            if (probe_) {
                probe_->on_prefetch_issued(spec_id, bucket_id, bw, pf_cl, in_roi);
            }
            return true;
        }
        return false;
    };

    uint8_t total_issued = 0;
    using GuardLevel = agent_l2c_ns::ContextPollutionGuard::GuardLevel;

    // 3. Specialist 1: IP-Stride with closed-loop adaptive lookahead (+4..+8)
    uint8_t s1_issued = 0;
    if (knobs_.enable_mask & (1u << 1)) {
        const uint8_t ip_min_conf = pc_throttled ? 4u : 2u;
        int16_t stride = 0;
        uint8_t conf = 0;
        if (s1_ip_stride_.lookup(ev.ip, ip_min_conf, stride, conf)) {
            const bool hi_conf = (conf >= 5u);
            const uint8_t bucket = hi_conf ? 2u : 1u;
            const double prec = credit_.precision(1, bucket, bw_hi);
            const double late = credit_.late_rate(1, bucket, bw_hi);
            const uint16_t samples = credit_.sample_count(1, bucket, bw_hi);

            auto dec = lookahead_ctrl_.decide(1, ev.ip, cl_addr, bw_hi, prec, late, samples, seq_conf);
            if (!hi_conf) {
                const uint8_t med_cap = bw_hi ? 2u : 4u;
                if (dec.max_lookahead > med_cap) dec.max_lookahead = med_cap;
                if (bw_pressure >= 2u) dec.fill_l2 = false;
            }

            if (dec.max_lookahead == 0u) {
                const uint8_t mask = (bw_pressure >= 3u) ? 31u : (bw_hi ? 15u : 7u);
                if (!pc_noisy && guard_level == GuardLevel::Allow &&
                    (bw_mon_.next_probe_ctr() & mask) == 0u) {
                    const int64_t pf_cl_s = static_cast<int64_t>(cl_addr) + static_cast<int64_t>(stride);
                    if (pf_cl_s > 0 && (static_cast<uint64_t>(pf_cl_s) >> 6) == ev.page) {
                        if (issue_step(static_cast<uint64_t>(pf_cl_s), 1, bucket, false)) {
                            ++s1_issued;
                            ++total_issued;
                        }
                    }
                }
            } else {
                bool allow_s1 = true;
                if (guard_level == GuardLevel::HardSuppress && prec < 0.60) {
                    if ((bw_mon_.next_probe_ctr() & 31u) == 0u) {
                        dec.max_lookahead = 1u;
                        dec.max_issue = 1u;
                        dec.fill_l2 = false;
                    } else {
                        allow_s1 = false;
                    }
                }
                if (allow_s1 && pc_noisy) {
                    if ((bw_hi && prec < 0.75) || (!bw_hi && (prec < 0.55 || mshr_occ >= 0.50))) {
                        allow_s1 = false;
                    } else {
                        dec.max_lookahead = 1u;
                        dec.max_issue = 1u;
                        dec.fill_l2 = false;
                    }
                }
                if (allow_s1 && bw_pressure >= 3u && samples >= 16u && prec < 0.50) {
                    if ((bw_mon_.next_probe_ctr() & 31u) != 0u) {
                        allow_s1 = false;
                    } else {
                        dec.max_lookahead = 1u;
                        dec.max_issue = 1u;
                        dec.fill_l2 = false;
                    }
                }
                if (allow_s1) {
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

    // 4. Specialists 2 (PageDeltaSig), 3 (PageBopSpatial), 5 (PageFootprintVelocity):
    //    unified credit-ranked arbitration with universal pollution guard & accuracy kill-switch
    if (spatial_proposals.count > 0) {
        struct Ranked {
            size_t idx;
            double score;
            double decision_prec;
            double raw_prec;
            uint16_t samples;
        };
        std::array<Ranked, agent_l2c_ns::MAX_PROPOSALS> order{};
        for (size_t i = 0; i < spatial_proposals.count; ++i) {
            const auto& p = spatial_proposals.items[i];
            const uint16_t samples = credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi);
            const double prec = credit_.precision(p.specialist_id, p.bucket_id, bw_hi);
            double dec_prec = prec;
            // Tightened cold-start prior (only when samples < 6; NEVER override when samples >= 6)
            if (samples < 6u) {
                if (p.specialist_id == agent_l2c_ns::PageDeltaSigSpecialist::SPEC_ID &&
                    (p.bucket_id & 1u) != 0u) {
                    if (bw_hi && credit_.sample_count(p.specialist_id, p.bucket_id, false) >= 6u) {
                        dec_prec = credit_.precision(p.specialist_id, p.bucket_id, false);
                    } else {
                        dec_prec = std::max(prec, 0.40);
                    }
                } else if (p.specialist_id == agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID) {
                    if (bw_hi && credit_.sample_count(p.specialist_id, p.bucket_id, false) >= 6u) {
                        dec_prec = credit_.precision(p.specialist_id, p.bucket_id, false);
                    } else {
                        dec_prec = std::max(prec, 0.40);
                    }
                }
            }
            order[i] = {i, dec_prec * static_cast<double>(p.priority), dec_prec, prec, samples};
        }
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(spatial_proposals.count),
                  [](const Ranked& a, const Ranked& b) { return a.score > b.score; });

        uint8_t max_spatial = knobs_.max_degree_low_bw;
        if (bw_pressure >= 3u || bw >= knobs_.high_bw_thresh) {
            max_spatial = knobs_.max_degree_high_bw;
        } else if (bw_pressure >= 2u || bw >= knobs_.mid_bw_thresh) {
            max_spatial = knobs_.max_degree_mid_bw;
        }
        if (s3_spht_emitted > 0 && bw_pressure == 0u && bw < knobs_.mid_bw_thresh) {
            max_spatial = std::max<uint8_t>(max_spatial, 6u);
        }
        if (s5_hiconf_emitted > 0 && bw_pressure <= 1u) {
            max_spatial = std::max<uint8_t>(max_spatial, 6u);
        }

        // Accuracy-proportional arbitration: only restrict spatial companions if s1 actually issued
        const double top_prec = order[0].decision_prec;
        if (s1_issued > 0u) {
            if (top_prec >= 0.78) {
                max_spatial = (bw_pressure >= 3u) ? 1u : (bw_pressure == 2u ? 3u : 5u);
            } else if (s5_hiconf_emitted > 0 || top_prec >= 0.60) {
                max_spatial = (bw_pressure >= 3u) ? 1u : (bw_pressure == 2u ? 2u : 4u);
            } else {
                max_spatial = (bw_pressure >= 2u) ? 0u : 1u;
            }
        }
        if (top_prec < 0.32 && bw_pressure == 0u) {
            max_spatial = std::min<uint8_t>(max_spatial, 1u);
        }

        // ContextPollutionGuard access-level gating
        bool hard_suppress_probe_allowed = false;
        if (guard_level == GuardLevel::HardSuppress) {
            bool any_hi_prec = false;
            for (size_t i = 0; i < spatial_proposals.count; ++i) {
                if (order[i].decision_prec >= 0.75) {
                    any_hi_prec = true;
                    break;
                }
            }
            if (any_hi_prec && (bw_mon_.next_probe_ctr() & 31u) == 0u) {
                hard_suppress_probe_allowed = true;
                max_spatial = std::min<uint8_t>(max_spatial, 1u);
            } else {
                max_spatial = 0u;
            }
        } else if (guard_level == GuardLevel::DemoteLLC) {
            max_spatial = std::min<uint8_t>(max_spatial, 1u);
        }

        std::array<uint8_t, CreditTracker::MAX_SPECS> spec_issued{};
        uint8_t kill_checked_mask = 0u;
        uint8_t sp_issued = 0u;
        for (size_t i = 0; i < spatial_proposals.count && sp_issued < max_spatial; ++i) {
            const auto& r = order[i];
            const auto& p = spatial_proposals.items[r.idx];
            if ((p.pf_cl_addr >> 6) != ev.page) continue;
            if (credit_.is_inflight(p.pf_cl_addr)) continue;

            bool force_llc = false;
            if (guard_level == GuardLevel::HardSuppress) {
                if (!hard_suppress_probe_allowed || r.decision_prec < 0.75) continue;
                force_llc = true;
            } else if (guard_level == GuardLevel::DemoteLLC) {
                if (sp_issued >= 1u) break;
                force_llc = true;
            }

            // Global-bucket low-precision kill-switch (active at ALL bw_pressure levels incl. FullBW)
            bool kill_probe_llc = false;
            if (r.samples >= 16u && r.raw_prec < 0.16) {
                const uint8_t sbit = static_cast<uint8_t>(1u << (p.specialist_id & 7u));
                if ((kill_checked_mask & sbit) != 0u) continue;
                kill_checked_mask |= sbit;
                if ((bw_mon_.next_probe_ctr() & 15u) != 0u) continue;
                force_llc = true;
                kill_probe_llc = true;
            } else if (r.samples >= 16u &&
                       ((bw_pressure == 0u && r.raw_prec < 0.28) ||
                        (bw_pressure >= 1u && r.raw_prec < 0.35))) {
                if (spec_issued[p.specialist_id & 7u] >= 1u) continue;
                force_llc = true;
            }

            const bool effective_noisy = pc_noisy || (guard_level == GuardLevel::DemoteLLC);
            auto action = agent_l2c_ns::BwTimelinessController::decide_issue_action(
                r.decision_prec, p.specialist_id, p.bucket_id, bw_pressure, effective_noisy,
                ev.is_prefetch_trigger, p.fill_l2 && !force_llc, mshr_occ,
                knobs_.mshr_fill_l2_cap, bw_mon_);

            if (kill_probe_llc) {
                action = (bw_pressure >= 3u)
                    ? agent_l2c_ns::BwTimelinessController::IssueAction::Drop
                    : agent_l2c_ns::BwTimelinessController::IssueAction::FillLLC;
            }

            // Cold-start LLC probe under saturated BW (1-in-16) to avoid cold-start deadlock
            // on saturated LimitBW streams while keeping bad/noisy contexts strictly suppressed
            if (action == agent_l2c_ns::BwTimelinessController::IssueAction::Drop &&
                guard_level == GuardLevel::Allow &&
                bw_pressure >= 3u &&
                r.samples < 8u &&
                (p.specialist_id == agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID ||
                 p.specialist_id == agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID ||
                 (p.specialist_id == agent_l2c_ns::PageDeltaSigSpecialist::SPEC_ID &&
                  (p.bucket_id & 1u) != 0u))) {
                if ((bw_mon_.next_probe_ctr() & 15u) == 0u) {
                    action = agent_l2c_ns::BwTimelinessController::IssueAction::FillLLC;
                }
            }
            if (action == agent_l2c_ns::BwTimelinessController::IssueAction::Drop) continue;

            const bool fill_l2 =
                !force_llc && (action == agent_l2c_ns::BwTimelinessController::IssueAction::FillL2);
            if (issue_step(p.pf_cl_addr, p.specialist_id, p.bucket_id, fill_l2)) {
                ++spec_issued[p.specialist_id & 7u];
                ++sp_issued;
                ++total_issued;
            }
        }
    }

    // 5. Specialist 0: Next-Line fallback with AdaptiveLookaheadController (+4..+8)
    if ((knobs_.enable_mask & (1u << 0)) && s1_issued == 0u && total_issued == 0u && !pc_throttled) {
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

        if (guard_level == GuardLevel::HardSuppress) {
            if (eff_prec >= 0.75 && seq_conf >= 3u && (bw_mon_.next_probe_ctr() & 31u) == 0u) {
                const uint64_t pf_cl = cl_addr + 1u;
                if ((pf_cl >> 6) == ev.page) {
                    issue_step(pf_cl, 0, nl_base_b, false);
                }
            }
            return metadata_in;
        }

        if (ev.is_prefetch_trigger && seq_conf < 3u) {
            if (bw_pressure >= 2u && eff_prec < 0.65) return metadata_in;
            if (eff_samples >= 16u && eff_prec < 0.55 && (bw_pressure >= 1u || mshr_occ >= 0.40)) {
                return metadata_in;
            }
        }

        auto dec = lookahead_ctrl_.decide(0, ev.ip, cl_addr, bw_hi, eff_prec, eff_late,
                                          eff_samples, seq_conf);
        if (dec.max_lookahead > 2u && seq_conf < 3u && (bw_hi || eff_prec < 0.85)) {
            dec.max_lookahead = bw_hi ? 1u : 2u;
        }
        if (deep_samples >= 16u && deep_prec < 0.30 && dec.max_lookahead > 1u) {
            dec.max_lookahead = 1u;
        }
        if (dec.max_lookahead <= 1u && dec.max_issue > 1u) {
            dec.max_issue = dec.max_lookahead;
        }

        if (dec.max_lookahead == 0u) {
            const bool allow_probe =
                !pc_noisy && guard_level == GuardLevel::Allow &&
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

        if (pc_noisy || guard_level == GuardLevel::DemoteLLC) {
            if (bw_hi && eff_prec < 0.75) return metadata_in;
            if (!bw_hi && (eff_prec < 0.55 || mshr_occ >= 0.50)) return metadata_in;
            dec.max_lookahead = 1u;
            dec.max_issue = 1u;
            dec.fill_l2 = false;
        }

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
            if ((pf_cl >> 6) != ev.page) break;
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
    credit_.on_evict_l2(evicted_cl, pc_filter_, poll_guard_);
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageFootprintVelocitySpecialist::SPEC_ID)) {
        s5_page_footprint_velocity_.on_evict_l2(evicted_cl);
    }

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
            agent_l2c_ns::PageDeltaSigSpecialist::NAME,
            agent_l2c_ns::PageBopSpatialSpecialist::NAME,
            "reserved_s4",
            agent_l2c_ns::PageFootprintVelocitySpecialist::NAME,
        });
    }
}
