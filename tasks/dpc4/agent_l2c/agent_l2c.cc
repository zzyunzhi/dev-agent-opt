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
    s0_next_line_.reset();
    s1_ip_stride_.reset();
    s3_page_bop_spatial_.reset();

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

    // Update real-time BW congestion monitor
    bw_mon_.on_access(bw, mshr_occ, cache_hit == 0);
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

    // 3. Query per-PC throttle state & compute closed-loop lookahead distance hints
    const bool pc_throttled = pc_filter_.is_throttled(ev.ip);
    const bool pc_noisy = pc_filter_.is_noisy(ev.ip);

    const uint8_t ip_min_conf = pc_throttled ? 4u : 2u;
    const uint8_t ip_la_b1 = agent_l2c_ns::BwTimelinessController::compute_lookahead_dist(
        credit_.precision(1, 1, bw_hi), credit_.late_rate(1, 1, bw_hi), bw_pressure);
    const uint8_t ip_la_b2 = agent_l2c_ns::BwTimelinessController::compute_lookahead_dist(
        credit_.precision(1, 2, bw_hi), credit_.late_rate(1, 2, bw_hi), bw_pressure);

    const uint8_t nl_base_b = (cache_hit != 0) ? 0u : 1u;
    const uint8_t nl_deep_b = (cache_hit != 0) ? 2u : 3u;
    uint8_t nl_la = agent_l2c_ns::BwTimelinessController::compute_lookahead_dist(
        credit_.precision(0, nl_base_b, bw_hi), credit_.late_rate(0, nl_base_b, bw_hi), bw_pressure);
    if (nl_la > 1u && credit_.sample_count(0, nl_deep_b, bw_hi) >= 16u) {
        const double deep_prec = credit_.precision(0, nl_deep_b, bw_hi);
        if (deep_prec < 0.30) nl_la = 1u;
        else if (deep_prec < 0.45 && nl_la > 2u) nl_la = 2u;
    }

    // 4. Gather candidate proposals from enabled specialists with timeliness & PC hints
    agent_l2c_ns::ProposalList proposals;
    if (knobs_.enable_mask & (1u << 1)) {
        s1_ip_stride_.propose(ev, 1, proposals, ip_min_conf, ip_la_b1, ip_la_b2, bw_pressure);
    }
    // Skip next_line when ip_stride already matched this PC (avoids +1 pollution on non-unit strides)
    if ((knobs_.enable_mask & (1u << 0)) && proposals.count == 0) {
        s0_next_line_.propose(ev, 0, proposals, nl_la, pc_throttled);
    }

    // Specialist 3: Intra-4KB-Page Bidirectional BOP & Dual-Bitmask Spatial Footprint (SPHT)
    size_t s3_spht_emitted = 0;
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID)) {
        const uint8_t s3_spht_bkt = static_cast<uint8_t>(((ev.ip == 0) ? 4u : 0u) | 2u | (bw_hi ? 1u : 0u));
        const uint16_t s3_spht_samples =
            credit_.sample_count(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, s3_spht_bkt, bw_hi);
        double s3_spht_prec =
            credit_.precision(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, s3_spht_bkt, bw_hi);
        if (s3_spht_samples < 12u) {
            const uint8_t lo_bkt = static_cast<uint8_t>(s3_spht_bkt & ~1u);
            if (bw_hi && credit_.sample_count(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, lo_bkt, false) >= 12u) {
                s3_spht_prec = credit_.precision(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, lo_bkt, false);
            } else {
                s3_spht_prec = 0.45;
            }
        }

        std::array<agent_l2c_ns::PageBopSpatialSpecialist::Candidate, 8> s3_cands{};
        const size_t n_s3 = s3_page_bop_spatial_.operate(cl_addr, ev.ip, bw_hi, s3_spht_prec, s3_cands);
        size_t bop_seen = 0;
        for (size_t i = 0; i < n_s3; ++i) {
            const auto& c = s3_cands[i];
            // STRICT 4KB physical page boundary guard
            if (c.pf_cl_addr == 0 || (c.pf_cl_addr >> 6) != ev.page) continue;

            const bool is_spht = (c.bucket_id & 2u) != 0u;
            uint8_t prio = 120u;
            if (is_spht) {
                prio = c.fill_l2 ? 165u : 130u;
                ++s3_spht_emitted;
            } else {
                prio = (bop_seen == 0u) ? 145u : 120u;
                ++bop_seen;
            }

            // If s0 proposed the same line but s0 has poor precision while s3 is accurate,
            // allow s3 to claim the proposal so s0's low accuracy does not drop it.
            bool replaced_weak_s0 = false;
            for (size_t j = 0; j < proposals.count; ++j) {
                auto& existing = proposals.items[j];
                if (existing.pf_cl_addr == c.pf_cl_addr && existing.specialist_id == 0u) {
                    const double s0_prec = credit_.precision(0u, existing.bucket_id, bw_hi);
                    const double s3_prec = credit_.precision(
                        agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, c.bucket_id, bw_hi);
                    if (s0_prec < 0.25 && s3_prec >= 0.45) {
                        existing.specialist_id = agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID;
                        existing.bucket_id = c.bucket_id;
                        existing.fill_l2 = c.fill_l2;
                        existing.priority = prio;
                        replaced_weak_s0 = true;
                    }
                    break;
                }
            }
            if (!replaced_weak_s0) {
                proposals.push(c.pf_cl_addr, agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID,
                               c.bucket_id, c.fill_l2, prio);
            }
        }
    }

    if (proposals.count == 0) return metadata_in;

    // 5. Rank proposals by empirical Jeffreys precision * priority
    struct Ranked {
        size_t idx;
        double score;
        double prec;
    };
    std::array<Ranked, agent_l2c_ns::MAX_PROPOSALS> order{};
    for (size_t i = 0; i < proposals.count; ++i) {
        const auto& p = proposals.items[i];
        const double prec = credit_.precision(p.specialist_id, p.bucket_id, bw_hi);
        order[i] = {i, prec * static_cast<double>(p.priority), prec};
    }
    std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(proposals.count),
              [](const Ranked& a, const Ranked& b) { return a.score > b.score; });

    // Dynamic per-access issue cap driven by real-time BW pressure & PolicyKnobs
    uint8_t max_deg = knobs_.max_degree_low_bw;
    if (bw_pressure >= 3u || bw >= knobs_.high_bw_thresh) {
        max_deg = knobs_.max_degree_high_bw;
    } else if (bw_pressure >= 2u || bw >= knobs_.mid_bw_thresh) {
        max_deg = knobs_.max_degree_mid_bw;
    }
    // Allow SPHT new-page spatial burst (once per new 4KB page) up to 6 lines on unloaded FullBW
    if (s3_spht_emitted > 0 && bw_pressure == 0u && bw < knobs_.mid_bw_thresh) {
        max_deg = std::max<uint8_t>(max_deg, 6u);
    }

    const uint16_t pc_sig = agent_l2c_ns::PcThrottleFilter::encode_pc_sig(ev.ip);
    uint8_t issued = 0;
    for (size_t i = 0; i < proposals.count && issued < max_deg; ++i) {
        const auto& r = order[i];
        const auto& p = proposals.items[r.idx];

        // STRICT 4KB physical page invariant enforcement
        if ((p.pf_cl_addr >> 6) != ev.page) continue;

        // Avoid re-issuing lines already tracked in-flight/resident in CreditTracker
        if (credit_.is_inflight(p.pf_cl_addr)) continue;

        const bool eff_pc_noisy = (p.specialist_id <= 1u) ? pc_noisy : false;
        auto action = agent_l2c_ns::BwTimelinessController::decide_issue_action(
            r.prec, p.specialist_id, p.bucket_id, bw_pressure, eff_pc_noisy,
            ev.is_prefetch_trigger, p.fill_l2, mshr_occ, knobs_.mshr_fill_l2_cap, bw_mon_);

        // Cold-start probe for specialist 3 under saturated BW: let untested buckets
        // issue 1-in-4 probes to LLC so CreditTracker can measure their true accuracy.
        if (action == agent_l2c_ns::BwTimelinessController::IssueAction::Drop &&
            p.specialist_id == agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID &&
            bw_pressure >= 3u &&
            credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi) < 10u) {
            if ((bw_mon_.next_probe_ctr() & 3u) == 0u) {
                action = agent_l2c_ns::BwTimelinessController::IssueAction::FillLLC;
            }
        }
        if (action == agent_l2c_ns::BwTimelinessController::IssueAction::Drop) continue;

        const bool fill_l2 =
            (action == agent_l2c_ns::BwTimelinessController::IssueAction::FillL2);
        const champsim::address pf_addr{p.pf_cl_addr << LOG2_BLOCK_SIZE};
        if (intern_->prefetch_line(pf_addr, fill_l2, 0)) {
            const uint16_t tracked_pc_sig = (p.specialist_id <= 1u) ? pc_sig : 0u;
            if (p.specialist_id <= 1u) pc_filter_.on_issue(ev.ip);
            credit_.record_issue(p.pf_cl_addr, p.specialist_id, p.bucket_id,
                                 bw_hi, fill_l2, tracked_pc_sig, now_cycle, pc_filter_);
            bw_mon_.on_prefetch_issue();
            if (probe_) {
                probe_->on_prefetch_issued(p.specialist_id, p.bucket_id, bw, p.pf_cl_addr, in_roi);
            }
            ++issued;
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
            agent_l2c_ns::PageBopSpatialSpecialist::NAME,
        });
    }
}
