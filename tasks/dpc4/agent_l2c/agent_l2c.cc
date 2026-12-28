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
    s2_page_delta_sig_.reset();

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
    if (knobs_.enable_mask & (1u << 2)) {
        s2_page_delta_sig_.operate(ev, bw_pressure, bw_hi, credit_, proposals);
    }
    // Skip next_line when ip_stride or page_delta_sig already matched (avoids +1 pollution on non-unit strides)
    if ((knobs_.enable_mask & (1u << 0)) && proposals.count == 0) {
        s0_next_line_.propose(ev, 0, proposals, nl_la, pc_throttled);
    }

    if (proposals.count == 0) return metadata_in;

    // 5. Rank proposals by empirical Jeffreys precision * priority
    struct Ranked {
        size_t idx;
        double score;
        double prec;
        double decision_prec;
    };
    std::array<Ranked, agent_l2c_ns::MAX_PROPOSALS> order{};
    for (size_t i = 0; i < proposals.count; ++i) {
        const auto& p = proposals.items[i];
        const double prec = credit_.precision(p.specialist_id, p.bucket_id, bw_hi);
        double dec_prec = prec;
        // Avoid cold-start starvation under saturated LimitBW for high-confidence s2 buckets;
        // after 8 real observations (total >= 12), pure CreditTracker precision takes over.
        if (p.specialist_id == agent_l2c_ns::PageDeltaSigSpecialist::SPEC_ID &&
            (p.bucket_id & 1u) != 0u &&
            credit_.sample_count(p.specialist_id, p.bucket_id, bw_hi) < 12u) {
            dec_prec = std::max(prec, 0.52);
        }
        order[i] = {i, dec_prec * static_cast<double>(p.priority), prec, dec_prec};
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

    const uint16_t pc_sig = agent_l2c_ns::PcThrottleFilter::encode_pc_sig(ev.ip);
    uint8_t issued = 0;
    for (size_t i = 0; i < proposals.count && issued < max_deg; ++i) {
        const auto& r = order[i];
        const auto& p = proposals.items[r.idx];

        // Strict 4 KB physical page invariant (L2C uses randomized physical addresses)
        if ((p.pf_cl_addr >> 6) != ev.page) continue;

        // Avoid re-issuing lines already tracked in-flight/resident in CreditTracker
        if (credit_.is_inflight(p.pf_cl_addr)) continue;

        // pc_filter_ only tracks outcomes of PC-based specialists (0 and 1)
        const bool eff_pc_noisy = (p.specialist_id <= 1u) ? pc_noisy : false;
        const auto action = agent_l2c_ns::BwTimelinessController::decide_issue_action(
            r.decision_prec, p.specialist_id, p.bucket_id, bw_pressure, eff_pc_noisy,
            ev.is_prefetch_trigger, p.fill_l2, mshr_occ, knobs_.mshr_fill_l2_cap, bw_mon_);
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
            agent_l2c_ns::PageDeltaSigSpecialist::NAME,
        });
    }
}
