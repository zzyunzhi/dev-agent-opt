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
    s0_next_line_.reset();
    s1_ip_stride_.reset();
    s3_crosspage_offset_.reset();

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
    const bool bw_hi = (bw >= knobs_.high_bw_thresh);
    const double mshr_occ = intern_->get_mshr_occupancy_ratio();

    agent_l2c_ns::AccessEvent ev;
    ev.addr = raw_addr;
    ev.cl_addr = cl_addr;
    ev.page = raw_addr >> LOG2_PAGE_SIZE;
    ev.page_offset = static_cast<uint32_t>((raw_addr >> LOG2_BLOCK_SIZE) & 63u);
    ev.ip = ip.to<uint64_t>();
    ev.cycle = access_seq_;
    ev.cache_hit = cache_hit;
    ev.useful_prefetch = useful_prefetch;
    ev.dram_bw = bw;
    ev.mshr_occ = mshr_occ;
    ev.is_prefetch_trigger = (type == access_type::PREFETCH);

    // 1. Update closed-loop credit tracker on demand access
    credit_.on_demand(cl_addr);

    // Out-of-band residual probe (only active on train_mine)
    const long long retired = get_retired_insts(0);
    const bool in_roi = (retired >= static_cast<long long>(warmup_hint_));
    if (probe_) {
        probe_->on_demand_outcome(cl_addr, cache_hit != 0, useful_prefetch, in_roi);
        probe_->on_access(ev, static_cast<uint64_t>(std::max<long long>(0, retired)), warmup_hint_);
    }

    // 2. Specialists observe current access
    if (knobs_.enable_mask & (1u << 0)) s0_next_line_.observe(ev);
    if (knobs_.enable_mask & (1u << 1)) s1_ip_stride_.observe(ev);
    if (knobs_.enable_mask & (1u << 3)) s3_crosspage_offset_.observe(ev);

    // 3. Gather candidate proposals from enabled specialists
    agent_l2c_ns::ProposalList proposals;
    if (knobs_.enable_mask & (1u << 1)) s1_ip_stride_.propose(ev, 1, proposals);
    if (knobs_.enable_mask & (1u << 3)) s3_crosspage_offset_.propose(ev, 3, proposals);
    if (knobs_.enable_mask & (1u << 0)) s0_next_line_.propose(ev, 0, proposals);

    if (proposals.count == 0) return metadata_in;

    // 4. Rank proposals by empirical Jeffreys precision * priority, gate by BW budget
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

    const uint8_t max_deg =
        (bw >= knobs_.high_bw_thresh) ? knobs_.max_degree_high_bw
        : (bw >= knobs_.mid_bw_thresh ? knobs_.max_degree_mid_bw : knobs_.max_degree_low_bw);
    const double min_prec = bw_hi ? knobs_.min_prec_high_bw : knobs_.min_prec_low_bw;

    uint8_t issued = 0;
    for (size_t i = 0; i < proposals.count && issued < max_deg; ++i) {
        const auto& r = order[i];
        if (r.prec < min_prec) continue;
        const auto& p = proposals.items[r.idx];
        const bool fill_l2 = p.fill_l2 && (mshr_occ < knobs_.mshr_fill_l2_cap);
        const champsim::address pf_addr{p.pf_cl_addr << LOG2_BLOCK_SIZE};
        if (intern_->prefetch_line(pf_addr, fill_l2, 0)) {
            credit_.record_issue(p.pf_cl_addr, p.specialist_id, p.bucket_id, bw_hi);
            if (probe_) probe_->on_prefetch_issued(p.specialist_id, p.bucket_id, bw, p.pf_cl_addr, in_roi);
            ++issued;
        }
    }

    return metadata_in;
}

uint32_t agent_l2c::prefetcher_cache_fill(champsim::address addr, long, long,
                                          uint8_t, champsim::address evicted_addr,
                                          uint32_t metadata_in) {
    if (knobs_.enable_mask & (1u << 3)) {
        s3_crosspage_offset_.on_fill(addr.to<uint64_t>());
    }
    if (probe_) {
        const bool in_roi = (get_retired_insts(0) >= static_cast<long long>(warmup_hint_));
        probe_->on_evict_unused(evicted_addr.to<uint64_t>() >> LOG2_BLOCK_SIZE, in_roi);
    }
    return metadata_in;
}

void agent_l2c::prefetcher_cycle_operate() {}

void agent_l2c::prefetcher_final_stats() {
    if (probe_) {
        probe_->flush({
            agent_l2c_ns::NextLineSpecialist::NAME,
            agent_l2c_ns::IpStrideSpecialist::NAME,
            "unused_s2",
            agent_l2c_ns::CrossPageOffsetSpecialist::NAME,
        });
    }
}
