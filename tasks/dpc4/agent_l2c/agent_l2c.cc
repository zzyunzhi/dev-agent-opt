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
    lookahead_ctrl_.reset();
    arbiter_.reset();
    s0_next_line_.reset();
    s1_ip_stride_.reset();
    s2_page_delta_sig_.reset();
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

    // Update real-time BW congestion monitor, effective 4-tier BW classifier & intra-page seq trackers
    bw_mon_.on_access(bw, mshr_occ, cache_hit == 0);
    lookahead_ctrl_.observe_mshr(mshr_occ);
    const uint8_t seq_conf = lookahead_ctrl_.update_page_seq(cl_addr);
    const auto page_seq = arbiter_.observe_page_access(cl_addr);
    const uint8_t eff_bw_tier =
        arbiter_.classify_bw_tier(bw_mon_.bw_pressure(), bw, bw_mon_.avg_fill_lat(), mshr_occ);
    const bool bw_hi = (eff_bw_tier >= 2u) || (bw >= knobs_.high_bw_thresh);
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

    // 1. Update closed-loop credit, timeliness, 4-tier Q-utility, and per-PC/page throttle trackers
    credit_.on_demand(cl_addr, now_cycle, cache_hit != 0, useful_prefetch,
                      bw_mon_.avg_fill_lat(), pc_filter_, arbiter_);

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

    // Zero-PC-safe PC vs. page throttle queries
    const bool is_zero_pc = (ev.ip == 0);
    const bool pc_throttled = is_zero_pc ? false : pc_filter_.is_throttled(ev.ip);
    const bool pc_noisy = is_zero_pc ? false : pc_filter_.is_noisy(ev.ip);
    const bool page_noisy = page_seq.is_noisy;
    const uint16_t tracked_sig =
        is_zero_pc ? agent_l2c_ns::UnifiedQArbiter::encode_page_sig(ev.page)
                   : agent_l2c_ns::PcThrottleFilter::encode_pc_sig(ev.ip);

    // 3. Collect ALL specialist proposals into a single stack-allocated UnifiedPool (MAX = 24)
    agent_l2c_ns::UnifiedQArbiter::UnifiedPool pool;

    // Helper: extrapolate high-accuracy late s2/s3 deltas (m = 2..ext_max) tagged in (bucket | 4)
    auto maybe_extrapolate = [&](uint8_t spec_id, uint8_t base_bkt, uint64_t base_pf_cl,
                                 bool base_fill_l2, uint8_t base_prio,
                                 const agent_l2c_ns::UnifiedQArbiter::EffectiveStats& st) {
        if (st.is_cold || eff_bw_tier > 2u || st.eff_prec < 0.78 || st.eff_late < 0.35) return;
        const int64_t d = static_cast<int64_t>(base_pf_cl) - static_cast<int64_t>(cl_addr);
        if (d == 0 || std::abs(d) > 16) return;

        uint8_t ext_max = 2u;
        if (st.eff_prec >= 0.90 && st.eff_late >= 0.55 && eff_bw_tier <= 1u) {
            ext_max = 5u;
        } else if (eff_bw_tier <= 1u) {
            ext_max = 3u;
        }

        const uint8_t ext_bkt = static_cast<uint8_t>(base_bkt | 4u);
        auto ext_st = arbiter_.effective_prec_and_util(spec_id, ext_bkt, eff_bw_tier);
        int16_t ext_q = ext_st.q_util;
        double ext_prec = ext_st.eff_prec;
        double ext_late = ext_st.eff_late;
        uint16_t ext_samples = ext_st.samples;
        if (ext_bkt != base_bkt && ext_st.is_cold) {
            // Seed cold extrapolated bucket conservatively from verified parent bucket
            ext_q = static_cast<int16_t>((static_cast<int32_t>(st.q_util) * 3) / 4);
            ext_prec = st.eff_prec * 0.90;
            ext_late = st.eff_late;
        } else if (ext_q < 0) {
            return;  // Closed-loop self-verification rejected extrapolation
        }

        for (uint8_t m = 2u; m <= ext_max; ++m) {
            const int64_t proj_s =
                static_cast<int64_t>(cl_addr) + static_cast<int64_t>(m) * d;
            if (proj_s <= 0) break;
            const uint64_t proj_cl = static_cast<uint64_t>(proj_s);
            if ((proj_cl >> 6) != ev.page) break;  // STRICT 4 KB physical page boundary
            if (credit_.is_inflight(proj_cl)) continue;
            const uint8_t prio =
                static_cast<uint8_t>(std::max<int>(96, static_cast<int>(base_prio) - 6 * (m - 1)));
            pool.push(proj_cl, cl_addr, ev.page, spec_id, ext_bkt, base_fill_l2, prio,
                      ext_q, ext_prec, ext_late, ext_samples, /*is_cold=*/false,
                      /*is_extrapolated=*/true, /*count_for_consensus=*/(ext_q >= 0));
        }
    };

    // 3a. Specialist 1: IP-Stride with dynamic high-accuracy lookahead (up to +8)
    bool ip_stride_matched = false;
    if (knobs_.enable_mask & (1u << 1)) {
        const uint8_t ip_min_conf = pc_throttled ? 4u : 2u;
        int16_t stride = 0;
        uint8_t conf = 0;
        if (s1_ip_stride_.lookup(ev.ip, ip_min_conf, stride, conf)) {
            ip_stride_matched = true;
            const bool hi_conf = (conf >= 5u);
            const uint8_t bucket = hi_conf ? 2u : 1u;
            const auto st = arbiter_.effective_prec_and_util(1u, bucket, eff_bw_tier);
            auto dec = lookahead_ctrl_.decide(1u, ev.ip, cl_addr, bw_hi, st.eff_prec, st.eff_late,
                                              st.samples, seq_conf);

            uint8_t max_k = dec.max_lookahead;
            if (max_k == 0u && (st.q_util >= 0 || st.is_cold)) {
                max_k = 1u;
            }
            if (hi_conf && !st.is_cold) {
                if (st.eff_prec >= 0.88) {
                    const uint8_t elite_k =
                        (eff_bw_tier == 0u) ? ((st.eff_late >= 0.20) ? 8u : 6u)
                        : (eff_bw_tier == 1u) ? 6u
                        : (eff_bw_tier == 2u) ? 4u : 2u;
                    if (max_k < elite_k) max_k = elite_k;
                } else if (st.eff_prec >= 0.72) {
                    const uint8_t strong_k =
                        (eff_bw_tier == 0u) ? ((st.eff_late >= 0.30) ? 6u : 4u)
                        : (eff_bw_tier == 1u) ? 4u
                        : (eff_bw_tier == 2u) ? 2u : 1u;
                    if (max_k < strong_k) max_k = strong_k;
                }
            }
            if (!hi_conf) {
                static constexpr std::array<uint8_t, 4> MED_CAP = {4u, 3u, 2u, 1u};
                if (max_k > MED_CAP[eff_bw_tier]) max_k = MED_CAP[eff_bw_tier];
            }
            if (max_k == 0u) max_k = 1u;  // Let UnifiedQArbiter decide drop vs rare probe

            const bool pref_fill_l2 = hi_conf ? dec.fill_l2 : (eff_bw_tier < 2u && dec.fill_l2);
            const bool lead_edge = (st.eff_late >= 0.35 && max_k >= 2u);
            const bool allow_cons = (st.q_util >= 0 || st.is_cold);

            for (uint8_t k = 1u; k <= max_k; ++k) {
                const int64_t pf_cl_s =
                    static_cast<int64_t>(cl_addr) + static_cast<int64_t>(k) * static_cast<int64_t>(stride);
                if (pf_cl_s <= 0) break;
                const uint64_t pf_cl = static_cast<uint64_t>(pf_cl_s);
                if ((pf_cl >> 6) != ev.page) break;  // STRICT 4 KB physical page boundary
                if (credit_.is_inflight(pf_cl)) continue;
                const uint8_t prio = lead_edge
                                         ? static_cast<uint8_t>(196u - (max_k - k) * 4u)
                                         : static_cast<uint8_t>(192u - (k - 1u) * 4u);
                pool.push(pf_cl, cl_addr, ev.page, 1u, bucket, pref_fill_l2, prio,
                          st.q_util, st.eff_prec, st.eff_late, st.samples, st.is_cold,
                          /*is_extrapolated=*/false, allow_cons);
            }
        }
    }

    // 3b. Specialist 2: PageDeltaSig (+ timeliness lookahead extrapolation)
    agent_l2c_ns::ProposalList s2_proposals;
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageDeltaSigSpecialist::SPEC_ID)) {
        s2_page_delta_sig_.operate(ev, eff_bw_tier, bw_hi, credit_, s2_proposals);
        size_t best_ext_idx = s2_proposals.count;
        uint8_t best_ext_prio = 0u;
        int64_t best_ext_absd = 64;
        for (size_t i = 0; i < s2_proposals.count; ++i) {
            const auto& p = s2_proposals.items[i];
            if (p.pf_cl_addr == 0 || (p.pf_cl_addr >> 6) != ev.page) continue;
            const auto st = arbiter_.effective_prec_and_util(p.specialist_id, p.bucket_id, eff_bw_tier);
            if (!credit_.is_inflight(p.pf_cl_addr)) {
                pool.push(p.pf_cl_addr, cl_addr, ev.page, p.specialist_id, p.bucket_id,
                          p.fill_l2, p.priority, st.q_util, st.eff_prec, st.eff_late, st.samples,
                          st.is_cold, /*is_extrapolated=*/false, (st.q_util >= 0 || st.is_cold));
            }
            const int64_t d = static_cast<int64_t>(p.pf_cl_addr) - static_cast<int64_t>(cl_addr);
            const int64_t ad = std::abs(d);
            if (ad > 0 && ad <= 16 &&
                (p.priority > best_ext_prio || (p.priority == best_ext_prio && ad < best_ext_absd))) {
                best_ext_prio = p.priority;
                best_ext_absd = ad;
                best_ext_idx = i;
            }
        }
        if (best_ext_idx < s2_proposals.count) {
            const auto& p = s2_proposals.items[best_ext_idx];
            const auto st = arbiter_.effective_prec_and_util(p.specialist_id, p.bucket_id, eff_bw_tier);
            maybe_extrapolate(p.specialist_id, p.bucket_id, p.pf_cl_addr,
                              p.fill_l2, p.priority, st);
        }
    }

    // 3c. Specialist 3: PageBopSpatial (+ BOP timeliness lookahead extrapolation)
    size_t s3_count = 0;
    if (knobs_.enable_mask & (1u << agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID)) {
        const uint8_t s3_spht_bkt =
            static_cast<uint8_t>(((ev.ip == 0) ? 4u : 0u) | 2u | (bw_hi ? 1u : 0u));
        const auto spht_st = arbiter_.effective_prec_and_util(
            agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, s3_spht_bkt, eff_bw_tier);
        const double s3_spht_prec = spht_st.is_cold ? 0.45 : spht_st.eff_prec;

        std::array<agent_l2c_ns::PageBopSpatialSpecialist::Candidate, 8> s3_cands{};
        s3_count = s3_page_bop_spatial_.operate(cl_addr, ev.ip, bw_hi, s3_spht_prec, s3_cands);
        size_t bop_seen = 0;
        for (size_t i = 0; i < s3_count; ++i) {
            const auto& c = s3_cands[i];
            if (c.pf_cl_addr == 0 || (c.pf_cl_addr >> 6) != ev.page) continue;
            const bool is_spht = (c.bucket_id & 2u) != 0u;
            const uint8_t prio = is_spht ? (c.fill_l2 ? 168u : 132u)
                                         : ((bop_seen == 0u) ? 156u : 124u);
            if (!is_spht) ++bop_seen;
            const auto st = arbiter_.effective_prec_and_util(
                agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, c.bucket_id, eff_bw_tier);
            if (!credit_.is_inflight(c.pf_cl_addr)) {
                pool.push(c.pf_cl_addr, cl_addr, ev.page,
                          agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID, c.bucket_id,
                          c.fill_l2, prio, st.q_util, st.eff_prec, st.eff_late, st.samples,
                          st.is_cold, /*is_extrapolated=*/false, (st.q_util >= 0 || st.is_cold));
            }
            // Extrapolate intra-page BOP deltas (not irregular SPHT bitmasks)
            if (!is_spht && bop_seen == 1u) {
                maybe_extrapolate(agent_l2c_ns::PageBopSpatialSpecialist::SPEC_ID,
                                  c.bucket_id, c.pf_cl_addr, c.fill_l2, prio, st);
            }
        }
    }

    // 3d. Specialist 0: Next-Line gated by per-page forward sequentiality & own bucket utility
    //     (Removed bucket-1-for-bucket-0 borrowing; eliminates lbm_s 0% / xalancbmk 3.8% pollution)
    if ((knobs_.enable_mask & (1u << 0)) && !pc_throttled && !(is_zero_pc && page_noisy)) {
        const uint8_t fwd_seq = page_seq.fwd_seq_streak;
        const bool pref_trig_blocked =
            ev.is_prefetch_trigger && fwd_seq < 3u && eff_bw_tier >= 2u;
        const bool allow_base_nl =
            !pref_trig_blocked &&
            ((cache_hit != 0) ? (fwd_seq >= 2u)
                              : (fwd_seq >= 1u || (!ip_stride_matched && s2_proposals.count == 0u &&
                                                   s3_count == 0u)));

        if (allow_base_nl) {
            const uint8_t nl_base_b = (cache_hit != 0) ? 0u : 1u;
            const uint8_t nl_deep_b = (cache_hit != 0) ? 2u : 3u;
            const auto base_st = arbiter_.effective_prec_and_util(0u, nl_base_b, eff_bw_tier);
            const auto deep_st = arbiter_.effective_prec_and_util(0u, nl_deep_b, eff_bw_tier);

            // Base +1 next-line
            const uint64_t pf_cl1 = cl_addr + 1u;
            if ((pf_cl1 >> 6) == ev.page && !credit_.is_inflight(pf_cl1)) {
                const bool nl_cons = (fwd_seq >= 2u && base_st.q_util > 0);
                const uint8_t prio1 = (fwd_seq >= 2u) ? 128u : 92u;
                const bool fill_l2_1 = (base_st.is_cold || base_st.eff_prec >= 0.55);
                pool.push(pf_cl1, cl_addr, ev.page, 0u, nl_base_b, fill_l2_1, prio1,
                          base_st.q_util, base_st.eff_prec, base_st.eff_late, base_st.samples,
                          base_st.is_cold, /*is_extrapolated=*/false, nl_cons);
            }

            // Deep next-line (k >= 2): strictly requires page_filter_ forward seq_streak >= 2
            if (fwd_seq >= 2u && (deep_st.q_util >= 0 || deep_st.is_cold)) {
                const auto& ref_st = (deep_st.samples >= 12u) ? deep_st : base_st;
                auto dec = lookahead_ctrl_.decide(0u, ev.ip, cl_addr, bw_hi, ref_st.eff_prec,
                                                  ref_st.eff_late, ref_st.samples,
                                                  std::max(seq_conf, fwd_seq));
                uint8_t max_k = dec.max_lookahead;
                if (ref_st.eff_prec >= 0.88 && !ref_st.is_cold) {
                    const uint8_t elite_k =
                        (eff_bw_tier == 0u) ? 8u : (eff_bw_tier == 1u) ? 6u : (eff_bw_tier == 2u) ? 4u : 2u;
                    if (max_k < elite_k) max_k = elite_k;
                }
                if (max_k > 2u && fwd_seq < 3u && (eff_bw_tier >= 2u || ref_st.eff_prec < 0.80)) {
                    max_k = (eff_bw_tier >= 2u) ? 1u : 2u;
                }
                const bool deep_cons = (fwd_seq >= 3u && deep_st.q_util > 0);
                for (uint8_t k = 2u; k <= max_k; ++k) {
                    const uint64_t pf_cl = cl_addr + static_cast<uint64_t>(k);
                    if ((pf_cl >> 6) != ev.page) break;
                    if (credit_.is_inflight(pf_cl)) continue;
                    const uint8_t prio =
                        static_cast<uint8_t>(std::max<int>(84, 124 - static_cast<int>(k) * 4));
                    const bool fill_l2_k = dec.fill_l2 && (deep_st.is_cold || deep_st.eff_prec >= 0.55);
                    pool.push(pf_cl, cl_addr, ev.page, 0u, nl_deep_b, fill_l2_k, prio,
                              deep_st.q_util, deep_st.eff_prec, deep_st.eff_late, deep_st.samples,
                              deep_st.is_cold, /*is_extrapolated=*/false, deep_cons);
                }
            }
        }
    }

    // 4. Unified Cross-Specialist Q-Utility Arbitration, Consensus Boost & Dynamic Degree Dispatch
    auto issue_step = [&](uint64_t pf_cl, uint8_t spec_id, uint8_t bucket_id,
                          bool fill_l2, bool consensus) -> bool {
        // Strict hardware invariant: NEVER cross a 4 KB physical page boundary at L2C!
        if ((pf_cl >> 6) != ev.page) return false;
        if (credit_.is_inflight(pf_cl)) return false;
        const champsim::address pf_addr{pf_cl << LOG2_BLOCK_SIZE};
        if (intern_->prefetch_line(pf_addr, fill_l2, 0)) {
            if (!is_zero_pc) {
                pc_filter_.on_issue(ev.ip);
            }
            credit_.record_issue(pf_cl, spec_id, bucket_id, bw_hi, fill_l2,
                                 tracked_sig, eff_bw_tier, is_zero_pc, consensus,
                                 now_cycle, pc_filter_, arbiter_);
            bw_mon_.on_prefetch_issue();
            if (probe_) {
                probe_->on_prefetch_issued(spec_id, bucket_id, bw, pf_cl, in_roi);
            }
            return true;
        }
        return false;
    };

    arbiter_.arbitrate_and_issue(pool, eff_bw_tier, is_zero_pc, pc_throttled, pc_noisy,
                                 page_noisy, cache_hit, page_seq.fwd_seq_streak,
                                 mshr_occ, knobs_.mshr_fill_l2_cap, issue_step);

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
    arbiter_.observe_fill_latency(measured_lat, bw_mon_.bw_pressure());
    credit_.on_evict_l2(evicted_cl, pc_filter_, arbiter_);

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
        });
    }
}
