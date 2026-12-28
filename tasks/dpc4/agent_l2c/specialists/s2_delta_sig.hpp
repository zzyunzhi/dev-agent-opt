#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "../types.hpp"

namespace agent_l2c_ns {

// Specialist 2: Signature-Based Multi-Delta & Zero-PC Correlation Specialist (SPP/VLDP Hybrid).
// Combines:
//  - 16 KB superpage signature table (256 sets x 4 ways) for 4 KB page-cross continuity
//    plus seamless cross-16KB superpage signature inheritance.
//  - Partitioned 4096-entry pattern table: 2048 Pure-SPP (multi-PC & lookahead + VLDP order-1)
//    and 2048 PC-salted SPP (same-PC disambiguation).
//  - 512-entry global-delta fallback table for anonymous/zero-PC (ip == 0) indirect streams.
// Fixed-size, zero-heap-allocation, O(1) lookup, exact hardware storage accounting.
class DeltaSigSpecialist {
public:
    static constexpr const char* NAME = "delta_sig";

    static constexpr size_t PAGE_SETS = 256;
    static constexpr size_t PAGE_WAYS = 4;
    static constexpr size_t PATTERN_ENTRIES = 4096;
    static constexpr size_t PURE_PATTERN_ENTRIES = 2048;
    static constexpr size_t PC_PATTERN_ENTRIES = 2048;
    static constexpr size_t GLOBAL_ENTRIES = 512;

    // 8 bytes per entry: 256 * 4 * 8 = 8,192 bytes
    struct PageSigEntry {
        // Bits [24:0]: 25-bit 16 KB superpage tag ((cl_addr >> 16) & 0x01FFFFFFu)
        // Bits [31:25]: 7-bit zigzag-encoded last_delta (0 = none, 2..127 = +/-1..+/-63)
        uint32_t tag_and_delta = 0;
        // Bits [11:0]: 12-bit rolling delta signature
        // Bits [15:12]: sig_len (0..3)
        uint16_t sig_and_len = 0;
        // Cache-line offset within 16 KB superpage (cl_addr & 0xFF)
        uint8_t last_cl_off = 0;
        // Bit 0: valid, Bits [2:1]: 2-bit LRU (0..3), Bit 3: dup_access, Bits [7:4]: 4-bit pc_fp
        uint8_t flags = 0;

        uint32_t get_tag() const { return tag_and_delta & 0x01FFFFFFu; }
        uint8_t get_last_delta_enc() const {
            return static_cast<uint8_t>((tag_and_delta >> 25) & 0x7Fu);
        }
        void set_tag_and_delta(uint32_t tag, uint8_t enc_delta) {
            tag_and_delta = (tag & 0x01FFFFFFu) | (static_cast<uint32_t>(enc_delta & 0x7Fu) << 25);
        }

        uint16_t get_sig() const { return static_cast<uint16_t>(sig_and_len & 0x0FFFu); }
        uint8_t get_sig_len() const { return static_cast<uint8_t>((sig_and_len >> 12) & 0x0Fu); }
        void set_sig_and_len(uint16_t s, uint8_t len) {
            sig_and_len = static_cast<uint16_t>(
                (static_cast<uint32_t>(s) & 0x0FFFu) |
                ((static_cast<uint32_t>(len) & 0x0Fu) << 12));
        }

        bool is_valid() const { return (flags & 1u) != 0; }
        uint8_t get_lru() const { return static_cast<uint8_t>((flags >> 1) & 3u); }
        bool is_dup() const { return (flags & 8u) != 0; }
        uint8_t get_pc_fp() const { return static_cast<uint8_t>((flags >> 4) & 0x0Fu); }

        void set_lru(uint8_t lru) {
            flags = static_cast<uint8_t>((flags & ~0x06u) | ((lru & 3u) << 1));
        }
        void set_dup(bool dup) {
            flags = dup ? static_cast<uint8_t>(flags | 8u) : static_cast<uint8_t>(flags & ~8u);
        }
        void set_pc_fp(uint8_t fp) {
            flags = static_cast<uint8_t>((flags & 0x0Fu) | ((fp & 0x0Fu) << 4));
        }
        void set_flags(bool valid, uint8_t lru, bool dup, uint8_t fp) {
            flags = static_cast<uint8_t>((valid ? 1u : 0u) | ((lru & 3u) << 1) |
                                         (dup ? 8u : 0u) | ((fp & 0x0Fu) << 4));
        }
    };
    static_assert(sizeof(PageSigEntry) == 8, "PageSigEntry must be 8 bytes");

    // 8 bytes per entry: 4096 * 8 = 32,768 bytes
    struct PatternEntry {
        uint16_t tag = 0;    // signature or (sig ^ pc_hash) tag
        int8_t delta1 = 0;   // primary predicted CL delta in [-63, +63], non-zero
        int8_t delta2 = 0;   // secondary predicted CL delta in [-63, +63], non-zero
        uint8_t conf1 = 0;   // saturating 0..31 hit confidence for delta1
        uint8_t conf2 = 0;   // saturating 0..31 hit confidence for delta2
        uint8_t total = 0;   // saturating 0..31 total observations (halved at 31)
        uint8_t age = 0;     // replacement/staleness counter
    };
    static_assert(sizeof(PatternEntry) == 8, "PatternEntry must be 8 bytes");

    // 4 bytes per entry: 512 * 4 = 2,048 bytes
    struct GlobalDeltaEntry {
        int8_t pred_delta = 0;  // predicted CL delta in [-63, +63]
        uint8_t conf = 0;       // saturating 0..31 hit confidence
        uint8_t total = 0;      // saturating 0..31 total observations
        uint8_t valid = 0;      // bit 0 = valid, bits [3:1] = upper 3-bit sig tag
    };
    static_assert(sizeof(GlobalDeltaEntry) == 4, "GlobalDeltaEntry must be 4 bytes");

    // 16 bytes scalar state for ip == 0 global delta tracking
    struct LastGlobalState {
        uint64_t last_global_cl = 0;
        uint32_t global_sig = 0;
        int32_t last_global_delta = 0;
    };
    static_assert(sizeof(LastGlobalState) == 16, "LastGlobalState must be 16 bytes");

    // Exact hardware storage: 8,192 + 32,768 + 2,048 + 16 = 43,024 bytes (42.02 KB)
    static constexpr size_t STORAGE_BYTES =
        PAGE_SETS * PAGE_WAYS * sizeof(PageSigEntry) +
        PATTERN_ENTRIES * sizeof(PatternEntry) +
        GLOBAL_ENTRIES * sizeof(GlobalDeltaEntry) +
        sizeof(LastGlobalState);

    static_assert(STORAGE_BYTES == 43024, "DeltaSigSpecialist STORAGE_BYTES must equal 43,024 bytes");

    void reset() {
        for (auto& set : page_sig_table_) {
            for (size_t w = 0; w < PAGE_WAYS; ++w) {
                set[w] = PageSigEntry{};
                set[w].set_lru(static_cast<uint8_t>(w));
            }
        }
        for (auto& e : pattern_table_) e = PatternEntry{};
        for (auto& g : global_delta_table_) g = GlobalDeltaEntry{};
        global_state_ = LastGlobalState{};
    }

    void observe(const AccessEvent& ev) {
        const uint64_t cl = ev.cl_addr;
        const uint64_t sp = cl >> 8;  // 16 KB superpage (256 cache lines)
        const uint8_t off = static_cast<uint8_t>(cl & 0xFFu);
        const size_t set_idx = static_cast<size_t>(sp & (PAGE_SETS - 1));
        const uint32_t sp_tag = static_cast<uint32_t>((sp >> 8) & 0x01FFFFFFu);
        const uint32_t pc_h = hash_pc(ev.ip);
        const uint8_t pc_fp = make_pc_fp(ev.ip, pc_h);

        auto& set = page_sig_table_[set_idx];
        size_t hit_way = PAGE_WAYS;
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (set[w].is_valid() && set[w].get_tag() == sp_tag) {
                hit_way = w;
                break;
            }
        }

        if (hit_way < PAGE_WAYS) {
            auto& e = set[hit_way];
            const int32_t delta = static_cast<int32_t>(off) - static_cast<int32_t>(e.last_cl_off);
            if (delta == 0) {
                e.set_dup(true);
                touch_lru(set, hit_way);
            } else {
                const uint16_t old_sig = e.get_sig();
                const uint8_t old_len = e.get_sig_len();
                const uint8_t old_last_enc = e.get_last_delta_enc();
                const bool same_pc = (ev.ip != 0 && pc_fp == e.get_pc_fp());

                if (delta >= -63 && delta <= 63) {
                    const int8_t d8 = static_cast<int8_t>(delta);
                    if (old_len > 0) {
                        train_pure(old_sig, d8);
                        if (old_len >= 2 && old_last_enc != 0) {
                            train_pure(old_last_enc, d8);
                        }
                        if (same_pc) {
                            train_pc(old_sig, pc_h, d8);
                        }
                    }
                    const uint16_t new_sig = advance_sig(old_sig, delta);
                    const uint8_t new_len = (old_len < 3) ? static_cast<uint8_t>(old_len + 1) : 3u;
                    e.set_tag_and_delta(sp_tag, encode_delta(delta));
                    e.set_sig_and_len(new_sig, new_len);
                } else {
                    e.set_tag_and_delta(sp_tag, 0);
                    e.set_sig_and_len(0, 0);
                }
                e.last_cl_off = off;
                e.set_dup(false);
                e.set_pc_fp(pc_fp);
                touch_lru(set, hit_way);
            }
        } else {
            // Superpage miss: check adjacent 16 KB superpage for seamless cross-superpage continuity
            uint16_t init_sig = 0;
            uint8_t init_len = 0;
            uint8_t init_delta_enc = 0;

            if (off < 64 && sp > 0) {
                if (const PageSigEntry* prev = find_superpage(sp - 1)) {
                    const int32_t cross_d =
                        (256 + static_cast<int32_t>(off)) - static_cast<int32_t>(prev->last_cl_off);
                    if (cross_d > 0 && cross_d <= 63) {
                        const uint16_t old_sig = prev->get_sig();
                        const uint8_t old_len = prev->get_sig_len();
                        const uint8_t old_last_enc = prev->get_last_delta_enc();
                        const int8_t d8 = static_cast<int8_t>(cross_d);
                        if (old_len > 0) {
                            train_pure(old_sig, d8);
                            if (old_len >= 2 && old_last_enc != 0) {
                                train_pure(old_last_enc, d8);
                            }
                            if (ev.ip != 0 && pc_fp == prev->get_pc_fp()) {
                                train_pc(old_sig, pc_h, d8);
                            }
                        }
                        init_sig = advance_sig(old_sig, cross_d);
                        init_len = (old_len < 3) ? static_cast<uint8_t>(old_len + 1) : 3u;
                        init_delta_enc = encode_delta(cross_d);
                    }
                }
            } else if (off >= 192) {
                if (const PageSigEntry* next = find_superpage(sp + 1)) {
                    const int32_t cross_d =
                        static_cast<int32_t>(off) - (256 + static_cast<int32_t>(next->last_cl_off));
                    if (cross_d < 0 && cross_d >= -63) {
                        const uint16_t old_sig = next->get_sig();
                        const uint8_t old_len = next->get_sig_len();
                        const uint8_t old_last_enc = next->get_last_delta_enc();
                        const int8_t d8 = static_cast<int8_t>(cross_d);
                        if (old_len > 0) {
                            train_pure(old_sig, d8);
                            if (old_len >= 2 && old_last_enc != 0) {
                                train_pure(old_last_enc, d8);
                            }
                            if (ev.ip != 0 && pc_fp == next->get_pc_fp()) {
                                train_pc(old_sig, pc_h, d8);
                            }
                        }
                        init_sig = advance_sig(old_sig, cross_d);
                        init_len = (old_len < 3) ? static_cast<uint8_t>(old_len + 1) : 3u;
                        init_delta_enc = encode_delta(cross_d);
                    }
                }
            }

            const size_t vic = pick_victim(set);
            auto& e = set[vic];
            const uint8_t prev_lru = e.get_lru();
            e.set_tag_and_delta(sp_tag, init_delta_enc);
            e.set_sig_and_len(init_sig, init_len);
            e.last_cl_off = off;
            e.set_flags(true, prev_lru, false, pc_fp);
            touch_lru(set, vic);
        }

        // Anonymous/zero-PC (ip == 0) global delta stream update
        if (ev.ip == 0) {
            if (global_state_.last_global_cl != 0) {
                const int64_t g_diff =
                    static_cast<int64_t>(cl) - static_cast<int64_t>(global_state_.last_global_cl);
                if (g_diff != 0) {
                    if (g_diff >= -63 && g_diff <= 63) {
                        const int8_t gd = static_cast<int8_t>(g_diff);
                        const uint16_t old_gsig = static_cast<uint16_t>(global_state_.global_sig & 0x0FFFu);
                        if (global_state_.last_global_delta != 0) {
                            train_global(old_gsig, gd);
                            const uint16_t o1_gsig = encode_delta(global_state_.last_global_delta);
                            if (old_gsig != o1_gsig) {
                                train_global(o1_gsig, gd);
                            }
                        }
                        global_state_.global_sig = advance_sig(old_gsig, gd);
                        global_state_.last_global_delta = gd;
                    } else {
                        global_state_.global_sig = 0;
                        global_state_.last_global_delta = 0;
                    }
                    global_state_.last_global_cl = cl;
                }
            } else {
                global_state_.last_global_cl = cl;
            }
        }
    }

    void propose(const AccessEvent& ev, uint8_t spec_id, ProposalList& out) const {
        const uint64_t cl = ev.cl_addr;
        const uint64_t sp = cl >> 8;
        const PageSigEntry* pe = find_superpage(sp);

        // Avoid redundant proposals on repeated hits to the same cache line
        if (pe && pe->is_dup() && ev.cache_hit && !ev.useful_prefetch) {
            return;
        }

        // 3-tier DRAM bandwidth adaptation: aggressive lookahead under low BW,
        // strict confidence pruning under constrained/LimitBW utilization.
        int max_steps = 4;
        double conf_floor = 0.30;
        double cross_page_floor = 0.50;
        double fill_l2_floor = 0.45;
        if (ev.dram_bw >= 6) {
            max_steps = 2;
            conf_floor = 0.55;
            cross_page_floor = 0.70;
            fill_l2_floor = 0.55;
        } else if (ev.dram_bw >= 4) {
            max_steps = 3;
            conf_floor = 0.40;
            cross_page_floor = 0.58;
            fill_l2_floor = 0.50;
        }
        const uint32_t pc_h = hash_pc(ev.ip);

        uint16_t cur_sig = pe ? pe->get_sig() : 0;
        uint8_t cur_len = pe ? pe->get_sig_len() : 0;
        uint8_t cur_last_enc = pe ? pe->get_last_delta_enc() : 0;

        uint64_t cur_cl = cl;
        double path_conf = 1.0;
        bool emitted_any = false;

        if (cur_len > 0) {
            for (int step = 0; step < max_steps; ++step) {
                int8_t best_delta = 0;
                double best_step_conf = 0.0;
                uint8_t best_total = 0;
                bool used_global = false;

                // 1. Pure SPP (multi-PC superpage delta signature)
                lookup_pure(cur_sig, best_delta, best_step_conf, best_total);

                // 2. PC-salted SPP (single-PC disambiguation)
                if (ev.ip != 0) {
                    int8_t pc_d1 = 0;
                    double pc_c1 = 0.0;
                    uint8_t pc_tot = 0;
                    lookup_pc(cur_sig, pc_h, pc_d1, pc_c1, pc_tot);
                    if (pc_d1 != 0 && pc_c1 >= best_step_conf) {
                        best_delta = pc_d1;
                        best_step_conf = pc_c1;
                        best_total = pc_tot;
                    } else if (best_delta == 0 && pc_tot > best_total) {
                        best_total = pc_tot;
                    }
                }

                // Only fall back to coarser tables when 3-delta lookup is cold (total < 4),
                // respecting negative evidence when a well-observed 3-delta context is noisy.
                const bool ctx_cold = (best_total < 4);

                // 3. VLDP order-1 fallback when full signature is cold
                if (ctx_cold && cur_len >= 2 && cur_last_enc != 0 && best_step_conf < conf_floor) {
                    int8_t o1_d1 = 0;
                    double o1_c1 = 0.0;
                    uint8_t o1_tot = 0;
                    lookup_pure(cur_last_enc, o1_d1, o1_c1, o1_tot);
                    const double disc_c1 = o1_c1 * 0.85;
                    if (o1_d1 != 0 && disc_c1 > best_step_conf) {
                        best_delta = o1_d1;
                        best_step_conf = disc_c1;
                    }
                }

                // 4. Anonymous-PC (ip == 0) global delta fallback when per-superpage context is cold
                if (ctx_cold && ev.ip == 0 && best_step_conf < conf_floor) {
                    int8_t gd = 0;
                    double gc = 0.0;
                    lookup_global(cur_sig, gd, gc);
                    if (gd != 0 && gc > best_step_conf) {
                        best_delta = gd;
                        best_step_conf = gc;
                        used_global = true;
                    }
                }

                if (best_delta == 0) break;
                path_conf *= best_step_conf;
                if (path_conf < conf_floor) break;

                const int64_t next_cl_s = static_cast<int64_t>(cur_cl) + static_cast<int64_t>(best_delta);
                if (next_cl_s <= 0) break;
                const uint64_t target_cl = static_cast<uint64_t>(next_cl_s);
                if (target_cl == cl) break;

                const int64_t target_page = static_cast<int64_t>(target_cl >> 6);
                const int64_t cur_page = static_cast<int64_t>(cur_cl >> 6);
                const int64_t trig_page = static_cast<int64_t>(ev.page);
                const bool crosses_page = (target_page != trig_page);
                const bool adj_page =
                    (target_page >= cur_page - 1 && target_page <= cur_page + 1) &&
                    (target_page >= trig_page - 1 && target_page <= trig_page + 1);

                if (crosses_page && (!adj_page || path_conf < cross_page_floor)) {
                    break;
                }

                const uint8_t bucket = select_bucket(step, crosses_page, path_conf, used_global);
                const bool fill_l2 = (path_conf >= fill_l2_floor);
                const uint8_t prio = compute_priority(path_conf, step, used_global);
                out.push(target_cl, spec_id, bucket, fill_l2, prio);
                emitted_any = true;

                cur_sig = advance_sig(cur_sig, best_delta);
                cur_last_enc = encode_delta(best_delta);
                cur_len = (cur_len < 3) ? static_cast<uint8_t>(cur_len + 1) : 3u;
                cur_cl = target_cl;
            }
        }

        // 5. Pure global-delta fallback for ip == 0 on cold superpages
        if (ev.ip == 0 && !emitted_any && global_state_.last_global_delta != 0 &&
            global_state_.last_global_cl == cl) {
            uint16_t gsig = static_cast<uint16_t>(global_state_.global_sig & 0x0FFFu);
            uint64_t gcl = cl;
            double gconf = 1.0;

            for (int step = 0; step < max_steps; ++step) {
                int8_t gd = 0;
                double gc = 0.0;
                lookup_global(gsig, gd, gc);
                if (gd == 0) break;
                gconf *= gc;
                if (gconf < conf_floor) break;

                const int64_t next_cl_s = static_cast<int64_t>(gcl) + static_cast<int64_t>(gd);
                if (next_cl_s <= 0) break;
                const uint64_t target_cl = static_cast<uint64_t>(next_cl_s);
                if (target_cl == cl) break;

                const int64_t target_page = static_cast<int64_t>(target_cl >> 6);
                const int64_t cur_page = static_cast<int64_t>(gcl >> 6);
                const int64_t trig_page = static_cast<int64_t>(ev.page);
                const bool crosses_page = (target_page != trig_page);
                const bool adj_page =
                    (target_page >= cur_page - 1 && target_page <= cur_page + 1) &&
                    (target_page >= trig_page - 1 && target_page <= trig_page + 1);
                if (crosses_page && (!adj_page || gconf < cross_page_floor)) {
                    break;
                }

                const uint8_t bucket = crosses_page ? 7u : 6u;
                const bool fill_l2 = (gconf >= fill_l2_floor);
                const uint8_t prio = compute_priority(gconf, step, true);
                out.push(target_cl, spec_id, bucket, fill_l2, prio);

                gsig = advance_sig(gsig, gd);
                gcl = target_cl;
            }
        }
    }

private:
    static uint8_t encode_delta(int32_t d) {
        if (d > 0) return static_cast<uint8_t>((d << 1) & 0x7E);
        return static_cast<uint8_t>((((-d) << 1) | 1) & 0x7F);
    }

    static uint16_t advance_sig(uint16_t sig, int32_t d) {
        const uint32_t s = static_cast<uint32_t>(sig);
        const uint32_t e = static_cast<uint32_t>(encode_delta(d));
        return static_cast<uint16_t>(((s << 4) ^ e) & 0x0FFFu);
    }

    static uint32_t hash_pc(uint64_t ip) {
        if (ip == 0) return 0;
        uint64_t x = ip ^ (ip >> 2);
        x ^= x >> 17;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 31;
        return static_cast<uint32_t>(x);
    }

    static uint8_t make_pc_fp(uint64_t ip, uint32_t h) {
        if (ip == 0) return 0;
        const uint8_t fp = static_cast<uint8_t>((h >> 24) & 0x0Fu);
        return (fp == 0) ? 1u : fp;
    }

    static double smoothed_conf(uint8_t conf, uint8_t total) {
        if (conf == 0 || total == 0) return 0.0;
        return static_cast<double>(conf) / (static_cast<double>(total) + 1.5);
    }

    static uint8_t select_bucket(int step, bool crosses_page, double path_conf, bool used_global) {
        if (used_global) return crosses_page ? 7u : 6u;
        if (crosses_page) return (path_conf >= 0.65) ? 4u : 5u;
        if (step == 0) return (path_conf >= 0.65) ? 0u : 1u;
        return (path_conf >= 0.55) ? 2u : 3u;
    }

    static uint8_t compute_priority(double path_conf, int step, bool used_global) {
        const double base = used_global ? 100.0 : 112.0;
        const double scale = used_global ? 75.0 : 88.0;
        const int raw = static_cast<int>(base + path_conf * scale) - step * 12;
        return static_cast<uint8_t>(std::clamp(raw, 60, 210));
    }

    const PageSigEntry* find_superpage(uint64_t sp) const {
        const size_t set_idx = static_cast<size_t>(sp & (PAGE_SETS - 1));
        const uint32_t sp_tag = static_cast<uint32_t>((sp >> 8) & 0x01FFFFFFu);
        const auto& set = page_sig_table_[set_idx];
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (set[w].is_valid() && set[w].get_tag() == sp_tag) {
                return &set[w];
            }
        }
        return nullptr;
    }

    static size_t pick_victim(const std::array<PageSigEntry, PAGE_WAYS>& set) {
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (!set[w].is_valid()) return w;
        }
        size_t vic = 0;
        for (size_t w = 1; w < PAGE_WAYS; ++w) {
            if (set[w].get_lru() > set[vic].get_lru()) vic = w;
        }
        return vic;
    }

    static void touch_lru(std::array<PageSigEntry, PAGE_WAYS>& set, size_t hit_way) {
        const uint8_t old_lru = set[hit_way].get_lru();
        for (size_t w = 0; w < PAGE_WAYS; ++w) {
            if (w == hit_way) {
                set[w].set_lru(0);
            } else {
                const uint8_t cur = set[w].get_lru();
                if (cur < old_lru) {
                    set[w].set_lru(static_cast<uint8_t>(cur + 1));
                }
            }
        }
    }

    static void update_pattern_entry(PatternEntry& e, uint16_t tag, int8_t delta) {
        if (e.total == 0) {
            e.tag = tag;
            e.delta1 = delta;
            e.delta2 = 0;
            e.conf1 = 1;
            e.conf2 = 0;
            e.total = 1;
            e.age = 0;
            return;
        }

        if (e.tag != tag) {
            const uint8_t resist = (e.conf1 >= 8) ? 4u : ((e.conf1 >= 4) ? 2u : 1u);
            if (e.age >= resist) {
                e.tag = tag;
                e.delta1 = delta;
                e.delta2 = 0;
                e.conf1 = 1;
                e.conf2 = 0;
                e.total = 1;
                e.age = 0;
            } else {
                ++e.age;
            }
            return;
        }

        // Tag match
        e.age = 0;
        if (e.total >= 31) {
            e.conf1 = static_cast<uint8_t>(e.conf1 >> 1);
            e.conf2 = static_cast<uint8_t>(e.conf2 >> 1);
            e.total = static_cast<uint8_t>(e.total >> 1);
            if (e.total < e.conf1 + e.conf2) {
                e.total = static_cast<uint8_t>(e.conf1 + e.conf2);
            }
        }
        ++e.total;

        if (delta == e.delta1) {
            if (e.conf1 < 31) ++e.conf1;
        } else if (delta == e.delta2) {
            if (e.conf2 < 31) ++e.conf2;
            if (e.conf2 > e.conf1) {
                std::swap(e.delta1, e.delta2);
                std::swap(e.conf1, e.conf2);
            }
        } else if (e.delta1 == 0) {
            e.delta1 = delta;
            e.conf1 = 1;
        } else if (e.delta2 == 0) {
            e.delta2 = delta;
            e.conf2 = 1;
        } else if (e.conf2 <= 1) {
            e.delta2 = delta;
            e.conf2 = 1;
        } else {
            --e.conf2;
        }
    }

    void train_pure(uint16_t sig, int8_t delta) {
        const size_t idx = static_cast<size_t>(sig & (PURE_PATTERN_ENTRIES - 1));
        update_pattern_entry(pattern_table_[idx], sig, delta);
    }

    void train_pc(uint16_t sig, uint32_t pc_h, int8_t delta) {
        const size_t idx = PURE_PATTERN_ENTRIES +
                           static_cast<size_t>((sig ^ pc_h) & (PC_PATTERN_ENTRIES - 1));
        const uint16_t tag = static_cast<uint16_t>(((pc_h >> 11) ^ (static_cast<uint32_t>(sig) << 4)) & 0xFFFFu);
        update_pattern_entry(pattern_table_[idx], tag, delta);
    }

    void lookup_pure(uint16_t sig, int8_t& d1, double& c1, uint8_t& tot) const {
        const size_t idx = static_cast<size_t>(sig & (PURE_PATTERN_ENTRIES - 1));
        const auto& e = pattern_table_[idx];
        if (e.total > 0 && e.tag == sig) {
            tot = e.total;
            if (e.delta1 != 0 && e.conf1 >= 2) {
                d1 = e.delta1;
                c1 = smoothed_conf(e.conf1, e.total);
            }
        }
    }

    void lookup_pc(uint16_t sig, uint32_t pc_h, int8_t& d1, double& c1, uint8_t& tot) const {
        const size_t idx = PURE_PATTERN_ENTRIES +
                           static_cast<size_t>((sig ^ pc_h) & (PC_PATTERN_ENTRIES - 1));
        const uint16_t tag = static_cast<uint16_t>(((pc_h >> 11) ^ (static_cast<uint32_t>(sig) << 4)) & 0xFFFFu);
        const auto& e = pattern_table_[idx];
        if (e.total > 0 && e.tag == tag) {
            tot = e.total;
            if (e.delta1 != 0 && e.conf1 >= 2) {
                d1 = e.delta1;
                c1 = smoothed_conf(e.conf1, e.total);
            }
        }
    }

    void train_global(uint16_t sig, int8_t delta) {
        const size_t idx = static_cast<size_t>(sig & (GLOBAL_ENTRIES - 1));
        const uint8_t sig_tag = static_cast<uint8_t>((sig >> 9) & 0x07u);
        auto& g = global_delta_table_[idx];

        const bool is_valid = (g.valid & 1u) != 0;
        const uint8_t stored_tag = static_cast<uint8_t>((g.valid >> 1) & 0x07u);
        if (!is_valid || stored_tag != sig_tag) {
            g.pred_delta = delta;
            g.conf = 1;
            g.total = 1;
            g.valid = static_cast<uint8_t>(1u | (static_cast<uint32_t>(sig_tag) << 1));
            return;
        }

        if (g.total >= 31) {
            g.conf = static_cast<uint8_t>(g.conf >> 1);
            g.total = static_cast<uint8_t>(g.total >> 1);
            if (g.total < g.conf) g.total = g.conf;
        }
        ++g.total;

        if (delta == g.pred_delta) {
            if (g.conf < 31) ++g.conf;
        } else if (g.conf > 1) {
            --g.conf;
        } else {
            g.pred_delta = delta;
            g.conf = 1;
            g.total = std::min<uint8_t>(g.total, 4);
        }
    }

    void lookup_global(uint16_t sig, int8_t& d, double& c) const {
        const size_t idx = static_cast<size_t>(sig & (GLOBAL_ENTRIES - 1));
        const uint8_t sig_tag = static_cast<uint8_t>((sig >> 9) & 0x07u);
        const auto& g = global_delta_table_[idx];
        if ((g.valid & 1u) != 0 && ((g.valid >> 1) & 0x07u) == sig_tag &&
            g.pred_delta != 0 && g.conf >= 2 && g.total >= 2) {
            d = g.pred_delta;
            c = smoothed_conf(g.conf, g.total);
        }
    }

    std::array<std::array<PageSigEntry, PAGE_WAYS>, PAGE_SETS> page_sig_table_{};
    std::array<PatternEntry, PATTERN_ENTRIES> pattern_table_{};
    std::array<GlobalDeltaEntry, GLOBAL_ENTRIES> global_delta_table_{};
    LastGlobalState global_state_{};
};

static_assert(sizeof(DeltaSigSpecialist) == DeltaSigSpecialist::STORAGE_BYTES,
              "DeltaSigSpecialist size must match exact STORAGE_BYTES");

}  // namespace agent_l2c_ns
