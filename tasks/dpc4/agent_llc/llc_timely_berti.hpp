#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "access_type.h"
#include "address.h"

namespace agent_llc_ns {

// DRAM-Latency-Calibrated Timely PC Local-Delta Prefetcher (LLC-Berti).
// Purely intra-4KB-page (physical-address safe), 4C multi-core clean (zero mutable
// static/global state), fixed-size std::array tables, zero heap allocations, O(1) hot path.
class LlcTimelyBerti {
public:
    static constexpr size_t kImtSets = 64;
    static constexpr size_t kImtWays = 4;
    static constexpr size_t kHtSets = 128;
    static constexpr size_t kHtWays = 4;
    static constexpr size_t kDtSets = 256;
    static constexpr size_t kDtWays = 4;
    static constexpr size_t kDtSlots = 10;
    static constexpr size_t kIp0Entries = 64;
    static constexpr size_t kRpvfSets = 256;
    static constexpr size_t kRpvfWays = 4;

    struct ImtEntry {
        uint32_t cl_tag;     // 4 B: static_cast<uint32_t>(cl_addr >> 6)
        uint32_t miss_cycle; // 4 B: low 32 bits of cycle_ at demand miss
        uint16_t pc_sig;     // 2 B: folded 16-bit PC hash (0 if ip == 0)
        uint8_t  meta;       // 1 B: bits[1:0]=lru, bit[2]=valid, bit[3]=ip_nonzero
        uint8_t  pad;        // 1 B
    };
    static_assert(sizeof(ImtEntry) == 12, "ImtEntry must be exactly 12 bytes");

    struct HtEntry {
        std::array<uint32_t, 8> page_off; // 32 B: bits[31:6]=page&0x03FFFFFF, bits[5:0]=offset
        std::array<uint16_t, 8> ts16;     // 16 B: static_cast<uint16_t>(cycle_ >> 2)
        uint16_t pc_tag;                  // 2 B
        uint8_t  head_cnt;                // 1 B: bits[2:0]=head (0..7), bits[6:3]=cnt (0..8), bit[7]=valid
        uint8_t  lru;                     // 1 B: bits[1:0]=4-way LRU
    };
    static_assert(sizeof(HtEntry) == 52, "HtEntry must be exactly 52 bytes");

    struct DtEntry {
        uint16_t pc_tag;                     // 2 B
        uint8_t  total_fills;                // 1 B: saturating demand fill count (halves when >= 32)
        uint8_t  meta;                       // 1 B: bits[1:0]=4-way LRU, bit[2]=valid
        std::array<int8_t, kDtSlots>  delta; // 10 B: signed intra-page delta in [-63, +63], 0=empty
        std::array<uint8_t, kDtSlots> conf;  // 10 B: timely match count (0..total_fills)
    };
    static_assert(sizeof(DtEntry) == 24, "DtEntry must be exactly 24 bytes");

    struct Ip0Entry {
        uint32_t page_tag; // 4 B: static_cast<uint32_t>(page >> 6)
        uint8_t  last_off; // 1 B
        int8_t   last_d;   // 1 B
        uint8_t  conf;     // 1 B: 0..7
        uint8_t  valid;    // 1 B
    };
    static_assert(sizeof(Ip0Entry) == 8, "Ip0Entry must be exactly 8 bytes");

    LlcTimelyBerti() { initialize(); }

    void initialize() noexcept {
        imt_ = {};
        ht_ = {};
        dt_ = {};
        ip0_ft_ = {};
        rpvf_ = {};

        // Initialize 4-way LRU ranks to distinct permutations {0, 1, 2, 3}
        for (auto& set : imt_) {
            for (uint8_t w = 0; w < kImtWays; ++w) {
                set[w].meta = w;
            }
        }
        for (auto& set : ht_) {
            for (uint8_t w = 0; w < kHtWays; ++w) {
                set[w].lru = w;
            }
        }
        for (auto& set : dt_) {
            for (uint8_t w = 0; w < kDtWays; ++w) {
                set[w].meta = w;
            }
        }
        for (auto& set : rpvf_) {
            for (uint8_t w = 0; w < kRpvfWays; ++w) {
                set[w] = static_cast<uint32_t>(w) << 1;
            }
        }

        epoch_issued_ = 0;
        epoch_useful_ = 0;
        ema_fill_lat_ = 200;
    }

    template <typename CacheT>
    void on_operate(CacheT* intern, uint64_t addr, uint64_t ip, uint8_t cache_hit,
                    bool useful_prefetch, access_type type, uint8_t bw, uint64_t cycle) {
        if (type != access_type::LOAD && type != access_type::RFO) {
            return;
        }

        const uint64_t cl_addr = addr >> 6;
        const uint64_t page = cl_addr >> 6;
        const uint8_t offset = static_cast<uint8_t>(cl_addr & 63u);

        // Closed-loop RPVF accuracy verification
        rpvf_on_hit(cl_addr);

        const bool trigger = (cache_hit == 0u) || useful_prefetch;

        // Graceful fallback for ip == 0 without polluting PC 0 in HT/DT
        if (ip == 0u) {
            if (trigger) {
                handle_ip0(intern, page, offset, bw);
            }
            return;
        }

        const uint16_t pc_sig = fold_pc(ip);

        // 1. Record in-flight demand miss in IMT for exact fill-latency calibration
        if (cache_hit == 0u) {
            imt_record(cl_addr, static_cast<uint32_t>(cycle), pc_sig);
        }

        // 2. Record multi-page demand history in HT on demand miss or useful prefetch
        if (!trigger) {
            return;
        }
        ht_record(pc_sig, page, offset, static_cast<uint16_t>(cycle >> 2));

        // 3. Emit bandwidth- & accuracy-gated timely local-delta prefetches
        if (bw >= 11u) {
            return;
        }

        DtEntry* dt_entry = dt_lookup(pc_sig);
        if (dt_entry == nullptr || dt_entry->total_fills < 4u) {
            return;
        }

        const uint32_t acc = current_accuracy();

        uint32_t min_cov = 45u;
        uint8_t max_deg = 4u;
        if (bw <= 6u) {
            if (acc >= 75u && bw <= 4u) {
                min_cov = 35u;
                max_deg = 6u;
            } else {
                min_cov = 45u;
                max_deg = 4u;
            }
        } else if (bw <= 8u) {
            min_cov = 65u;
            max_deg = 2u;
        } else {
            min_cov = 80u;
            max_deg = 1u;
        }

        // Closed-loop precision throttle
        if (acc < 35u) {
            if (bw >= 7u) {
                return;
            }
            min_cov = 85u;
            max_deg = 1u;
        } else if (acc < 55u) {
            min_cov += 15u;
            if (max_deg > 2u) {
                max_deg = 2u;
            }
        }

        // Collect qualifying deltas and sort by descending conf, tie-break smaller |delta|
        std::array<uint8_t, kDtSlots> cand_idx{};
        uint8_t n_cand = 0;
        const uint32_t thresh = min_cov * static_cast<uint32_t>(dt_entry->total_fills);
        for (size_t i = 0; i < kDtSlots; ++i) {
            if (dt_entry->delta[i] != 0 &&
                100u * static_cast<uint32_t>(dt_entry->conf[i]) >= thresh) {
                cand_idx[n_cand++] = static_cast<uint8_t>(i);
            }
        }
        if (n_cand == 0u) {
            return;
        }

        // Insertion sort on <= 10 elements (zero heap, O(1))
        for (uint8_t i = 1; i < n_cand; ++i) {
            const uint8_t key = cand_idx[i];
            const uint8_t key_conf = dt_entry->conf[key];
            const int key_abs = abs_i8(dt_entry->delta[key]);
            uint8_t j = i;
            while (j > 0u) {
                const uint8_t prev = cand_idx[j - 1u];
                const uint8_t prev_conf = dt_entry->conf[prev];
                const int prev_abs = abs_i8(dt_entry->delta[prev]);
                if (prev_conf > key_conf || (prev_conf == key_conf && prev_abs <= key_abs)) {
                    break;
                }
                cand_idx[j] = prev;
                --j;
            }
            cand_idx[j] = key;
        }

        const auto pq_occ = intern->get_pq_occupancy();
        const auto pq_sz = intern->get_pq_size();
        if (pq_sz.empty() || pq_occ.empty()) {
            return;
        }
        const std::size_t reserve = (bw >= 7u) ? 2u : 0u;
        std::size_t cur_pq_occ = pq_occ.back();
        const std::size_t pq_cap = pq_sz.back();

        uint8_t issued = 0;
        for (uint8_t k = 0; k < n_cand && issued < max_deg; ++k) {
            if (cur_pq_occ + reserve >= pq_cap) {
                break;
            }
            const int8_t d = dt_entry->delta[cand_idx[k]];
            const int pf_off = static_cast<int>(offset) + static_cast<int>(d);
            if (pf_off < 0 || pf_off >= 64 || pf_off == static_cast<int>(offset)) {
                continue;
            }
            const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
            if ((pf_cl >> 6) != page) {
                continue;
            }
            if (rpvf_contains(pf_cl)) {
                continue;
            }
            if (intern->prefetch_line(champsim::address{pf_cl << 6}, true, 0)) {
                ++cur_pq_occ;
                rpvf_insert(pf_cl);
                record_issue();
                ++issued;
            }
        }
    }

    void on_fill(uint64_t addr, uint8_t prefetch, uint64_t cycle) noexcept {
        if (prefetch != 0u) {
            return;
        }

        const uint64_t cl_addr = addr >> 6;
        const uint32_t imt_set = static_cast<uint32_t>(cl_addr & (kImtSets - 1u));
        const uint32_t cl_tag = static_cast<uint32_t>(cl_addr >> 6);

        uint32_t miss_cycle = 0;
        uint16_t pc_sig = 0;
        bool found = false;
        auto& set = imt_[imt_set];
        for (uint8_t w = 0; w < kImtWays; ++w) {
            if ((set[w].meta & 0x04u) != 0u && set[w].cl_tag == cl_tag) {
                const bool ip_nonzero = (set[w].meta & 0x08u) != 0u;
                miss_cycle = set[w].miss_cycle;
                pc_sig = set[w].pc_sig;
                set[w].meta &= static_cast<uint8_t>(~0x04u); // clear valid
                found = ip_nonzero && (pc_sig != 0u);
                break;
            }
        }
        if (!found) {
            return;
        }

        const uint32_t raw_lat = static_cast<uint32_t>(cycle) - miss_cycle;
        const uint32_t lat = std::clamp<uint32_t>(raw_lat, 16u, 4096u);
        ema_fill_lat_ = (ema_fill_lat_ * 7u + lat) >> 3;

        const HtEntry* ht_entry = ht_find_const(pc_sig);
        if (ht_entry == nullptr) {
            return;
        }

        const uint32_t curr_page26 = static_cast<uint32_t>(cl_addr >> 6) & 0x03FFFFFFu;
        const int curr_off = static_cast<int>(cl_addr & 63u);
        const uint16_t t_curr16 = static_cast<uint16_t>(miss_cycle >> 2);
        const uint16_t lat16 = std::max<uint16_t>(1u, static_cast<uint16_t>(lat >> 2));
        const uint16_t min_timely_age16 = static_cast<uint16_t>(lat16 >> 2);

        std::array<int8_t, 8> timely_deltas{};
        uint8_t n_timely = 0;
        int8_t fallback_delta = 0;
        uint16_t max_age16 = 0;

        const uint8_t head = ht_entry->head_cnt & 0x07u;
        const uint8_t cnt = (ht_entry->head_cnt >> 3) & 0x0Fu;
        const uint8_t n_samples = (cnt <= 8u) ? cnt : 8u;
        for (uint8_t k = 0; k < n_samples; ++k) {
            const uint8_t idx = static_cast<uint8_t>((head + 8u - n_samples + k) & 7u);
            const uint32_t sample_po = ht_entry->page_off[idx];
            if ((sample_po >> 6) != curr_page26) {
                continue;
            }
            const int prev_off = static_cast<int>(sample_po & 63u);
            if (prev_off == curr_off) {
                continue;
            }
            const uint16_t age16 = static_cast<uint16_t>(t_curr16 - ht_entry->ts16[idx]);
            if (age16 == 0u || age16 >= 32768u) {
                continue;
            }
            const int8_t d = static_cast<int8_t>(curr_off - prev_off);
            if (age16 >= min_timely_age16) {
                bool dup = false;
                for (uint8_t j = 0; j < n_timely; ++j) {
                    if (timely_deltas[j] == d) {
                        dup = true;
                        break;
                    }
                }
                if (!dup && n_timely < 8u) {
                    timely_deltas[n_timely++] = d;
                }
            }
            if (age16 > max_age16) {
                max_age16 = age16;
                fallback_delta = d;
            }
        }

        if (n_timely == 0u && max_age16 > 0u && fallback_delta != 0) {
            timely_deltas[n_timely++] = fallback_delta;
        }
        if (n_timely == 0u) {
            return;
        }

        DtEntry& dt_entry = dt_get_or_alloc(pc_sig);
        if (dt_entry.total_fills >= 32u) {
            dt_entry.total_fills >>= 1;
            for (size_t i = 0; i < kDtSlots; ++i) {
                dt_entry.conf[i] >>= 1;
                if (dt_entry.conf[i] == 0u) {
                    dt_entry.delta[i] = 0;
                }
            }
        }
        ++dt_entry.total_fills;

        for (uint8_t k = 0; k < n_timely; ++k) {
            const int8_t d = timely_deltas[k];
            if (d == 0) {
                continue;
            }
            size_t match_idx = kDtSlots;
            size_t empty_idx = kDtSlots;
            size_t min_idx = 0;
            uint8_t min_conf = 255u;
            for (size_t i = 0; i < kDtSlots; ++i) {
                if (dt_entry.delta[i] == d) {
                    match_idx = i;
                    break;
                }
                if (dt_entry.delta[i] == 0 && empty_idx == kDtSlots) {
                    empty_idx = i;
                }
                if (dt_entry.conf[i] < min_conf) {
                    min_conf = dt_entry.conf[i];
                    min_idx = i;
                }
            }
            if (match_idx < kDtSlots) {
                if (dt_entry.conf[match_idx] < dt_entry.total_fills) {
                    ++dt_entry.conf[match_idx];
                }
            } else if (empty_idx < kDtSlots) {
                dt_entry.delta[empty_idx] = d;
                dt_entry.conf[empty_idx] = 1u;
            } else if (min_conf <= 1u) {
                dt_entry.delta[min_idx] = d;
                dt_entry.conf[min_idx] = 1u;
            }
        }
    }

private:
    static inline int abs_i8(int8_t v) noexcept { return (v < 0) ? -static_cast<int>(v) : static_cast<int>(v); }

    static inline uint16_t fold_pc(uint64_t ip) noexcept {
        uint64_t x = ip;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        const uint16_t sig = static_cast<uint16_t>(x ^ (x >> 16));
        return (sig == 0u) ? 1u : sig;
    }

    inline uint32_t current_accuracy() const noexcept {
        if (epoch_issued_ < 64u) {
            return 75u;
        }
        const uint32_t acc = (100u * epoch_useful_) / epoch_issued_;
        return (acc <= 100u) ? acc : 100u;
    }

    inline void record_issue() noexcept {
        ++epoch_issued_;
        if (epoch_issued_ >= 1024u) {
            epoch_issued_ >>= 1;
            epoch_useful_ >>= 1;
        }
    }

    // --- IMT helpers ---
    static inline void imt_touch_lru(std::array<ImtEntry, kImtWays>& set, uint8_t way) noexcept {
        const uint8_t old_lru = set[way].meta & 0x03u;
        for (uint8_t w = 0; w < kImtWays; ++w) {
            const uint8_t cur = set[w].meta & 0x03u;
            if (w == way) {
                set[w].meta = static_cast<uint8_t>(set[w].meta & ~0x03u);
            } else if (cur < old_lru) {
                set[w].meta = static_cast<uint8_t>((set[w].meta & ~0x03u) | (cur + 1u));
            }
        }
    }

    void imt_record(uint64_t cl_addr, uint32_t miss_cycle, uint16_t pc_sig) noexcept {
        auto& set = imt_[cl_addr & (kImtSets - 1u)];
        const uint32_t cl_tag = static_cast<uint32_t>(cl_addr >> 6);
        uint8_t victim = 0;
        uint8_t max_lru = 0;
        bool found_invalid = false;

        for (uint8_t w = 0; w < kImtWays; ++w) {
            const bool valid = (set[w].meta & 0x04u) != 0u;
            if (valid && set[w].cl_tag == cl_tag) {
                if (static_cast<uint32_t>(miss_cycle - set[w].miss_cycle) >= 4096u) {
                    set[w].miss_cycle = miss_cycle;
                    set[w].pc_sig = pc_sig;
                    set[w].meta = static_cast<uint8_t>((set[w].meta & 0x03u) | 0x0Cu);
                }
                imt_touch_lru(set, w);
                return;
            }
            if (!valid && !found_invalid) {
                victim = w;
                found_invalid = true;
            } else if (!found_invalid) {
                const uint8_t lru = set[w].meta & 0x03u;
                if (lru >= max_lru) {
                    max_lru = lru;
                    victim = w;
                }
            }
        }

        set[victim].cl_tag = cl_tag;
        set[victim].miss_cycle = miss_cycle;
        set[victim].pc_sig = pc_sig;
        set[victim].meta = static_cast<uint8_t>((set[victim].meta & 0x03u) | 0x0Cu);
        imt_touch_lru(set, victim);
    }

    // --- HT helpers ---
    static inline void ht_touch_lru(std::array<HtEntry, kHtWays>& set, uint8_t way) noexcept {
        const uint8_t old_lru = set[way].lru & 0x03u;
        for (uint8_t w = 0; w < kHtWays; ++w) {
            const uint8_t cur = set[w].lru & 0x03u;
            if (w == way) {
                set[w].lru = 0u;
            } else if (cur < old_lru) {
                set[w].lru = static_cast<uint8_t>(cur + 1u);
            }
        }
    }

    void ht_record(uint16_t pc_sig, uint64_t page, uint8_t offset, uint16_t ts16) noexcept {
        auto& set = ht_[pc_sig & (kHtSets - 1u)];
        uint8_t target = 0;
        uint8_t max_lru = 0;
        bool hit = false;
        bool found_invalid = false;

        for (uint8_t w = 0; w < kHtWays; ++w) {
            const bool valid = (set[w].head_cnt & 0x80u) != 0u;
            if (valid && set[w].pc_tag == pc_sig) {
                target = w;
                hit = true;
                break;
            }
            if (!valid && !found_invalid) {
                target = w;
                found_invalid = true;
            } else if (!found_invalid) {
                const uint8_t lru = set[w].lru & 0x03u;
                if (lru >= max_lru) {
                    max_lru = lru;
                    target = w;
                }
            }
        }

        auto& e = set[target];
        if (!hit) {
            e.pc_tag = pc_sig;
            e.head_cnt = 0x80u;
        }
        ht_touch_lru(set, target);

        const uint32_t po = ((static_cast<uint32_t>(page) & 0x03FFFFFFu) << 6) | static_cast<uint32_t>(offset);
        uint8_t head = e.head_cnt & 0x07u;
        uint8_t cnt = (e.head_cnt >> 3) & 0x0Fu;
        if (cnt > 0u && e.page_off[(head + 7u) & 7u] == po) {
            return;
        }
        e.page_off[head] = po;
        e.ts16[head] = ts16;
        head = static_cast<uint8_t>((head + 1u) & 7u);
        if (cnt < 8u) {
            ++cnt;
        }
        e.head_cnt = static_cast<uint8_t>(0x80u | (static_cast<uint32_t>(cnt) << 3) | static_cast<uint32_t>(head));
    }

    const HtEntry* ht_find_const(uint16_t pc_sig) const noexcept {
        const auto& set = ht_[pc_sig & (kHtSets - 1u)];
        for (uint8_t w = 0; w < kHtWays; ++w) {
            if ((set[w].head_cnt & 0x80u) != 0u && set[w].pc_tag == pc_sig) {
                return &set[w];
            }
        }
        return nullptr;
    }

    // --- DT helpers ---
    static inline void dt_touch_lru(std::array<DtEntry, kDtWays>& set, uint8_t way) noexcept {
        const uint8_t old_lru = set[way].meta & 0x03u;
        for (uint8_t w = 0; w < kDtWays; ++w) {
            const uint8_t cur = set[w].meta & 0x03u;
            if (w == way) {
                set[w].meta = static_cast<uint8_t>(set[w].meta & ~0x03u);
            } else if (cur < old_lru) {
                set[w].meta = static_cast<uint8_t>((set[w].meta & ~0x03u) | (cur + 1u));
            }
        }
    }

    DtEntry* dt_lookup(uint16_t pc_sig) noexcept {
        auto& set = dt_[pc_sig & (kDtSets - 1u)];
        for (uint8_t w = 0; w < kDtWays; ++w) {
            if ((set[w].meta & 0x04u) != 0u && set[w].pc_tag == pc_sig) {
                dt_touch_lru(set, w);
                return &set[w];
            }
        }
        return nullptr;
    }

    DtEntry& dt_get_or_alloc(uint16_t pc_sig) noexcept {
        auto& set = dt_[pc_sig & (kDtSets - 1u)];
        uint8_t victim = 0;
        uint8_t max_lru = 0;
        bool found_invalid = false;

        for (uint8_t w = 0; w < kDtWays; ++w) {
            const bool valid = (set[w].meta & 0x04u) != 0u;
            if (valid && set[w].pc_tag == pc_sig) {
                dt_touch_lru(set, w);
                return set[w];
            }
            if (!valid && !found_invalid) {
                victim = w;
                found_invalid = true;
            } else if (!found_invalid) {
                const uint8_t lru = set[w].meta & 0x03u;
                if (lru >= max_lru) {
                    max_lru = lru;
                    victim = w;
                }
            }
        }

        auto& e = set[victim];
        e.pc_tag = pc_sig;
        e.total_fills = 0u;
        e.meta = static_cast<uint8_t>((e.meta & 0x03u) | 0x04u);
        e.delta.fill(0);
        e.conf.fill(0u);
        dt_touch_lru(set, victim);
        return e;
    }

    // --- IP==0 conservative fallback ---
    template <typename CacheT>
    void handle_ip0(CacheT* intern, uint64_t page, uint8_t offset, uint8_t bw) {
        auto& e = ip0_ft_[page & (kIp0Entries - 1u)];
        const uint32_t ptag = static_cast<uint32_t>(page >> 6);
        if (e.valid != 0u && e.page_tag == ptag) {
            const int d = static_cast<int>(offset) - static_cast<int>(e.last_off);
            if (d != 0 && d >= -63 && d <= 63) {
                if (d == static_cast<int>(e.last_d)) {
                    if (e.conf < 7u) {
                        ++e.conf;
                    }
                } else {
                    e.last_d = static_cast<int8_t>(d);
                    e.conf = 1u;
                }
                e.last_off = offset;

                const uint32_t acc = current_accuracy();
                if (bw <= 6u && e.conf >= 2u && acc >= 55u) {
                    const int pf_off = static_cast<int>(offset) + d;
                    if (pf_off >= 0 && pf_off < 64 && pf_off != static_cast<int>(offset)) {
                        const uint64_t pf_cl = (page << 6) | static_cast<uint64_t>(pf_off);
                        if ((pf_cl >> 6) == page && !rpvf_contains(pf_cl)) {
                            const auto pq_occ = intern->get_pq_occupancy();
                            const auto pq_sz = intern->get_pq_size();
                            if (!pq_sz.empty() && !pq_occ.empty() && pq_occ.back() < pq_sz.back()) {
                                if (intern->prefetch_line(champsim::address{pf_cl << 6}, true, 0)) {
                                    rpvf_insert(pf_cl);
                                    record_issue();
                                }
                            }
                        }
                    }
                }
            }
        } else {
            e.page_tag = ptag;
            e.last_off = offset;
            e.last_d = 0;
            e.conf = 0u;
            e.valid = 1u;
        }
    }

    // --- RPVF helpers (bits[31:5]=tag27, bit[4]=valid, bit[3]=hit_counted, bits[2:1]=lru, bit[0]=spare) ---
    static inline void rpvf_touch_lru(std::array<uint32_t, kRpvfWays>& set, uint8_t way) noexcept {
        const uint8_t old_lru = static_cast<uint8_t>((set[way] >> 1) & 0x3u);
        for (uint8_t w = 0; w < kRpvfWays; ++w) {
            const uint8_t cur = static_cast<uint8_t>((set[w] >> 1) & 0x3u);
            if (w == way) {
                set[w] &= ~0x06u;
            } else if (cur < old_lru) {
                set[w] = (set[w] & ~0x06u) | (static_cast<uint32_t>(cur + 1u) << 1);
            }
        }
    }

    void rpvf_on_hit(uint64_t cl_addr) noexcept {
        auto& set = rpvf_[cl_addr & (kRpvfSets - 1u)];
        const uint32_t tag27 = static_cast<uint32_t>((cl_addr >> 8) & 0x07FFFFFFu);
        for (uint8_t w = 0; w < kRpvfWays; ++w) {
            const uint32_t e = set[w];
            if ((e & 0x10u) != 0u && (e >> 5) == tag27) {
                if ((e & 0x08u) == 0u) {
                    set[w] = e | 0x08u;
                    ++epoch_useful_;
                }
                rpvf_touch_lru(set, w);
                return;
            }
        }
    }

    bool rpvf_contains(uint64_t cl_addr) const noexcept {
        const auto& set = rpvf_[cl_addr & (kRpvfSets - 1u)];
        const uint32_t tag27 = static_cast<uint32_t>((cl_addr >> 8) & 0x07FFFFFFu);
        for (uint8_t w = 0; w < kRpvfWays; ++w) {
            const uint32_t e = set[w];
            if ((e & 0x10u) != 0u && (e >> 5) == tag27) {
                return true;
            }
        }
        return false;
    }

    void rpvf_insert(uint64_t cl_addr) noexcept {
        auto& set = rpvf_[cl_addr & (kRpvfSets - 1u)];
        const uint32_t tag27 = static_cast<uint32_t>((cl_addr >> 8) & 0x07FFFFFFu);
        uint8_t victim = 0;
        uint8_t max_lru = 0;
        bool found_invalid = false;

        for (uint8_t w = 0; w < kRpvfWays; ++w) {
            const uint32_t e = set[w];
            const bool valid = (e & 0x10u) != 0u;
            if (valid && (e >> 5) == tag27) {
                const uint32_t lru_bits = e & 0x06u;
                set[w] = (tag27 << 5) | 0x10u | lru_bits;
                rpvf_touch_lru(set, w);
                return;
            }
            if (!valid && !found_invalid) {
                victim = w;
                found_invalid = true;
            } else if (!found_invalid) {
                const uint8_t lru = static_cast<uint8_t>((e >> 1) & 0x3u);
                if (lru >= max_lru) {
                    max_lru = lru;
                    victim = w;
                }
            }
        }

        const uint32_t lru_bits = set[victim] & 0x06u;
        set[victim] = (tag27 << 5) | 0x10u | lru_bits;
        rpvf_touch_lru(set, victim);
    }

    std::array<std::array<ImtEntry, kImtWays>, kImtSets> imt_{};
    std::array<std::array<HtEntry, kHtWays>, kHtSets> ht_{};
    std::array<std::array<DtEntry, kDtWays>, kDtSets> dt_{};
    std::array<Ip0Entry, kIp0Entries> ip0_ft_{};
    std::array<std::array<uint32_t, kRpvfWays>, kRpvfSets> rpvf_{};

    uint32_t epoch_issued_ = 0;
    uint32_t epoch_useful_ = 0;
    uint32_t ema_fill_lat_ = 200;
};

static_assert(sizeof(LlcTimelyBerti) == 58892,
              "LlcTimelyBerti exact size check (57.51 KB)");
static_assert(sizeof(LlcTimelyBerti) <= 64u * 1024u,
              "LlcTimelyBerti hardware state exceeds 64 KB specialist budget!");

}  // namespace agent_llc_ns
