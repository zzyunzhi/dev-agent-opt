#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace agentopt {

// Generic proposal emitted by a read-only specialist module.
template <typename Action>
struct Proposal {
    Action action{};
    uint32_t specialist_idx = 0;
    uint32_t bucket_id = 0;
    double local_confidence = 1.0;
};

// Gradient-free empirical statistics per discrete (specialist, bucket) key.
// Tracks both exact-match precision (Jeffreys smoothed) and closed-loop reward EMA.
struct BucketStats {
    uint64_t firings = 0;
    uint64_t hits = 0;
    double reward_ema = 0.0;

    void record_outcome(bool hit, double reward = 0.0, double ema_alpha = 0.05) {
        ++firings;
        if (hit) ++hits;
        if (firings == 1) {
            reward_ema = reward;
        } else {
            reward_ema = (1.0 - ema_alpha) * reward_ema + ema_alpha * reward;
        }
    }

    // Jeffreys-smoothed empirical hit precision (zero gradient descent).
    double precision(double alpha = 0.5, double beta = 1.5) const {
        return (static_cast<double>(hits) + alpha) /
               (static_cast<double>(firings) + alpha + beta);
    }
};

// Pure additive specialist interface. Parallel coding agents on separate git branches
// can implement independent Specialist subclasses without editing core orchestration.
template <typename State, typename Action>
class Specialist {
public:
    virtual ~Specialist() = default;
    virtual std::string_view name() const = 0;
    virtual size_t storage_bytes() const = 0;
    virtual void reset() = 0;
    virtual void observe(const State& state) = 0;
    virtual void propose(const State& state, std::vector<Proposal<Action>>& out) const = 0;
};

// Additive ensemble with hard storage-budget enforcement, bitmask leave-one-out
// ablation, and gradient-free empirical bucket calibration.
template <typename State, typename Action>
class SpecialistEnsemble {
public:
    explicit SpecialistEnsemble(size_t max_storage_bytes = 0)
        : max_storage_bytes_(max_storage_bytes) {}

    bool add(std::unique_ptr<Specialist<State, Action>> spec) {
        if (!spec) return false;
        const size_t next_bytes = total_storage_bytes() + spec->storage_bytes();
        if (max_storage_bytes_ > 0 && next_bytes > max_storage_bytes_) {
            return false;
        }
        specialists_.push_back(std::move(spec));
        active_mask_ |= (uint64_t{1} << (specialists_.size() - 1));
        return true;
    }

    size_t count() const { return specialists_.size(); }

    size_t total_storage_bytes() const {
        size_t total = 0;
        for (size_t i = 0; i < specialists_.size(); ++i) {
            if (is_enabled(i)) total += specialists_[i]->storage_bytes();
        }
        return total;
    }

    size_t max_storage_bytes() const { return max_storage_bytes_; }

    void set_active_mask(uint64_t mask) { active_mask_ = mask; }
    uint64_t active_mask() const { return active_mask_; }

    bool is_enabled(size_t idx) const {
        if (idx >= 64 || idx >= specialists_.size()) return false;
        return ((active_mask_ >> idx) & uint64_t{1}) != 0;
    }

    std::string_view specialist_name(size_t idx) const {
        return specialists_.at(idx)->name();
    }

    void reset_all() {
        for (auto& s : specialists_) s->reset();
    }

    void observe_all(const State& state) {
        for (size_t i = 0; i < specialists_.size(); ++i) {
            if (is_enabled(i)) specialists_[i]->observe(state);
        }
    }

    struct ScoredProposal {
        Proposal<Action> proposal;
        double score = 0.0;
    };

    std::vector<ScoredProposal> rank_proposals(const State& state,
                                               double reward_weight = 0.25) const {
        std::vector<Proposal<Action>> raw;
        raw.reserve(32);
        for (size_t i = 0; i < specialists_.size(); ++i) {
            if (!is_enabled(i)) continue;
            const size_t before = raw.size();
            specialists_[i]->propose(state, raw);
            for (size_t k = before; k < raw.size(); ++k) {
                raw[k].specialist_idx = static_cast<uint32_t>(i);
            }
        }

        std::vector<ScoredProposal> ranked;
        ranked.reserve(raw.size());
        for (const auto& p : raw) {
            const uint64_t key = make_key(p.specialist_idx, p.bucket_id);
            double prec = 0.25;  // uninformative Jeffreys prior
            double rew = 0.0;
            if (auto it = stats_.find(key); it != stats_.end()) {
                prec = it->second.precision();
                rew = it->second.reward_ema;
            }
            const double combined = p.local_confidence * (prec + reward_weight * rew);
            ranked.push_back({p, combined});
        }

        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const ScoredProposal& a, const ScoredProposal& b) {
                             return a.score > b.score;
                         });
        return ranked;
    }

    void record_feedback(uint32_t specialist_idx, uint32_t bucket_id, bool hit,
                         double reward = 0.0) {
        stats_[make_key(specialist_idx, bucket_id)].record_outcome(hit, reward);
    }

    const BucketStats* get_stats(uint32_t specialist_idx, uint32_t bucket_id) const {
        auto it = stats_.find(make_key(specialist_idx, bucket_id));
        return it == stats_.end() ? nullptr : &it->second;
    }

private:
    static uint64_t make_key(uint32_t spec_idx, uint32_t bucket_id) {
        return (static_cast<uint64_t>(spec_idx) << 32) | static_cast<uint64_t>(bucket_id);
    }

    size_t max_storage_bytes_ = 0;
    uint64_t active_mask_ = 0;
    std::vector<std::unique_ptr<Specialist<State, Action>>> specialists_;
    std::unordered_map<uint64_t, BucketStats> stats_;
};

}  // namespace agentopt
