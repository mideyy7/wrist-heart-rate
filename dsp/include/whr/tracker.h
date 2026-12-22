#pragma once
// Combines each new estimate with the past. Never looks ahead.

#include <algorithm>
#include <cmath>

#include "whr/spectrum.h"

namespace whr {

struct TrackerConfig {
  double drift_bpm = 3.0;  // typical change between updates
  double trust = 0.5;      // weight of one update, below 1 as windows overlap
  double doubt = 0.01;     // chance that an update is pure noise
  double jump = 1e-3;      // chance of a move the drift does not explain
};

struct Reading {
  double bpm = 0.0;
  double confidence = 0.0;  // probability within kNear of bpm
};

class Tracker {
 public:
  static constexpr int kNear = 5;

  explicit Tracker(TrackerConfig config = {}) : config_(config) {
    reach_ = std::clamp(static_cast<int>(std::ceil(4.0 * config_.drift_bpm)), 1, kBins - 1);
    double total = 0.0;
    for (int d = 0; d <= reach_; ++d) {
      kernel_[d] = std::exp(-0.5 * (d / config_.drift_bpm) * (d / config_.drift_bpm));
      total += d == 0 ? kernel_[d] : 2.0 * kernel_[d];
    }
    for (int d = 0; d <= reach_; ++d) kernel_[d] /= total;
    reset();
  }

  void reset() { belief_.fill(1.0 / kBins); }

  // evidence: non-negative weight for each heart rate, on any scale.
  Reading update(const Bins& evidence) {
    predict();
    double total = 0.0;
    for (double e : evidence) total += e;
    if (total > 0.0) {
      for (int b = 0; b < kBins; ++b) {
        const double p = (1.0 - config_.doubt) * evidence[b] / total + config_.doubt / kBins;
        belief_[b] *= std::pow(p, config_.trust);
      }
      normalise(belief_);
    }
    return read();
  }

  // No usable light: the heart rate drifts and confidence falls.
  Reading coast() {
    predict();
    return read();
  }

  const Bins& belief() const { return belief_; }

 private:
  void predict() {
    Bins next{};
    for (int b = 0; b < kBins; ++b) {
      const int lo = std::max(0, b - reach_), hi = std::min(kBins - 1, b + reach_);
      double sum = 0.0;
      for (int j = lo; j <= hi; ++j) sum += belief_[j] * kernel_[std::abs(b - j)];
      next[b] = (1.0 - config_.jump) * sum + config_.jump / kBins;
    }
    normalise(next);
    belief_ = next;
  }

  static void normalise(Bins& p) {
    double total = 0.0;
    for (double v : p) total += v;
    for (double& v : p) v /= total;
  }

  Reading read() const {
    const int peak =
        static_cast<int>(std::max_element(belief_.begin(), belief_.end()) - belief_.begin());
    double near = 0.0;
    for (int b = std::max(0, peak - kNear); b <= std::min(kBins - 1, peak + kNear); ++b) {
      near += belief_[b];
    }
    return {static_cast<double>(kBpmMin + peak), near};
  }

  TrackerConfig config_;
  int reach_ = 1;
  Bins kernel_{};
  Bins belief_{};
};

}  // namespace whr
