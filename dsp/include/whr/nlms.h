#pragma once
// Learns how arm movement leaks into the light signal and subtracts it.

#include <array>
#include <cstddef>

namespace whr {

struct NlmsConfig {
  int taps = 32;        // history of each motion axis used, at most kMaxTaps
  double step = 0.1;    // how fast the filter adapts, between 0 and 2
  double floor = 1.0;   // in g^2; stops adaptation when the arm is still
};

class Nlms {
 public:
  static constexpr int kAxes = 3;
  static constexpr int kMaxTaps = 64;

  explicit Nlms(NlmsConfig config = {}) : config_(config) {
    if (config_.taps < 1) config_.taps = 1;
    if (config_.taps > kMaxTaps) config_.taps = kMaxTaps;
  }

  // Returns the light sample with the predicted movement removed.
  double process(double light, const std::array<double, kAxes>& motion, bool adapt = true) {
    head_ = head_ == 0 ? config_.taps - 1 : head_ - 1;
    for (int a = 0; a < kAxes; ++a) history_[a][head_] = motion[a];

    double predicted = 0.0, energy = 0.0;
    for (int a = 0; a < kAxes; ++a) {
      for (int k = 0, i = head_; k < config_.taps; ++k, i = next(i)) {
        predicted += weights_[a][k] * history_[a][i];
        energy += history_[a][i] * history_[a][i];
      }
    }
    const double cleaned = light - predicted;
    if (adapt) {
      const double scale = config_.step * cleaned / (config_.floor + energy);
      for (int a = 0; a < kAxes; ++a) {
        for (int k = 0, i = head_; k < config_.taps; ++k, i = next(i)) {
          weights_[a][k] += scale * history_[a][i];
        }
      }
    }
    return cleaned;
  }

  void reset() {
    weights_ = {};
    history_ = {};
    head_ = 0;
  }

 private:
  using Table = std::array<std::array<double, kMaxTaps>, kAxes>;
  int next(int i) const { return i + 1 == config_.taps ? 0 : i + 1; }

  NlmsConfig config_;
  Table weights_{};
  Table history_{};
  int head_ = 0;
};

}  // namespace whr
