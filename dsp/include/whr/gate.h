#pragma once
// Decides when the light sensor is on, using the motion sensor alone.

#include <array>

namespace whr {

struct GateConfig {
  double still_g = 0.0;    // movement below this counts as still; 0 keeps light on
  double period_s = 60.0;  // while still, measure once per period
  double burst_s = 10.0;   // long enough to hold one full 8 s window
};

class Gate {
 public:
  Gate(GateConfig config, double rate_hz)
      : config_(config), dt_(1.0 / rate_hz), smooth_(1.0 / (kMemorySeconds * rate_hz)) {}

  // One filtered motion sample in, "should the light be on?" out.
  bool process(const std::array<double, 3>& motion) {
    double energy = 0.0;
    for (double m : motion) energy += m * m;
    energy_ += smooth_ * (energy - energy_);
    if (config_.still_g <= 0.0 || energy_ >= config_.still_g * config_.still_g) {
      phase_ = 0.0;  // moving: stay on, and measure once more after stopping
      return on_ = true;
    }
    on_ = phase_ < config_.burst_s;
    phase_ += dt_;
    if (phase_ >= config_.period_s) phase_ = 0.0;
    return on_;
  }

  bool on() const { return on_; }

 private:
  static constexpr double kMemorySeconds = 2.0;
  GateConfig config_;
  double dt_, smooth_;
  double energy_ = 0.0, phase_ = 0.0;
  bool on_ = true;
};

}  // namespace whr
