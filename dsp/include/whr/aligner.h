#pragma once
// Puts two sensors with different clocks and rates on one steady clock.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace whr {

struct Sample {
  double time = 0.0;
  double light = 0.0;
  std::array<double, 3> motion{};
  bool light_ok = false;
  bool motion_ok = false;
};

// Holds the latest samples of one sensor and reads values between them.
template <int Channels, int Capacity = 256>
class Timeline {
 public:
  using Value = std::array<double, Channels>;

  explicit Timeline(double max_gap_s) : max_gap_s_(max_gap_s) {}

  // Returns false if the sample is out of order or there is no room for it.
  bool push(double time, const Value& value) {
    if (count_ > 0 && time <= newest()) return false;
    if (count_ == Capacity) return false;
    times_[at(count_)] = time;
    values_[at(count_)] = value;
    ++count_;
    return true;
  }

  bool empty() const { return count_ == 0; }
  bool full() const { return count_ == Capacity; }
  double oldest() const { return times_[head_]; }
  double newest() const { return times_[at(count_ - 1)]; }

  // Value at `time`, no earlier than oldest. Times must not decrease between
  // calls, because samples that are no longer needed go.
  // Later than the newest sample gives that sample, marked as not real.
  bool read(double time, Value& out) {
    if (time > newest() + 1e-9) {
      out = values_[at(count_ - 1)];
      return false;
    }
    while (count_ > 2 && times_[at(1)] < time) drop();
    const int l = at(0), r = at(count_ > 1 ? 1 : 0);
    const double span = times_[r] - times_[l];
    const bool on_sample = std::abs(time - times_[l]) < 1e-9 || std::abs(time - times_[r]) < 1e-9;
    const bool ok = span <= max_gap_s_ || on_sample;
    const double w = span > 0.0 ? (time - times_[l]) / span : 0.0;
    for (int c = 0; c < Channels; ++c) {
      out[c] = ok ? values_[l][c] * (1.0 - w) + values_[r][c] * w : values_[l][c];
    }
    return ok;
  }

 private:
  int at(int i) const { return (head_ + i) % Capacity; }
  void drop() {
    head_ = at(1);
    --count_;
  }

  double max_gap_s_;
  std::array<double, Capacity> times_{};
  std::array<Value, Capacity> values_{};
  int head_ = 0, count_ = 0;
};

class Aligner {
 public:
  Aligner(double rate_hz, double light_hz, double motion_hz, double max_missing = 2.5)
      : period_(1.0 / rate_hz), light_(max_missing / light_hz), motion_(max_missing / motion_hz) {}

  bool push_light(double t, double value) { return light_.push(t, {value}); }
  bool push_motion(double t, const std::array<double, 3>& value) { return motion_.push(t, value); }

  // While the light is off on purpose, motion alone moves the clock forward.
  void set_light_on(bool on) { light_on_ = on; }

  // Calls sink(Sample) for every point both sensors have reached.
  template <class Sink>
  void drain(Sink&& sink) {
    if (light_.empty() || motion_.empty()) return;
    if (!started_) {
      start_ = std::max(light_.oldest(), motion_.oldest());
      started_ = true;
    }
    const double ready =
        light_on_ ? std::min(light_.newest(), motion_.newest()) : motion_.newest();
    for (;;) {
      Sample s;
      s.time = start_ + static_cast<double>(index_) * period_;
      if (s.time > ready + 1e-9) return;
      std::array<double, 1> light;
      s.light_ok = light_.read(s.time, light);
      s.light = light[0];
      s.motion_ok = motion_.read(s.time, s.motion);
      ++index_;
      sink(s);
    }
  }

 private:
  double period_;
  Timeline<1> light_;
  Timeline<3> motion_;
  double start_ = 0.0;
  long long index_ = 0;
  bool started_ = false;
  bool light_on_ = true;
};

}  // namespace whr
