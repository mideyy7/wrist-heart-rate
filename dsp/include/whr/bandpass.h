#pragma once
// Keeps the frequencies a heart can produce, one sample at a time.

#include <array>
#include <cmath>

namespace whr {

struct Biquad {
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  double s1 = 0, s2 = 0;

  static Biquad make(bool high_pass, double cutoff_hz, double rate_hz, double q) {
    const double w = 2.0 * M_PI * cutoff_hz / rate_hz;
    const double alpha = std::sin(w) / (2.0 * q), c = std::cos(w), a0 = 1.0 + alpha;
    Biquad f;
    f.b0 = (high_pass ? (1.0 + c) : (1.0 - c)) / 2.0 / a0;
    f.b1 = (high_pass ? -(1.0 + c) : (1.0 - c)) / a0;
    f.b2 = f.b0;
    f.a1 = -2.0 * c / a0;
    f.a2 = (1.0 - alpha) / a0;
    return f;
  }

  double process(double x) {
    const double y = b0 * x + s1;
    s1 = b1 * x - a1 * y + s2;
    s2 = b2 * x - a2 * y;
    return y;
  }

  // Start as if the input had always been x, so gravity and skin tone do not
  // look like a step. Returns the steady output.
  double settle(double x) {
    const double y = x * (b0 + b1 + b2) / (1.0 + a1 + a2);
    s2 = b2 * x - a2 * y;
    s1 = b1 * x - a1 * y + s2;
    return y;
  }
};

// Second-order Butterworth high-pass then fourth-order Butterworth low-pass.
class BandPass {
 public:
  BandPass(double low_hz, double high_hz, double rate_hz)
      : stages_{Biquad::make(true, low_hz, rate_hz, M_SQRT1_2),
                Biquad::make(false, high_hz, rate_hz, 0.541196100146197),
                Biquad::make(false, high_hz, rate_hz, 1.306562964876377)} {}

  double process(double x) {
    if (!started_) {
      started_ = true;
      for (double v = x; auto& s : stages_) v = s.settle(v);
    }
    for (auto& s : stages_) x = s.process(x);
    return x;
  }

  void reset() { started_ = false; }

 private:
  std::array<Biquad, 3> stages_;
  bool started_ = false;
};

}  // namespace whr
