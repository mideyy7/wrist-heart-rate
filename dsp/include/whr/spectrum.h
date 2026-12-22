#pragma once
// Power at each whole heart rate from 30 to 240 bpm.

#include <array>
#include <cmath>
#include <span>

namespace whr {

inline constexpr int kBpmMin = 30;
inline constexpr int kBpmMax = 240;
inline constexpr int kBins = kBpmMax - kBpmMin + 1;
using Bins = std::array<double, kBins>;

// Goertzel's method: one small recursion per heart rate, no tables of sines.
inline void power_spectrum(std::span<const double> window, double rate_hz, Bins& out) {
  const auto n = window.size();
  double mean = 0.0;
  for (double x : window) mean += x;
  mean /= static_cast<double>(n);
  for (int b = 0; b < kBins; ++b) {
    const double c = 2.0 * std::cos(2.0 * M_PI * (kBpmMin + b) / 60.0 / rate_hz);
    double s1 = 0.0, s2 = 0.0;
    // cos(2*pi*i/n) by recursion, for the Hann taper.
    const double turn = 2.0 * std::cos(2.0 * M_PI / static_cast<double>(n));
    double c0 = 1.0, c1 = turn / 2.0;
    for (double x : window) {
      const double s0 = (0.5 - 0.5 * c0) * (x - mean) + c * s1 - s2;
      s2 = s1;
      s1 = s0;
      const double c2 = turn * c1 - c0;
      c0 = c1;
      c1 = c2;
    }
    out[b] = s1 * s1 + s2 * s2 - c * s1 * s2;
  }
}

}  // namespace whr
