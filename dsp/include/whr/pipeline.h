#pragma once
// The complete classical pipeline: samples in, heart rate every 2 s out.

#include <optional>

#include "whr/aligner.h"
#include "whr/bandpass.h"
#include "whr/nlms.h"
#include "whr/spectrum.h"
#include "whr/tracker.h"

namespace whr {

inline constexpr double kCommonHz = 64.0;
inline constexpr double kSlowHz = 16.0;
inline constexpr int kKeep = 4;            // 64 Hz to 16 Hz
inline constexpr int kWindow = 128;        // 8 s at 16 Hz
inline constexpr int kStep = 32;           // 2 s at 16 Hz
inline constexpr double kMinUsable = 0.9;  // share of a window that must be real data

struct PipelineConfig {
  double light_hz = 64.0;
  double motion_hz = 32.0;
  NlmsConfig nlms{32, 0.6, 3.0};
  TrackerConfig tracker{2.5, 0.4, 0.4, 1e-4};
};

struct Update {
  double time = 0.0;      // end of the window, in seconds
  Reading reading;        // tracked heart rate and confidence
  double raw_bpm = 0.0;   // strongest frequency before tracking
  double movement = 0.0;  // RMS of filtered acceleration, in g
  bool usable = false;    // false if too much of the window was missing
};

class Pipeline {
 public:
  explicit Pipeline(PipelineConfig config = {})
      : aligner_(kCommonHz, config.light_hz, config.motion_hz),
        bands_{band(), band(), band(), band()},
        nlms_(config.nlms),
        tracker_(config.tracker) {}

  template <class Sink>
  void push_light(double t, double value, Sink&& sink) {
    aligner_.push_light(t, value);
    aligner_.drain([&](const Sample& s) { step(s, sink); });
  }

  template <class Sink>
  void push_motion(double t, const std::array<double, 3>& g, Sink&& sink) {
    aligner_.push_motion(t, g);
    aligner_.drain([&](const Sample& s) { step(s, sink); });
  }

  // Latest 8 s, oldest first: filtered light, cleaned light, motion x, y, z.
  static constexpr int kChannels = 5;
  void window(int channel, std::array<double, kWindow>& out) const {
    for (int i = 0; i < kWindow; ++i) out[i] = ring_[channel][(head_ + i) % kWindow];
  }

 private:
  static BandPass band() { return {0.5, 4.0, kCommonHz}; }

  template <class Sink>
  void step(const Sample& s, Sink&& sink) {
    const double light = bands_[0].process(s.light);
    std::array<double, 3> motion;
    for (int a = 0; a < 3; ++a) motion[a] = bands_[a + 1].process(s.motion[a]);
    if (count_++ % kKeep != 0) return;

    const bool ok = s.light_ok && s.motion_ok;
    const double cleaned = nlms_.process(light, motion, ok);
    ring_[0][head_] = light;
    ring_[1][head_] = cleaned;
    for (int a = 0; a < 3; ++a) ring_[a + 2][head_] = motion[a];
    ok_[head_] = ok;
    head_ = (head_ + 1) % kWindow;

    ++slow_;
    if (slow_ < kWindow || (slow_ - kWindow) % kStep != 0) return;
    sink(estimate(s.time));
  }

  Update estimate(double time) {
    Update u;
    u.time = time;
    int good = 0;
    double energy = 0.0;
    for (int i = 0; i < kWindow; ++i) {
      good += ok_[i];
      for (int a = 2; a < kChannels; ++a) energy += ring_[a][i] * ring_[a][i];
    }
    u.movement = std::sqrt(energy / kWindow);
    u.usable = good >= kMinUsable * kWindow;
    if (!u.usable) {
      u.reading = tracker_.coast();
      u.raw_bpm = u.reading.bpm;
      return u;
    }
    std::array<double, kWindow> cleaned;
    window(1, cleaned);
    Bins power;
    power_spectrum(cleaned, kSlowHz, power);
    u.raw_bpm = kBpmMin + static_cast<double>(std::max_element(power.begin(), power.end()) -
                                              power.begin());
    u.reading = tracker_.update(power);
    return u;
  }

  Aligner aligner_;
  std::array<BandPass, 4> bands_;
  Nlms nlms_;
  Tracker tracker_;
  std::array<std::array<double, kWindow>, kChannels> ring_{};
  std::array<bool, kWindow> ok_{};
  int head_ = 0;
  long long count_ = 0, slow_ = 0;
};

}  // namespace whr
