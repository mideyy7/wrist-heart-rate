#pragma once
// The complete classical pipeline: samples in, heart rate every 2 s out.

#include "whr/aligner.h"
#include "whr/bandpass.h"
#include "whr/gate.h"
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
  GateConfig gate{};
};

// Raised every 2 s. The receiver answers it with one of the Pipeline updates.
struct WindowEvent {
  double time = 0.0;      // end of the window, in seconds
  double movement = 0.0;  // RMS of filtered acceleration, in g
  bool usable = false;    // false if too much of the window was missing
};

class Pipeline {
 public:
  // Latest 8 s: filtered light, cleaned light, motion x, y, z.
  static constexpr int kChannels = 5;
  using Channel = std::array<double, kWindow>;

  explicit Pipeline(PipelineConfig config = {})
      : aligner_(kCommonHz, config.light_hz, config.motion_hz),
        bands_{band(), band(), band(), band()},
        nlms_(config.nlms),
        tracker_(config.tracker),
        gate_(config.gate, kSlowHz) {}

  // sink(WindowEvent) is called during the push that completes a window.
  template <class Sink>
  void push_light(double t, double value, Sink&& sink) {
    aligner_.push_light(t, value);
    drain(sink);
  }

  template <class Sink>
  void push_motion(double t, const std::array<double, 3>& g, Sink&& sink) {
    aligner_.push_motion(t, g);
    drain(sink);
  }

  // The source should deliver light only while this is true.
  bool light_wanted() const { return gate_.on(); }

  // Oldest first.
  void window(int channel, Channel& out) const {
    for (int i = 0; i < kWindow; ++i) out[i] = ring_[channel][(head_ + i) % kWindow];
  }

  // Answers to a WindowEvent.
  Reading update_classical() {
    Channel cleaned;
    window(1, cleaned);
    Bins power;
    power_spectrum(cleaned, kSlowHz, power);
    return tracker_.update(power);
  }
  Reading update_with(const Bins& probabilities) { return tracker_.update(probabilities); }
  Reading coast() { return tracker_.coast(); }

 private:
  static BandPass band() { return {0.5, 4.0, kCommonHz}; }

  template <class Sink>
  void drain(Sink& sink) {
    aligner_.drain([&](const Sample& s) { step(s, sink); });
  }

  template <class Sink>
  void step(const Sample& s, Sink& sink) {
    if (s.light_ok && !light_was_ok_) bands_[0].reset();
    light_was_ok_ = s.light_ok;
    const double light = s.light_ok ? bands_[0].process(s.light) : 0.0;
    std::array<double, 3> motion;
    for (int a = 0; a < 3; ++a) motion[a] = bands_[a + 1].process(s.motion[a]);
    if (count_++ % kKeep != 0) return;

    aligner_.set_light_on(gate_.process(motion));
    const bool ok = s.light_ok && s.motion_ok;
    const double cleaned = nlms_.process(light, motion, ok);
    ring_[0][head_] = light;
    ring_[1][head_] = s.light_ok ? cleaned : 0.0;
    for (int a = 0; a < 3; ++a) ring_[a + 2][head_] = motion[a];
    ok_[head_] = ok;
    head_ = (head_ + 1) % kWindow;

    ++slow_;
    if (slow_ < kWindow || (slow_ - kWindow) % kStep != 0) return;
    int good = 0;
    double energy = 0.0;
    for (int i = 0; i < kWindow; ++i) {
      good += ok_[i];
      for (int a = 2; a < kChannels; ++a) energy += ring_[a][i] * ring_[a][i];
    }
    sink(WindowEvent{s.time, std::sqrt(energy / kWindow), good >= kMinUsable * kWindow});
  }

  Aligner aligner_;
  std::array<BandPass, 4> bands_;
  Nlms nlms_;
  Tracker tracker_;
  Gate gate_;
  std::array<Channel, kChannels> ring_{};
  std::array<bool, kWindow> ok_{};
  int head_ = 0;
  long long count_ = 0, slow_ = 0;
  bool light_was_ok_ = false;
};

}  // namespace whr
