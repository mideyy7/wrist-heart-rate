// Lets the experiments run the same C++ that ships in the Android app.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <vector>

#include "whr/bandpass.h"
#include "whr/nlms.h"
#include "whr/pipeline.h"
#include "whr/spectrum.h"
#include "whr/tracker.h"

namespace py = pybind11;
using In = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

py::array_t<double> band_pass(const In& x, double rate_hz, double low_hz, double high_hz) {
  whr::BandPass f(low_hz, high_hz, rate_hz);
  py::array_t<double> out(x.size());
  for (py::ssize_t i = 0; i < x.size(); ++i) out.mutable_at(i) = f.process(x.at(i));
  return out;
}

py::array_t<double> remove_movement(const In& light, const In& motion, int taps, double step,
                                    double floor) {
  if (motion.ndim() != 2 || motion.shape(1) != 3 || motion.shape(0) != light.size()) {
    throw py::value_error("motion must be (samples, 3), the same length as light");
  }
  whr::Nlms f({taps, step, floor});
  py::array_t<double> out(light.size());
  for (py::ssize_t i = 0; i < light.size(); ++i) {
    out.mutable_at(i) =
        f.process(light.at(i), {motion.at(i, 0), motion.at(i, 1), motion.at(i, 2)});
  }
  return out;
}

py::array_t<double> power(const In& windows, double rate_hz) {
  if (windows.ndim() != 2) throw py::value_error("windows must be (windows, samples)");
  py::array_t<double> out({windows.shape(0), static_cast<py::ssize_t>(whr::kBins)});
  whr::Bins bins;
  for (py::ssize_t i = 0; i < windows.shape(0); ++i) {
    whr::power_spectrum({windows.data(i, 0), static_cast<std::size_t>(windows.shape(1))}, rate_hz,
                        bins);
    std::copy(bins.begin(), bins.end(), out.mutable_data(i, 0));
  }
  return out;
}

py::tuple track(const In& evidence, double drift, double trust, double doubt, double jump,
                const std::optional<py::array_t<bool>>& usable) {
  if (evidence.ndim() != 2 || evidence.shape(1) != whr::kBins) {
    throw py::value_error("evidence must be (updates, 211)");
  }
  whr::Tracker tracker({drift, trust, doubt, jump});
  py::array_t<double> bpm(evidence.shape(0)), confidence(evidence.shape(0));
  whr::Bins bins;
  for (py::ssize_t i = 0; i < evidence.shape(0); ++i) {
    std::copy_n(evidence.data(i, 0), whr::kBins, bins.begin());
    const bool ok = !usable || usable->at(i);
    const whr::Reading r = ok ? tracker.update(bins) : tracker.coast();
    bpm.mutable_at(i) = r.bpm;
    confidence.mutable_at(i) = r.confidence;
  }
  return py::make_tuple(bpm, confidence);
}

// Feeds both sensors in time order, exactly as the app does, and drops light
// samples while the pipeline has the light switched off. Returns the share of
// light samples that were measured.
template <class Sink>
double feed(whr::Pipeline& pipeline, const In& light_t, const In& light, const In& motion_t,
            const In& motion, Sink&& sink) {
  py::ssize_t i = 0, j = 0, measured = 0;
  while (i < light.size() || j < motion_t.size()) {
    if (j >= motion_t.size() || (i < light.size() && light_t.at(i) <= motion_t.at(j))) {
      if (pipeline.light_wanted()) {
        pipeline.push_light(light_t.at(i), light.at(i), sink);
        ++measured;
      }
      ++i;
    } else {
      pipeline.push_motion(motion_t.at(j), {motion.at(j, 0), motion.at(j, 1), motion.at(j, 2)},
                           sink);
      ++j;
    }
  }
  return static_cast<double>(measured) / static_cast<double>(light.size());
}

py::array_t<double> stream(const In& light_t, const In& light, const In& motion_t, const In& motion,
                           int taps, double step, double floor, double drift, double trust,
                           double doubt, double jump) {
  whr::PipelineConfig config;
  config.nlms = {taps, step, floor};
  config.tracker = {drift, trust, doubt, jump};
  whr::Pipeline pipeline(config);
  std::vector<std::array<double, 5>> rows;
  feed(pipeline, light_t, light, motion_t, motion, [&](const whr::WindowEvent& e) {
    const auto r = e.usable ? pipeline.update_classical() : pipeline.coast();
    rows.push_back({e.time, r.bpm, r.confidence, e.movement, e.usable ? 1.0 : 0.0});
  });
  py::array_t<double> out({static_cast<py::ssize_t>(rows.size()), py::ssize_t{5}});
  for (std::size_t k = 0; k < rows.size(); ++k) {
    std::copy(rows[k].begin(), rows[k].end(), out.mutable_data(k, 0));
  }
  return out;
}

// The windows the model would see, with the light gated by motion.
py::tuple replay(const In& light_t, const In& light, const In& motion_t, const In& motion,
                 double light_hz, int taps, double step, double floor, double still_g,
                 double period_s, double burst_s) {
  constexpr int kChannels = whr::Pipeline::kChannels;
  whr::PipelineConfig config;
  config.light_hz = light_hz;
  config.nlms = {taps, step, floor};
  config.gate = {still_g, period_s, burst_s};
  whr::Pipeline pipeline(config);
  std::vector<float> windows;
  std::vector<char> usable;
  const double on = feed(pipeline, light_t, light, motion_t, motion, [&](const whr::WindowEvent& e) {
    usable.push_back(e.usable);
    whr::Pipeline::Channel channel;
    for (int c = 0; c < kChannels; ++c) {
      pipeline.window(c, channel);
      windows.insert(windows.end(), channel.begin(), channel.end());
    }
  });
  const auto n = static_cast<py::ssize_t>(usable.size());
  py::array_t<float> x({n, py::ssize_t{kChannels}, py::ssize_t{whr::kWindow}});
  std::copy(windows.begin(), windows.end(), x.mutable_data());
  py::array_t<bool> ok(n);
  std::copy(usable.begin(), usable.end(), ok.mutable_data());
  return py::make_tuple(x, ok, on);
}

}  // namespace

PYBIND11_MODULE(_dsp, m) {
  m.def("band_pass", &band_pass, py::arg("x"), py::arg("rate_hz"), py::arg("low_hz") = 0.5,
        py::arg("high_hz") = 4.0);
  m.def("remove_movement", &remove_movement, py::arg("light"), py::arg("motion"),
        py::arg("taps") = 32, py::arg("step") = 0.1, py::arg("floor") = 1.0);
  m.def("power", &power, py::arg("windows"), py::arg("rate_hz"));
  m.def("track", &track, py::arg("evidence"), py::arg("drift") = 3.0, py::arg("trust") = 0.5,
        py::arg("doubt") = 0.01, py::arg("jump") = 1e-3, py::arg("usable") = py::none());
  m.def("stream", &stream, py::arg("light_t"), py::arg("light"), py::arg("motion_t"),
        py::arg("motion"), py::arg("taps") = 32, py::arg("step") = 0.6, py::arg("floor") = 3.0,
        py::arg("drift") = 2.5, py::arg("trust") = 0.4, py::arg("doubt") = 0.4,
        py::arg("jump") = 1e-4,
        "Columns: time, bpm, confidence, movement, usable");
  m.def("replay", &replay, py::arg("light_t"), py::arg("light"), py::arg("motion_t"),
        py::arg("motion"), py::arg("light_hz") = 64.0, py::arg("taps") = 32,
        py::arg("step") = 0.1, py::arg("floor") = 1.0, py::arg("still_g") = 0.0,
        py::arg("period_s") = 60.0, py::arg("burst_s") = 10.0,
        "Returns windows (n, 5, 128), usable (n,) and the share of light measured");
}
