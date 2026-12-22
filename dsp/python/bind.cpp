// Lets the experiments run the same C++ that ships in the Android app.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "whr/bandpass.h"
#include "whr/nlms.h"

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

}  // namespace

PYBIND11_MODULE(_dsp, m) {
  m.def("band_pass", &band_pass, py::arg("x"), py::arg("rate_hz"), py::arg("low_hz") = 0.5,
        py::arg("high_hz") = 4.0);
  m.def("remove_movement", &remove_movement, py::arg("light"), py::arg("motion"),
        py::arg("taps") = 16, py::arg("step") = 0.01, py::arg("floor") = 1e-3);
}
