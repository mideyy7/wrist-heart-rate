// Lets the experiments run the same C++ that ships in the Android app.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "whr/bandpass.h"

namespace py = pybind11;
using In = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

py::array_t<double> band_pass(const In& x, double rate_hz, double low_hz, double high_hz) {
  whr::BandPass f(low_hz, high_hz, rate_hz);
  py::array_t<double> out(x.size());
  for (py::ssize_t i = 0; i < x.size(); ++i) out.mutable_at(i) = f.process(x.at(i));
  return out;
}

}  // namespace

PYBIND11_MODULE(_dsp, m) {
  m.def("band_pass", &band_pass, py::arg("x"), py::arg("rate_hz"), py::arg("low_hz") = 0.5,
        py::arg("high_hz") = 4.0);
}
