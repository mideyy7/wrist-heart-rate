#pragma once
// Replays recorded samples in time order. While the pipeline has the light
// switched off, light samples are dropped, as if they were never measured.

#include <cstddef>
#include <span>

#include "whr/pipeline.h"

namespace whr {

template <class T>
struct Samples {
  std::span<const double> light_t;
  std::span<const T> light;
  std::span<const double> motion_t;
  std::span<const T> motion;  // x, y, z for each time in motion_t
};

// Returns how many light samples were measured.
template <class T, class Sink>
std::size_t feed(Pipeline& pipeline, const Samples<T>& s, Sink&& sink) {
  std::size_t i = 0, j = 0, measured = 0;
  while (i < s.light.size() || j < s.motion_t.size()) {
    if (j >= s.motion_t.size() || (i < s.light.size() && s.light_t[i] <= s.motion_t[j])) {
      if (pipeline.light_wanted()) {
        pipeline.push_light(s.light_t[i], s.light[i], sink);
        ++measured;
      }
      ++i;
    } else {
      const T* m = &s.motion[3 * j];
      pipeline.push_motion(s.motion_t[j], {m[0], m[1], m[2]}, sink);
      ++j;
    }
  }
  return measured;
}

}  // namespace whr
