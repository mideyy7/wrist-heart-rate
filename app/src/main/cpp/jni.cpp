// The bridge between Kotlin and the C++ pipeline.
#include <jni.h>

#include <vector>

#include "whr/feed.h"

namespace {

enum Result { kNothing = 0, kUsable = 1, kMissing = 2 };

struct Session {
  explicit Session(const whr::PipelineConfig& c) : pipeline(c) {}
  whr::Pipeline pipeline;
  std::size_t light_seen = 0, light_measured = 0;
};

Session& session(jlong handle) { return *reinterpret_cast<Session*>(handle); }

template <class T>
std::vector<T> copy(JNIEnv* env, jarray array) {
  std::vector<T> out(static_cast<std::size_t>(env->GetArrayLength(array)));
  void* raw = env->GetPrimitiveArrayCritical(array, nullptr);
  if (raw != nullptr) {
    std::copy_n(static_cast<const T*>(raw), out.size(), out.begin());
    env->ReleasePrimitiveArrayCritical(array, raw, JNI_ABORT);
  }
  return out;
}

void write(JNIEnv* env, const whr::Reading& r, jdoubleArray out) {
  const jdouble values[] = {r.bpm, r.confidence};
  env->SetDoubleArrayRegion(out, 0, 2, values);
}

void fail(JNIEnv* env, const char* message) {
  env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), message);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_create(
    JNIEnv* env, jobject, jdoubleArray settings) {
  const auto s = copy<double>(env, settings);
  if (s.size() != 10) {
    fail(env, "expected 10 settings");
    return 0;
  }
  whr::PipelineConfig c;
  c.nlms = {static_cast<int>(s[0]), s[1], s[2]};
  c.tracker = {s[3], s[4], s[5], s[6]};
  c.gate = {s[7], s[8], s[9]};
  return reinterpret_cast<jlong>(new Session(c));
}

JNIEXPORT void JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_destroy(JNIEnv*, jobject,
                                                                                  jlong handle) {
  delete reinterpret_cast<Session*>(handle);
}

// `window` is a direct buffer of 5 x 128 floats. `event` receives time and movement.
JNIEXPORT jint JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_push(
    JNIEnv* env, jobject, jlong handle, jdoubleArray light_t, jfloatArray light,
    jdoubleArray motion_t, jfloatArray motion, jobject window, jdoubleArray event) {
  auto& s = session(handle);
  const auto lt = copy<double>(env, light_t), mt = copy<double>(env, motion_t);
  const auto l = copy<float>(env, light), m = copy<float>(env, motion);
  auto* out = static_cast<float*>(env->GetDirectBufferAddress(window));
  if (lt.size() != l.size() || m.size() != 3 * mt.size() || out == nullptr) {
    fail(env, "each sample needs one time");
    return kNothing;
  }
  int events = 0, result = kNothing;
  s.light_seen += l.size();
  s.light_measured +=
      whr::feed(s.pipeline, whr::Samples<float>{lt, l, mt, m}, [&](const whr::WindowEvent& e) {
        ++events;
        result = e.usable ? kUsable : kMissing;
        const jdouble values[] = {e.time, e.movement};
        env->SetDoubleArrayRegion(event, 0, 2, values);
        whr::Pipeline::Channel channel;
        for (int c = 0; c < whr::Pipeline::kChannels; ++c) {
          s.pipeline.window(c, channel);
          std::copy(channel.begin(), channel.end(), out + c * whr::kWindow);
        }
      });
  if (events > 1) fail(env, "push at most 2 s of samples at a time");
  return result;
}

JNIEXPORT void JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_answer(
    JNIEnv* env, jobject, jlong handle, jfloatArray probabilities, jdoubleArray out) {
  const auto p = copy<float>(env, probabilities);
  if (p.size() != whr::kBins) return fail(env, "expected 211 probabilities");
  whr::Bins bins;
  std::copy(p.begin(), p.end(), bins.begin());
  write(env, session(handle).pipeline.update_with(bins), out);
}

JNIEXPORT void JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_coast(
    JNIEnv* env, jobject, jlong handle, jdoubleArray out) {
  write(env, session(handle).pipeline.coast(), out);
}

JNIEXPORT jboolean JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_lightOn(
    JNIEnv*, jobject, jlong handle) {
  return session(handle).pipeline.light_wanted();
}

JNIEXPORT jdouble JNICALL Java_com_mideyy7_wristheart_pipeline_NativePipeline_lightShare(
    JNIEnv*, jobject, jlong handle) {
  const auto& s = session(handle);
  return s.light_seen == 0 ? 1.0 : static_cast<double>(s.light_measured) / s.light_seen;
}

}  // extern "C"
