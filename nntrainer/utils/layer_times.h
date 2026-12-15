// SPDX-License-Identifier: Apache-2.0
// EXPERIMENT (scratch branch only): NNTR_LAYER_TIMES=1 prints wall time per
// key at exit. Keys starting with "NN" are step-level and not counted in the
// layer total.
#ifndef __LAYER_TIMES_H__
#define __LAYER_TIMES_H__

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace nntrainer {

struct LayerTimes {
  std::map<std::string, std::pair<double, long>> t;
  std::mutex mtx;
  bool on = std::getenv("NNTR_LAYER_TIMES") != nullptr;
  ~LayerTimes() {
    if (!on)
      return;
    double tot = 0;
    for (auto &e : t)
      if (e.first.rfind("NN", 0) != 0 && e.first.rfind("fc_", 0) != 0)
        tot += e.second.first;
    for (auto &e : t)
      std::fprintf(stderr, "LAYERTIME %-48s %9.3f s %7ld calls %5.1f%%\n",
                   e.first.c_str(), e.second.first, e.second.second,
                   100.0 * e.second.first / tot);
    std::fprintf(stderr, "LAYERTIME total %.3f s\n", tot);
  }
};
inline LayerTimes g_layer_times;

struct ScopedLayerTime {
  std::string key;
  std::chrono::steady_clock::time_point t0;
  ScopedLayerTime(const std::string &name, const char *phase) {
    if (!g_layer_times.on)
      return;
    for (char c : name)
      if (!(c >= '0' && c <= '9'))
        key += c;
    key += std::string(":") + phase;
    t0 = std::chrono::steady_clock::now();
  }
  ~ScopedLayerTime() {
    if (key.empty())
      return;
    std::lock_guard<std::mutex> lk(g_layer_times.mtx);
    auto &e = g_layer_times.t[key];
    e.first +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
    e.second++;
  }
};

} // namespace nntrainer
#endif
