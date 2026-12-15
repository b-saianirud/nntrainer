// SPDX-License-Identifier: Apache-2.0
/**
 * Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.
 *
 * @file   hexagon_compute_ops.cpp
 * @date   23 July 2026
 * @see    https://github.com/nntrainer/nntrainer
 * @brief  Hexagon HTP ComputeOps table (FastRPC bridge).
 *
 * The matmuls run on the DSP through the nntr_htp_bridge_* entry points of
 * libggml-hexagon.so (ggml-hexagon's nntr-htp-bridge.cpp), which reuse its
 * cDSP session machinery directly: nntrainer has no ggml graph to hand it.
 * The library is dlopen()ed on first use; if it is missing, every op falls
 * back to the CPU.
 *
 * Weights stay in the ordinary ARM q4_0x4 layout on the host (the CPU kernels
 * and the CPU fallbacks below read the same bytes). The first time a weight
 * is seen it is converted q4_0x4 -> block_q4_0 -> q4x4x2 and uploaded to a
 * persistent rpcmem arena keyed on the host pointer, where the bridge tiles
 * it for the HMX kernels. The weight pool has MAX_LIFESPAN, so the address is
 * stable for the life of the process.
 *
 * Every op not overridden here is inherited from CpuComputeOps: the table is
 * attached to a whole context, so each tensor created under engine=htp
 * reaches it for every op it runs, not only for the accelerated ones.
 */

#include <compute_ops.h>
#include <cpu_ops_table.h>
#include <fp16.h>
#include <hexagon_compute_ops.h>
#include <hexagon_repack.h>
#include <quantizer.h>
#include <tensor.h>

#include <nntrainer_log.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <unordered_map>
#include <future>
#include <functional>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace nntrainer {

namespace {

using nntr_htp_bridge_upload_fn = int (*)(const void *, const void *,
                                          unsigned int, unsigned int);
using nntr_htp_bridge_gemm_q4_0_fn = int (*)(const void *, const float *,
                                             float *, unsigned int,
                                             unsigned int, unsigned int);
using nntr_htp_bridge_sgemm_fn = int (*)(const float *, const float *, float *,
                                         unsigned int, unsigned int,
                                         unsigned int, int, int);
using nntr_htp_bridge_gemm_f16w_fn = int (*)(const void *, const void *,
                                             const float *, float *,
                                             unsigned int, unsigned int,
                                             unsigned int);

using nntr_htp_bridge_resident_fn = int (*)(const void *, int);
using nntr_htp_bridge_f16w_update_fn = int (*)(const void *, const void *,
                                               unsigned int, unsigned int);
using nntr_htp_bridge_void_fn = void (*)();
using nntr_htp_bridge_upload_named_fn = int (*)(const void *, const char *,
                                                const void *, unsigned int,
                                                unsigned int,
                                                unsigned long long);
using nntr_htp_bridge_upload_named_ex_fn =
  int (*)(const void *, const char *, const void *, unsigned int, unsigned int,
          unsigned long long, int);
using nntr_htp_bridge_tile_stats_fn = void (*)(unsigned long long *,
                                               unsigned long long *, double *,
                                               double *);

struct BridgeApi {
  /** 1 if the weight is still on the DSP (kind 0 = Q4, 1 = FP16); optional */
  nntr_htp_bridge_resident_fn resident = nullptr;
  /** upload or overwrite a resident FP16 weight (LoRA factors); optional */
  nntr_htp_bridge_f16w_update_fn f16w_update = nullptr;
  /** asynchronous batch scope: begin, start queued work, wait; optional */
  nntr_htp_bridge_void_fn begin_batch = nullptr;
  nntr_htp_bridge_void_fn submit = nullptr;
  nntr_htp_bridge_void_fn end_batch = nullptr;
  /** upload keyed by weight name through the tiled-weight cache; optional */
  nntr_htp_bridge_upload_named_fn upload_named = nullptr;
  nntr_htp_bridge_tile_stats_fn tile_stats = nullptr;
  /** same, with the weight given as plain block_q4_0 (flag 1); optional */
  nntr_htp_bridge_upload_named_ex_fn upload_named_ex = nullptr;
  nntr_htp_bridge_upload_fn upload = nullptr;
  nntr_htp_bridge_gemm_q4_0_fn gemm = nullptr; /**< Q4_0 weight x FP32 act */
  nntr_htp_bridge_sgemm_fn sgemm = nullptr;    /**< general FP32 GEMM */
  nntr_htp_bridge_gemm_f16w_fn gemm_f16w = nullptr; /**< resident FP16 weight */
};

/**
 * @brief Lazily dlopen libggml-hexagon.so and dlsym the bridge entry points.
 * Cached for the process lifetime: ggml-hexagon's session (kept alive across
 * calls on its side) assumes one long-lived library handle.
 */
const BridgeApi &get_bridge_api() {
  static const BridgeApi api = [] {
    void *handle = dlopen("libggml-hexagon.so", RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
      ml_logw("HexagonComputeOps: dlopen(libggml-hexagon.so) failed: %s "
              "- all ops will fall back to CPU",
              dlerror());
      return BridgeApi{};
    }

    auto sym = [handle](const char *name) {
      void *s = dlsym(handle, name);
      if (!s) {
        std::ostringstream oss;
        oss << "HexagonComputeOps: dlsym(" << name << ") failed: " << dlerror();
        throw std::runtime_error(oss.str());
      }
      return s;
    };
    // The FP32 GEMM and the resident-weight GEMM are optional: an older
    // libggml-hexagon.so without them just leaves those ops on the CPU.
    auto sym_optional = [handle](const char *name) -> void * {
      return dlsym(handle, name);
    };

    BridgeApi a;
    a.upload = reinterpret_cast<nntr_htp_bridge_upload_fn>(
      sym("nntr_htp_bridge_upload_weight_q4x4x2"));
    a.gemm = reinterpret_cast<nntr_htp_bridge_gemm_q4_0_fn>(
      sym("nntr_htp_bridge_gemm_q4_0"));
    a.sgemm = reinterpret_cast<nntr_htp_bridge_sgemm_fn>(
      sym_optional("nntr_htp_bridge_sgemm_fp32"));
    a.gemm_f16w = reinterpret_cast<nntr_htp_bridge_gemm_f16w_fn>(
      sym_optional("nntr_htp_bridge_gemm_f16w"));
    a.resident = reinterpret_cast<nntr_htp_bridge_resident_fn>(
      sym_optional("nntr_htp_bridge_weight_resident"));
    a.f16w_update = reinterpret_cast<nntr_htp_bridge_f16w_update_fn>(
      sym_optional("nntr_htp_bridge_f16w_update"));
    a.begin_batch = reinterpret_cast<nntr_htp_bridge_void_fn>(
      sym_optional("nntr_htp_bridge_begin_batch"));
    a.submit = reinterpret_cast<nntr_htp_bridge_void_fn>(
      sym_optional("nntr_htp_bridge_submit"));
    a.end_batch = reinterpret_cast<nntr_htp_bridge_void_fn>(
      sym_optional("nntr_htp_bridge_end_batch"));
    a.upload_named = reinterpret_cast<nntr_htp_bridge_upload_named_fn>(
      sym_optional("nntr_htp_bridge_upload_weight_named"));
    a.tile_stats = reinterpret_cast<nntr_htp_bridge_tile_stats_fn>(
      sym_optional("nntr_htp_bridge_tile_cache_stats"));
    a.upload_named_ex = reinterpret_cast<nntr_htp_bridge_upload_named_ex_fn>(
      sym_optional("nntr_htp_bridge_upload_weight_named_ex"));
    return a;
  }();
  return api;
}

/** rows of a tensor with batch and channel folded in (NCHW) */
unsigned int rowsOf(const Tensor &t) {
  return t.getDim().batch() * t.getDim().channel() * t.getDim().height();
}

/**
 * HMX accumulates and returns FP16. A few layers of Qwen3 (the
 * massive-activation ffn_down outputs) exceed its range, which shows up as
 * saturated or non-finite values.
 */
bool fitsFp16(const float *d, size_t n) {
  size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
  const float32x4_t lim = vdupq_n_f32(65504.0f);
  uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
  for (; i + 16 <= n; i += 16) {
    // |x| < 65504 is false for NaN, so non-finite values fail like before
    uint32x4_t m0 = vcltq_f32(vabsq_f32(vld1q_f32(d + i)), lim);
    uint32x4_t m1 = vcltq_f32(vabsq_f32(vld1q_f32(d + i + 4)), lim);
    uint32x4_t m2 = vcltq_f32(vabsq_f32(vld1q_f32(d + i + 8)), lim);
    uint32x4_t m3 = vcltq_f32(vabsq_f32(vld1q_f32(d + i + 12)), lim);
    ok = vandq_u32(ok, vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3)));
  }
  if (vminvq_u32(ok) == 0)
    return false;
#endif
  for (; i < n; ++i)
    if (!(std::fabs(d[i]) < 65504.0f))
      return false;
  return true;
}

/** exact 64-bit hash of every byte (four independent lanes), used to tell
 * whether a small tensor changed since it was last copied to the DSP */
unsigned long long contentHash(const void *p, size_t bytes, unsigned long long seed) {
  const uint64_t *w = static_cast<const uint64_t *>(p);
  const size_t nw = bytes / 8;
  uint64_t h0 = seed, h1 = seed ^ 0x9e3779b97f4a7c15ull, h2 = seed + 0x85ebca6bull, h3 = ~seed;
  const uint64_t M = 0xff51afd7ed558ccdull;
  size_t i = 0;
  for (; i + 4 <= nw; i += 4) {
    h0 = (h0 ^ w[i]) * M; h0 ^= h0 >> 29;
    h1 = (h1 ^ w[i + 1]) * M; h1 ^= h1 >> 29;
    h2 = (h2 ^ w[i + 2]) * M; h2 ^= h2 >> 29;
    h3 = (h3 ^ w[i + 3]) * M; h3 ^= h3 >> 29;
  }
  for (; i < nw; ++i) { h0 = (h0 ^ w[i]) * M; h0 ^= h0 >> 29; }
  uint64_t h = h0 ^ (h1 * 31) ^ (h2 * 131) ^ (h3 * 1313);
  const uint8_t *tail = static_cast<const uint8_t *>(p) + nw * 8;
  for (size_t b = 0; b < bytes % 8; ++b) h = (h ^ tail[b]) * M;
  return h;
}

} // namespace

/** plain ggml block_q4_0 bytes of a [rows x cols] FP32 matrix with the blocks
 * running along cols (cols % 32 == 0): per block d = max/-8 (max = the element
 * of largest magnitude, signed), q = min(15, int(x/d + 8.5)), low nibble =
 * element j, high nibble = element j + 16, d stored as FP16. */
static void quantizeRowsQ4_0(const float *w, size_t rows, size_t cols,
                             uint8_t *out) {
  for (size_t r = 0; r < rows; ++r)
    for (size_t c0 = 0; c0 < cols; c0 += 32) {
      const float *b = w + r * cols + c0;
      float amax = 0.0f, mx = 0.0f;
      for (int i = 0; i < 32; ++i)
        if (std::fabs(b[i]) > amax) {
          amax = std::fabs(b[i]);
          mx = b[i];
        }
      const float d = mx / -8.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      uint8_t *blk = out + (r * (cols / 32) + c0 / 32) * 18;
      const uint16_t d16 = compute_fp32_to_fp16(d);
      std::memcpy(blk, &d16, 2);
      for (int j = 0; j < 16; ++j) {
        const int x0 = std::min(15, static_cast<int>(b[j] * id + 8.5f));
        const int x1 = std::min(15, static_cast<int>(b[j + 16] * id + 8.5f));
        blk[2 + j] = static_cast<uint8_t>(x0 | (x1 << 4));
      }
    }
}

/** EXPERIMENT (NNTR_BWD_REQUANT=1): round-trip the dequantized [in x out]
 * weight through Q4_0 with the blocks along `out` (the backward contraction),
 * i.e. what a Q4_0 copy of the transposed weight would hold. */
static void requantizeBlocksAlongWidth(float *d, size_t rows, size_t cols) {
  for (size_t r = 0; r < rows; ++r)
    for (size_t c0 = 0; c0 + 32 <= cols; c0 += 32) {
      float *b = d + r * cols + c0;
      float amax = 0.0f, mx = 0.0f;
      for (int i = 0; i < 32; ++i)
        if (std::fabs(b[i]) > amax) {
          amax = std::fabs(b[i]);
          mx = b[i];
        }
      const float scale = mx / -8.0f;
      const float scale16 = static_cast<float>(static_cast<_Float16>(scale));
      const float id = scale != 0.0f ? 1.0f / scale : 0.0f;
      for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(b[i] * id + 8.5f);
        q = std::min(15, std::max(0, q));
        b[i] = static_cast<float>(q - 8) * scale16;
      }
    }
}

/**
 * @brief Host staging for FP16 weight copies that the bridge may have evicted.
 *
 * Rebuilding an FP16 copy (dequantize / convert / transpose) is pure host
 * work. A training step touches the weights in the same order every time, so
 * the order of the first step is recorded and, as each copy is consumed, the
 * next few that are not resident are built on background threads. The
 * consumer then finds the staged buffer ready instead of building it inline.
 * NNTR_HEXAGON_STAGE_DEPTH (default 0 = off) is how many copies ahead.
 */
class F16Stager {
public:
  using Builder = std::function<void(std::vector<uint16_t> &)>;

  F16Stager() {
    if (const char *v = std::getenv("NNTR_HEXAGON_STAGE_DEPTH"))
      depth_ = static_cast<size_t>(std::strtoul(v, nullptr, 10));
  }

  /** @brief FP16 data for key: the staged buffer if there is one, else built
   *         here. Also records the key/builder while the order is unfrozen. */
  std::vector<uint16_t> take(const void *key, Builder build) {
    std::future<std::vector<uint16_t>> fut;
    {
      std::lock_guard<std::mutex> lk(m_);
      if (!frozen_) {
        if (index_.count(key)) {
          frozen_ = true; // first key seen twice: one full step recorded
        } else {
          index_[key] = order_.size();
          order_.push_back({key, build, {}, false});
        }
      }
      auto it = index_.find(key);
      if (it != index_.end()) {
        Entry &e = order_[it->second];
        if (e.pending) {
          e.pending = false;
          fut = std::move(e.fut);
          ++hits_;
        }
      }
    }
    if (fut.valid())
      return fut.get();
    std::vector<uint16_t> out;
    build(out);
    return out;
  }

  /** @brief key was just used: build the next not-resident copies ahead. */
  void advance(const void *key, const std::function<bool(const void *)> &res) {
    if (depth_ == 0)
      return;
    std::lock_guard<std::mutex> lk(m_);
    if (!frozen_)
      return;
    auto it = index_.find(key);
    if (it == index_.end())
      return;
    const size_t n = order_.size();
    for (size_t j = 1; j <= depth_ && j < n; ++j) {
      Entry &e = order_[(it->second + j) % n];
      if (e.pending || res(e.key))
        continue;
      e.pending = true;
      ++sched_;
      e.fut = std::async(std::launch::async, [b = e.build] {
        std::vector<uint16_t> v;
        b(v);
        return v;
      });
    }
  }

private:
  struct Entry {
    const void *key;
    Builder build;
    std::future<std::vector<uint16_t>> fut;
    bool pending;
  };
  std::mutex m_;
  std::vector<Entry> order_;
  std::unordered_map<const void *, size_t> index_;
  bool frozen_ = false;
  size_t depth_ = 0;

public:
  size_t hits_ = 0, sched_ = 0;
  bool frozen() const { return frozen_; }
};

class HexagonComputeOps : public CpuComputeOps {
public:
  /** Q4_0 GEMM for any tensor-level dot() against a Q4_0 weight. */
  bool supports_gemm_q4_0_accel_fp32() const override {
    return get_bridge_api().gemm != nullptr;
  }

  void gemm_q4_0_accel_fp32(void *matAdata, float *matBdata, float *matCdata,
                            unsigned int M, unsigned int N,
                            unsigned int K) override {
    const BridgeApi &api = get_bridge_api();
    if (api.gemm) {
      ensure_uploaded(api, matAdata, N, K);
      if (api.gemm(matAdata, matBdata, matCdata, M, N, K) == 0)
        return;
      // The bridge declines rather than crashes for shapes it cannot take
      // (e.g. more than 1024 activation rows).
      ml_logw("HexagonComputeOps::gemm_q4_0_accel_fp32: bridge declined "
              "(M=%u N=%u K=%u) - using the CPU kernel",
              M, N, K);
    }
    cpu_->gemm_q4_0_fp32(M, N, K, matBdata, K, matAdata, N, matCdata, N);
  }

  /**
   * output = input * W for a frozen Q4_0 weight. The DSP dequantizes the
   * weight to FP16 tiles and converts the FP32 activation to FP16 itself, so
   * there is none of the Q8_0 activation noise of the CPU kernel. If the
   * result leaves the FP16 range, the weight is remembered and this call and
   * every later one take the exact CPU path.
   */
  void fc_frozen(Tensor &input, Tensor &weight, Tensor &output) override {
    const BridgeApi &api = get_bridge_api();
    void *key = weight.getData();
    if (api.gemm && onDsp(weight, input, output) && !overflowed(key)) {
      const unsigned int M = rowsOf(input);
      const unsigned int K = input.width();
      const unsigned int N = output.width();
      using clk = std::chrono::steady_clock;
      static double t_up = 0, t_gemm = 0, t_fit = 0; static int n = 0;
      auto c0 = clk::now();
      ensure_uploaded(api, key, N, K, &weight.getName());
      auto c1 = clk::now();
      const int grc = api.gemm(key, input.getData<float>(), output.getData<float>(), M, N, K);
      if (const unsigned int Mp = probeRows(M)) {
        probeScratch().resize(static_cast<size_t>(Mp) * N);
        api.gemm(key, input.getData<float>(), probeScratch().data(), Mp, N, K);
      }
      auto c2 = clk::now();
      if (grc == 0) {
        const bool fits = fitsFp16(output.getData<float>(), output.size());
        auto c3 = clk::now();
        t_up += std::chrono::duration<double>(c1 - c0).count();
        t_gemm += std::chrono::duration<double>(c2 - c1).count();
        t_fit += std::chrono::duration<double>(c3 - c2).count();
        if (++n % 1000 == 0)
          std::fprintf(stderr, "FCFWD n=%d ensure %.2f gemm-call %.2f fp16-scan %.2f s\n", n, t_up, t_gemm, t_fit);
        if (fits)
          return;
        if (streamOnly())
          throw std::runtime_error(
            "HexagonComputeOps: FP16 overflow on weight " + weight.getName() +
            " in NNTR_STREAM_ONLY mode (no host copy for the CPU fallback): "
            "add it to NNTR_STREAM_KEEP");
        mark_overflowed(key);
        std::fprintf(stderr, "FP16OVERFLOW %s\n", weight.getName().c_str());
        ml_logw("HexagonComputeOps::fc_frozen: FP16 overflow, this weight now "
                "runs on the CPU");
      } else {
        ml_logw("HexagonComputeOps::fc_frozen: bridge declined (M=%u N=%u "
                "K=%u) - using the CPU path",
                M, N, K);
      }
    }
    CpuComputeOps::fc_frozen(input, weight, output);
  }

  /**
   * dx = dy * W^T against a resident FP16 copy of the dequantized weight:
   * nntrainer's [in x out] weight layout is exactly the DSP's [rows x cols]
   * layout for this product, so no transpose is needed. Weights whose forward
   * overflowed FP16 stay on the CPU.
   */
  void fc_frozen_dgrad(const Tensor &dy, Tensor &weight, Tensor &dx) override {
    const BridgeApi &api = get_bridge_api();
    void *key = weight.getData();
    if (bwdQ4Enabled() && api.gemm && api.upload_named_ex && api.resident &&
        onDsp(weight, dy, dx) && !overflowed(key)) {
      const unsigned int M = rowsOf(dy);
      const unsigned int N_out = dy.width();
      const unsigned int K_in = dx.width();
      if (M <= 1024 && N_out % 256 == 0 && K_in % 32 == 0) {
        const void *tkey = static_cast<const char *>(key) + 3;
        if (ensureUploadedT(api, tkey, weight, K_in, N_out) &&
            api.gemm(tkey, dy.getData<float>(), dx.getData<float>(), M, K_in,
                     N_out) == 0)
          return;
        ml_logw("HexagonComputeOps::fc_frozen_dgrad: transposed Q4 path failed "
                "(M=%u in=%u out=%u) - using the FP16 copy",
                M, K_in, N_out);
      }
    }
    if (api.gemm_f16w && onDsp(weight, dy, dx) && !overflowed(key)) {
      const unsigned int M = rowsOf(dy);
      const unsigned int N_out = dy.width();
      const unsigned int K_in = dx.width();

      std::vector<uint16_t> w16;
      const auto tq0 = std::chrono::steady_clock::now();
      if (!has_f16_copy(key)) {
        const Tensor *wp = &weight;
        w16 = stager_.take(key, [wp, K_in, N_out](std::vector<uint16_t> &out) {
          Tensor w = Quantization::createQuantizer(QScheme::Q4_0)
                       ->dequantize(*wp, Tdatatype::FP32);
          float *wd = w.getData<float>();
          static const bool requant = [] {
            const char *v = std::getenv("NNTR_BWD_REQUANT");
            return v != nullptr && v[0] == '1';
          }();
          if (requant)
            requantizeBlocksAlongWidth(wd, K_in, N_out);
          out.resize(static_cast<size_t>(K_in) * N_out);
          for (size_t i = 0; i < out.size(); ++i)
            out[i] = compute_fp32_to_fp16(wd[i]);
        });
      }
      const auto tq1 = std::chrono::steady_clock::now();
      const int rc =
        api.gemm_f16w(key, w16.empty() ? nullptr : w16.data(),
                      dy.getData<float>(), dx.getData<float>(), M, K_in, N_out);
      { // scratch timing
        static double tk = 0, tb = 0;
        static int n = 0, nb = 0;
        const auto tq2 = std::chrono::steady_clock::now();
        tk += std::chrono::duration<double>(tq1 - tq0).count();
        tb += std::chrono::duration<double>(tq2 - tq1).count();
        nb += !w16.empty();
        if (++n % 40 == 0)
          fprintf(stderr,
                  "DGRAD n=%d built=%d take=%.2f bridge=%.2f s stage: "
                  "frozen=%d sched=%zu hits=%zu\n",
                  n, nb, tk, tb, (int)stager_.frozen(), stager_.sched_,
                  stager_.hits_);
      }
      if (rc == 0) {
        mark_f16_copy(key);
        stager_.advance(key, [this](const void *k) { return has_f16_copy(k); });
        return;
      }
      ml_logw("HexagonComputeOps::fc_frozen_dgrad: bridge failed (rc=%d) - "
              "using the CPU path",
              rc);
    }
    CpuComputeOps::fc_frozen_dgrad(dy, weight, dx);
  }

  /**
   * LoRA factors on the DSP. A and B are tiny FP32 matrices that the
   * optimizer changes every step, so each lora_fwd() refreshes four FP16
   * copies on the DSP (scale folded in): s*A^T and B^T for the forward
   * products, A and s*B for the backward ones. The backward calls rely on the
   * copies of the preceding forward. Any failure, a shape the DSP cannot take
   * or a result outside the FP16 range falls back to the CPU product.
   * NNTR_HEXAGON_LORA=0 disables.
   */
  void lora_fwd(const Tensor &x, const Tensor &A, const Tensor &B, float scale,
                Tensor &tmp, Tensor &out) override {
    const BridgeApi &api = get_bridge_api();
    if (loraOnDsp(api, x, A, B, tmp, out)) {
      const unsigned int M = rowsOf(x), in = A.height(), r = A.width(),
                         n_out = B.width();
      const char *ka = reinterpret_cast<const char *>(A.getData());
      const char *kb = reinterpret_cast<const char *>(B.getData());
      if (loraRefresh(api, A, B, scale) &&
          api.gemm_f16w(ka + 1, nullptr, x.getData<float>(), tmp.getData<float>(),
                        M, r, in) == 0 &&
          fitsFp16(tmp.getData<float>(), tmp.size()) &&
          api.gemm_f16w(kb + 1, nullptr, tmp.getData<float>(),
                        out.getData<float>(), M, n_out, r) == 0) {
        if (const unsigned int Mp = probeRows(M)) {
          probeScratch().resize(static_cast<size_t>(Mp) * std::max(r, n_out));
          api.gemm_f16w(ka + 1, nullptr, x.getData<float>(), probeScratch().data(), Mp, r, in);
          api.gemm_f16w(kb + 1, nullptr, tmp.getData<float>(), probeScratch().data(), Mp, n_out, r);
        }
        return;
      }
      ml_logw("HexagonComputeOps::lora_fwd: DSP path failed (M=%u in=%u "
              "out=%u) - using the CPU product",
              M, in, n_out);
      forgetLora(kb + 2);
    }
    CpuComputeOps::lora_fwd(x, A, B, scale, tmp, out);
  }

  /**
   * Fused forward of a LoRA layer: the frozen Q4 product and x*A both read only
   * x, so they are queued together and flushed once; tmp*B follows once tmp is
   * back. Two round trips instead of three, same kernels and inputs as
   * fc_frozen() + lora_fwd(), so results are identical. NNTR_FUSED_LORA=1
   * enables; any condition the separate path would handle differently (probe,
   * overflow, a declined call) returns false and the caller runs it.
   */
  bool fc_frozen_lora_fwd(Tensor &input, Tensor &weight, const Tensor &A,
                          const Tensor &B, float scale, Tensor &hidden,
                          Tensor &tmp, Tensor &out) override {
    static const bool on = [] {
      const char *v = std::getenv("NNTR_FUSED_LORA");
      return v != nullptr && v[0] == '1' && std::getenv("NNTR_M_PROBE") == nullptr;
    }();
    const BridgeApi &api = get_bridge_api();
    void *key = weight.getData();
    if (!on || !async_supported() || !api.gemm || !onDsp(weight, input, hidden) ||
        overflowed(key) || !loraOnDsp(api, input, A, B, tmp, out))
      return false;
    const unsigned int M = rowsOf(input), K = input.width(), N = hidden.width();
    const unsigned int in = A.height(), r = A.width(), n_out = B.width();
    const char *ka = reinterpret_cast<const char *>(A.getData());
    const char *kb = reinterpret_cast<const char *>(B.getData());
    ensure_uploaded(api, key, N, K, &weight.getName());
    if (!loraRefresh(api, A, B, scale))
      return false;
    api.begin_batch();
    const int g1 = api.gemm(key, input.getData<float>(), hidden.getData<float>(), M, N, K);
    const int g2 = api.gemm_f16w(ka + 1, nullptr, input.getData<float>(), tmp.getData<float>(), M, r, in);
    api.end_batch();
    if (g1 != 0 || g2 != 0)
      return false;
    if (!fitsFp16(hidden.getData<float>(), hidden.size()) ||
        !fitsFp16(tmp.getData<float>(), tmp.size()))
      return false; // the separate path decides: overflow marking, CPU fallback
    if (api.gemm_f16w(kb + 1, nullptr, tmp.getData<float>(), out.getData<float>(),
                      M, n_out, r) != 0) {
      forgetLora(kb + 2);
      return false;
    }
    return true;
  }

  void lora_dtmp(const Tensor &dy, const Tensor &B, float scale,
                 Tensor &dtmp) override {
    const BridgeApi &api = get_bridge_api();
    const char *kb = reinterpret_cast<const char *>(B.getData());
    if (loraResident(api, kb + 2, scale) && dy.getDataType() == Tdatatype::FP32 &&
        dtmp.getDataType() == Tdatatype::FP32 && rowsOf(dy) <= 1024 &&
        api.gemm_f16w(kb + 2, nullptr, dy.getData<float>(),
                      dtmp.getData<float>(), rowsOf(dy), B.height(),
                      B.width()) == 0)
      return;
    CpuComputeOps::lora_dtmp(dy, B, scale, dtmp);
  }

  void lora_dx(const Tensor &dtmp, const Tensor &A, Tensor &dx) override {
    const BridgeApi &api = get_bridge_api();
    const char *ka = reinterpret_cast<const char *>(A.getData());
    const unsigned int M = rowsOf(dtmp);
    if (api.gemm_f16w && api.resident && api.resident(ka + 2, 1) &&
        dtmp.getDataType() == Tdatatype::FP32 &&
        dx.getDataType() == Tdatatype::FP32 && M <= 1024 &&
        dx.width() == A.height()) {
      thread_local std::vector<float> acc;
      acc.resize(static_cast<size_t>(M) * dx.width());
      if (api.gemm_f16w(ka + 2, nullptr, dtmp.getData<float>(), acc.data(), M,
                        A.height(), A.width()) == 0) {
        float *d = dx.getData<float>();
        for (size_t i = 0; i < acc.size(); ++i)
          d[i] += acc[i];
        return;
      }
    }
    CpuComputeOps::lora_dx(dtmp, A, dx);
  }

  /** deferred form of lora_dx(): queue dtmp * A^T into acc inside an open
   *  async scope; the caller adds acc to dx after async_end() */
  bool lora_dx_queue(const Tensor &dtmp, const Tensor &A, float *acc) override {
    const BridgeApi &api = get_bridge_api();
    const char *ka = reinterpret_cast<const char *>(A.getData());
    const unsigned int M = rowsOf(dtmp);
    if (api.gemm_f16w && api.resident && api.resident(ka + 2, 1) &&
        dtmp.getDataType() == Tdatatype::FP32 && M <= 1024 && M >= 1)
      return api.gemm_f16w(ka + 2, nullptr, dtmp.getData<float>(), acc, M,
                           A.height(), A.width()) == 0;
    return false;
  }

  /**
   * Asynchronous scope over the bridge's op batch: whole-ops called inside
   * queue their DSP work (outputs deferred), async_submit() starts it, and
   * async_end() waits and copies the outputs back. NNTR_HEXAGON_ASYNC=0
   * disables.
   */
  bool async_supported() const override {
    static const bool on = [] {
      const char *v = std::getenv("NNTR_HEXAGON_ASYNC");
      return !(v != nullptr && v[0] == '0');
    }();
    const BridgeApi &api = get_bridge_api();
    return on && api.gemm_f16w && api.begin_batch && api.submit &&
           api.end_batch;
  }
  void async_begin() override { get_bridge_api().begin_batch(); }
  void async_submit() override { get_bridge_api().submit(); }
  void async_end() override { get_bridge_api().end_batch(); }

  /**
   * logits = input * W^T for a frozen FP32 weight stored [out x in] (tied
   * embedding / lm_head: 151936 x 1024). The weight is far larger than one
   * bridge arena, so it is uploaded as FP16 row chunks and the product is
   * computed chunk by chunk; each chunk's [M x chunk] result is scattered
   * into its columns of the output. NNTR_HEXAGON_NT=0 disables, and any
   * bridge failure falls back to the exact CPU product.
   */
  void fc_frozen_nt(Tensor &input, Tensor &weight, Tensor &output) override {
    const BridgeApi &api = get_bridge_api();
    const unsigned int M = rowsOf(input);
    const unsigned int K = input.width();
    const unsigned int N = output.width();
    if (weight.getDataType() == Tdatatype::Q4_0) {
      static bool once = false;
      if (!once) {
        once = true;
        std::fprintf(stderr,
                     "LMQ4 fwd (hexagon ops): gemm=%d upload_ex=%d resident=%d "
                     "in=%d out=%d M=%u K=%u N=%u streamOnly=%d\n",
                     api.gemm != nullptr, api.upload_named_ex != nullptr,
                     api.resident != nullptr,
                     static_cast<int>(input.getDataType()),
                     static_cast<int>(output.getDataType()), M, K, N,
                     static_cast<int>(streamOnly()));
      }
      // plain Q4_0 tied table [N rows x K]: one frozen-weight GEMM on the DSP,
      // the table streams through the tile cache like any other weight
      // the bridge takes at most 16K weight rows (and one arena) per weight, so
      // the table is split along the vocabulary into named chunks
      if (api.gemm && api.upload_named_ex && api.resident &&
          input.getDataType() == Tdatatype::FP32 &&
          output.getDataType() == Tdatatype::FP32 && M >= 1 && M <= 1024 &&
          K % 256 == 0 && N % 32 == 0) {
        // fewer than 32 rows would take the DSP's int8-activation (W4A8) HVX
        // kernel; zero-pad to a full tile so the FP16 HMX path runs instead
        const unsigned int Mp = std::max(M, 32u);
        lm_in_.assign(static_cast<size_t>(Mp) * K, 0.0f);
        std::memcpy(lm_in_.data(), input.getData<float>(),
                    static_cast<size_t>(M) * K * sizeof(float));
        const uint8_t *raw = reinterpret_cast<const uint8_t *>(weight.getData());
        const size_t rowB = static_cast<size_t>(K / 32) * 18;
        const unsigned int chunkN = 16384;
        bool ok = true;
        unsigned int idx = 0;
        for (unsigned int c0 = 0; c0 < N && ok; c0 += chunkN, ++idx) {
          const unsigned int nc = std::min(chunkN, N - c0);
          const void *ckey =
            reinterpret_cast<const char *>(weight.getData()) + 16 + idx;
          ok = ensureUploadedPlain(api, ckey,
                                   weight.getName() + ".lmF" + std::to_string(idx),
                                   raw + static_cast<size_t>(c0) * rowB, nc, K);
          if (!ok)
            break;
          lm_out_.resize(static_cast<size_t>(Mp) * nc);
          ok = api.gemm(ckey, lm_in_.data(), lm_out_.data(), Mp, nc, K) == 0;
          if (!ok)
            break;
          for (unsigned int m = 0; m < M; ++m)
            std::memcpy(output.getData<float>() + static_cast<size_t>(m) * N + c0,
                        lm_out_.data() + static_cast<size_t>(m) * nc,
                        static_cast<size_t>(nc) * sizeof(float));
        }
        if (ok && fitsFp16(output.getData<float>(), static_cast<size_t>(M) * N))
          return;
      }
      if (streamOnly())
        throw std::runtime_error(
          "HexagonComputeOps: Q4_0 lm_head forward failed on the DSP in "
          "NNTR_STREAM_ONLY mode");
      std::fprintf(stderr, "LMQ4 fwd: DSP path failed, CPU fallback (M=%u N=%u K=%u)\n", M, N, K);
      ml_logw("HexagonComputeOps::fc_frozen_nt: Q4_0 DSP path unavailable "
              "(M=%u N=%u K=%u) - using the CPU",
              M, N, K);
      CpuComputeOps::fc_frozen_nt(input, weight, output);
      return;
    }
    if (api.gemm_f16w && ntOnDsp(weight, input, output, M, K, N)) {
      std::lock_guard<std::mutex> lk(nt_mtx_);
      const float *w = weight.getData<float>();
      const unsigned int chunk = ntChunk();
      const char *base = reinterpret_cast<const char *>(weight.getData());
      bool ok = true;
      unsigned int idx = 0;
      for (unsigned int c0 = 0; c0 < N && ok; c0 += chunk, ++idx) {
        const unsigned int nc = std::min(chunk, N - c0);
        const void *key = base + 1 + idx;
        std::vector<uint16_t> w16;
        const auto tt0 = std::chrono::steady_clock::now();
        struct TT { std::chrono::steady_clock::time_point t0; const char *nm; ~TT() {
          static double a = 0; static int n = 0;
          a += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (++n % 10 == 0) fprintf(stderr, "%s take n=%d total=%.2f s\n", nm, n, a); } } tt{tt0, "NTFWD"};
        if (!has_f16_copy(key)) {
          const float *src = w + static_cast<size_t>(c0) * K;
          w16 = stager_.take(key, [src, nc, K](std::vector<uint16_t> &out) {
            out.resize(static_cast<size_t>(nc) * K);
            for (size_t i = 0; i < out.size(); ++i)
              out[i] = compute_fp32_to_fp16(src[i]);
          });
        }
        nt_tmp_.resize(static_cast<size_t>(M) * nc);
        const auto tb0 = std::chrono::steady_clock::now();
        ok =
          api.gemm_f16w(key, w16.empty() ? nullptr : w16.data(),
                        input.getData<float>(), nt_tmp_.data(), M, nc, K) == 0;
        {
          static double tb = 0;
          static int n = 0;
          tb += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              tb0).count();
          if (++n % 2 == 0)
            fprintf(stderr, "NTFWD n=%d bridge=%.2f s\n", n, tb);
        }
        if (!ok)
          break;
        mark_f16_copy(key);
        stager_.advance(key, [this](const void *k) { return has_f16_copy(k); });
        float *out = output.getData<float>();
        for (unsigned int m = 0; m < M; ++m)
          std::memcpy(out + static_cast<size_t>(m) * N + c0,
                      nt_tmp_.data() + static_cast<size_t>(m) * nc,
                      sizeof(float) * nc);
      }
      if (ok) {
        if (ntCheck())
          ntCheckForward(input, weight, output, M, K, N);
        return;
      }
      ml_logw("HexagonComputeOps::fc_frozen_nt: bridge failed (M=%u N=%u K=%u)"
              " - using the CPU path",
              M, N, K);
    }
    CpuComputeOps::fc_frozen_nt(input, weight, output);
  }

  /**
   * dx = dy * W for the same weight: a sum over the vocabulary, done as one
   * product per chunk against a resident FP16 copy of that chunk transposed
   * to [in x chunk]. dy is scaled by a power of two before the FP16 conversion
   * (softmax gradients are tiny and would flush to zero) and the result is
   * scaled back exactly.
   */
  void fc_frozen_nt_dgrad(const Tensor &dy, Tensor &weight,
                          Tensor &dx) override {
    if (weight.getDataType() == Tdatatype::Q4_0) {
      static bool once = false;
      if (!once) {
        once = true;
        std::fprintf(stderr, "LMQ4 bwd (hexagon ops) entered\n");
      }
      if (lmQ4Dgrad(get_bridge_api(), dy, weight, dx))
        return;
      if (streamOnly())
        throw std::runtime_error(
          "HexagonComputeOps: Q4_0 lm_head backward failed on the DSP in "
          "NNTR_STREAM_ONLY mode");
      std::fprintf(stderr, "LMQ4 bwd: DSP path failed, CPU fallback\n");
      ml_logw("HexagonComputeOps::fc_frozen_nt_dgrad: Q4_0 DSP path "
              "unavailable - using the CPU");
      CpuComputeOps::fc_frozen_nt_dgrad(dy, weight, dx);
      return;
    }

    const BridgeApi &api = get_bridge_api();
    const unsigned int M = rowsOf(dy);
    const unsigned int N = dy.width();
    const unsigned int K = dx.width(); /* hidden size */
    if (api.gemm_f16w && ntOnDsp(weight, dx, dy, M, K, N)) {
      std::lock_guard<std::mutex> lk(nt_mtx_);
      const float *w = weight.getData<float>();
      const float *g = dy.getData<float>();
      const unsigned int chunk = ntBackChunk();
      const char *base = reinterpret_cast<const char *>(weight.getData());

      float maxabs = 0.0f;
      const size_t total = static_cast<size_t>(M) * N;
      for (size_t i = 0; i < total; ++i)
        maxabs = std::max(maxabs, std::fabs(g[i]));
      float *out = dx.getData<float>();
      if (std::isfinite(maxabs) && maxabs == 0.0f) {
        std::memset(out, 0, sizeof(float) * static_cast<size_t>(M) * K);
        return;
      }
      if (std::isfinite(maxabs)) {
        const int e = static_cast<int>(std::floor(std::log2(8.0f / maxabs)));
        const float scale = std::ldexp(1.0f, e);
        const float inv = std::ldexp(1.0f, -e);

        bool ok = true;
        unsigned int idx = 0;
        std::vector<float> acc(static_cast<size_t>(M) * K, 0.0f);
        for (unsigned int c0 = 0; c0 < N && ok; c0 += chunk, ++idx) {
          const unsigned int nc = std::min(chunk, N - c0);
          const void *key = base + 1000 + idx;
          std::vector<uint16_t> w16;
          const auto tt0 = std::chrono::steady_clock::now();
          if (!has_f16_copy(key)) {
            w16 = stager_.take(key, [w, c0, nc, K](std::vector<uint16_t> &out) {
              out.resize(static_cast<size_t>(K) * nc);
              for (unsigned int j = 0; j < nc; ++j) {
                const float *row = w + static_cast<size_t>(c0 + j) * K;
                for (unsigned int h = 0; h < K; ++h)
                  out[static_cast<size_t>(h) * nc + j] =
                    compute_fp32_to_fp16(row[h]);
              }
            });
          }
          {
            static double a = 0;
            static int n = 0;
            a += std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - tt0).count();
            if (++n % 10 == 0)
              fprintf(stderr, "NTBWD take n=%d total=%.2f s\n", n, a);
          }
          nt_tmp_.resize(static_cast<size_t>(M) * nc);
          for (unsigned int m = 0; m < M; ++m) {
            const float *src = g + static_cast<size_t>(m) * N + c0;
            float *dst = nt_tmp_.data() + static_cast<size_t>(m) * nc;
            for (unsigned int j = 0; j < nc; ++j)
              dst[j] = src[j] * scale;
          }
          nt_out_.resize(static_cast<size_t>(M) * K);
          const auto tb0 = std::chrono::steady_clock::now();
          ok = api.gemm_f16w(key, w16.empty() ? nullptr : w16.data(),
                             nt_tmp_.data(), nt_out_.data(), M, K, nc) == 0;
          {
            static double tb = 0;
            static int n = 0;
            tb += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - tb0).count();
            if (++n % 4 == 0)
              fprintf(stderr, "NTBWD n=%d bridge=%.2f s\n", n, tb);
          }
          if (!ok)
            break;
          mark_f16_copy(key);
          stager_.advance(key,
                          [this](const void *k) { return has_f16_copy(k); });
          for (size_t i = 0; i < acc.size(); ++i)
            acc[i] += nt_out_[i];
        }
        if (ok) {
          for (size_t i = 0; i < acc.size(); ++i)
            out[i] = acc[i] * inv;
          if (ntCheck())
            ntCheckBackward(dy, weight, dx, M, K, N);
          return;
        }
        ml_logw("HexagonComputeOps::fc_frozen_nt_dgrad: bridge failed (M=%u "
                "N=%u K=%u) - using the CPU path",
                M, N, K);
      }
    }
    CpuComputeOps::fc_frozen_nt_dgrad(dy, weight, dx);
  }

  /**
   * FP32 GEMM, used by the large training matmuls that have no quantized
   * weight (alpha = 1, beta = 0, tight leading dimensions). Skinny GEMMs
   * (LoRA rank-sized N or K) are dispatch-bound and the DSP MUL_MAT path
   * hangs on them, so they stay on the CPU. NNTR_HEXAGON_SGEMM_MIN_DIM
   * overrides the threshold.
   */
  void sgemm_fp32(const unsigned int TStorageOrder, bool TransA, bool TransB,
                  const unsigned int M, const unsigned int N,
                  const unsigned int K, const float alpha, const float *A,
                  const unsigned int lda, const float *B,
                  const unsigned int ldb, const float beta, float *C,
                  const unsigned int ldc) override {
    const BridgeApi &api = get_bridge_api();
    static const unsigned int min_dim = [] {
      const char *v = std::getenv("NNTR_HEXAGON_SGEMM_MIN_DIM");
      return v ? static_cast<unsigned int>(std::strtoul(v, nullptr, 10)) : 64u;
    }();
    const bool big_enough = M >= min_dim && N >= min_dim && K >= min_dim;
    const bool tight = (TransA ? lda == M : lda == K) &&
                       (TransB ? ldb == K : ldb == N) && ldc == N;
    if (api.sgemm && big_enough && tight && alpha == 1.0f && beta == 0.0f) {
      const int rc =
        api.sgemm(A, B, C, M, N, K, TransA ? 1 : 0, TransB ? 1 : 0);
      if (rc == 0)
        return;
      ml_logw("HexagonComputeOps::sgemm_fp32: bridge failed (rc=%d, M=%u N=%u "
              "K=%u) - using the CPU",
              rc, M, N, K);
    }
    cpu_->sgemm_fp32(TStorageOrder, TransA, TransB, M, N, K, alpha, A, lda, B,
                     ldb, beta, C, ldc);
  }

private:
  /** NNTR_STREAM_ONLY=1: the host holds no Q4 weight bytes (see
   * layer_devel.h); weights come from the tile cache only, and anything that
   * would read the host copy must fail loudly instead of using zeros. */
  static bool streamOnly() {
    static const bool on = [] {
      const char *v = std::getenv("NNTR_STREAM_ONLY");
      return v != nullptr && v[0] == '1';
    }();
    return on;
  }
  static constexpr unsigned long long kTrustHash = ~0ull;

  static bool bwdQ4Enabled() {
    static const bool on = [] {
      const char *v = std::getenv("NNTR_BWD_Q4");
      return v != nullptr && v[0] == '1';
    }();
    return on;
  }

  /** one plain-Q4_0 row of K values to FP32 */
  static void plainQ4Row(const uint8_t *row, unsigned int K, float *out) {
    for (unsigned int b = 0; b < K / 32; ++b) {
      const uint8_t *blk = row + static_cast<size_t>(b) * 18;
      uint16_t h;
      std::memcpy(&h, blk, 2);
      const float d = compute_fp16_to_fp32(h);
      for (int j = 0; j < 16; ++j) {
        out[b * 32 + j] = static_cast<float>((blk[2 + j] & 0x0F) - 8) * d;
        out[b * 32 + j + 16] = static_cast<float>((blk[2 + j] >> 4) - 8) * d;
      }
    }
  }

  /** Transposed requantized plain Q4_0 of vocabulary rows [c0, c0 + cols) of
   * the table: output rows = the K hidden features, reduction = the vocabulary
   * (blocks of 32 consecutive vocabulary entries); rows past N are zero. Built
   * 32 vocabulary rows at a time so no full FP32 copy of the table exists. */
  static void buildLmTChunk(const Tensor &weight, unsigned int N,
                            unsigned int K, unsigned int c0, unsigned int cols,
                            std::vector<uint8_t> &out) {
    const uint8_t *w = reinterpret_cast<const uint8_t *>(weight.getData());
    const size_t rowB = static_cast<size_t>(K / 32) * 18;
    const unsigned int bpr = cols / 32;
    out.assign(static_cast<size_t>(K) * bpr * 18, 0);
    std::vector<float> rows32(static_cast<size_t>(32) * K), tr(static_cast<size_t>(K) * 32);
    std::vector<uint8_t> blocks(static_cast<size_t>(K) * 18);
    for (unsigned int g = 0; g < bpr; ++g) {
      for (unsigned int j = 0; j < 32; ++j) {
        const size_t v = static_cast<size_t>(c0) + g * 32 + j;
        if (v < N)
          plainQ4Row(w + v * rowB, K, rows32.data() + static_cast<size_t>(j) * K);
        else
          std::fill_n(rows32.data() + static_cast<size_t>(j) * K, K, 0.0f);
      }
      for (unsigned int r = 0; r < K; ++r)
        for (unsigned int j = 0; j < 32; ++j)
          tr[static_cast<size_t>(r) * 32 + j] = rows32[static_cast<size_t>(j) * K + r];
      quantizeRowsQ4_0(tr.data(), K, 32, blocks.data());
      for (unsigned int r = 0; r < K; ++r)
        std::memcpy(out.data() + (static_cast<size_t>(r) * bpr + g) * 18,
                    blocks.data() + static_cast<size_t>(r) * 18, 18);
    }
  }

  /** dx = dy * W for the plain Q4_0 table, on the DSP: the table's transposed
   * requantized copy is split along the vocabulary into chunks (the DSP tile
   * for the reduction has to fit VTCM), each a named resident weight; rows are
   * padded to a full 32-row tile so the FP16 HMX path runs. */
  bool lmQ4Dgrad(const BridgeApi &api, const Tensor &dy, Tensor &weight,
                 Tensor &dx) {
    if (!(api.gemm && api.upload_named_ex && api.resident) ||
        dy.getDataType() != Tdatatype::FP32 ||
        dx.getDataType() != Tdatatype::FP32)
      return false;
    const unsigned int M = rowsOf(dy);
    const unsigned int N = dy.width();
    const unsigned int K = dx.width();
    if (K % 32 != 0 || M < 1 || M > 1024)
      return false;
    const unsigned int units = (N + 255) / 256; // vocabulary padded to 256
    unsigned int nch = (units + 127) / 128;     // <= 32768 vocabulary per chunk
    while (nch <= units && units % nch != 0)
      ++nch;
    if (nch > units)
      return false;
    const unsigned int cols = (units / nch) * 256;
    using clk = std::chrono::steady_clock;
    static double t_up = 0, t_pad = 0, t_gemm = 0, t_acc = 0; static int calls = 0;
    auto tnow = [] { return clk::now(); };
    auto sec = [](clk::time_point x, clk::time_point y) { return std::chrono::duration<double>(y - x).count(); };
    const unsigned int Mp = std::max(M, 32u);
    lm_out_.assign(static_cast<size_t>(Mp) * K, 0.0f);
    std::vector<float> acc(static_cast<size_t>(M) * K, 0.0f);
    std::vector<uint8_t> plain;
    for (unsigned int c = 0; c < nch; ++c) {
      const unsigned int c0 = c * cols;
      const void *tkey = reinterpret_cast<const char *>(weight.getData()) + 64 + c;
      auto q0 = tnow();
      {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!(uploadedT_.count(tkey) && api.resident(tkey, 0) != 0)) {
          const std::string name = weight.getName() + ".lmT" + std::to_string(c);
          const size_t nbytes = static_cast<size_t>(K) * (cols / 32) * 18;
          const unsigned long long fp =
            streamOnly() ? kTrustHash
                         : (weightFingerprint(weight.getData(), nbytes) ^
                            (0x7f4a7c15ull * (c + 1)));
          if (api.upload_named_ex(tkey, name.c_str(), nullptr, K, cols, fp, 1) !=
              0) {
            if (streamOnly())
              throw std::runtime_error(
                "HexagonComputeOps: NNTR_STREAM_ONLY but " + name +
                " is not in the tile cache (run once without NNTR_STREAM_ONLY)");
            buildLmTChunk(weight, N, K, c0, cols, plain);
            if (api.upload_named_ex(tkey, name.c_str(), plain.data(), K, cols,
                                    fp, 1) != 0)
              return false;
          }
          uploadedT_.insert(tkey);
        }
      }
      auto q1 = tnow();
      lm_in_.assign(static_cast<size_t>(Mp) * cols, 0.0f);
      for (unsigned int m = 0; m < M; ++m) {
        const float *src = dy.getData<float>() + static_cast<size_t>(m) * N;
        const unsigned int n1 = std::min(N, c0 + cols);
        if (n1 > c0)
          std::memcpy(lm_in_.data() + static_cast<size_t>(m) * cols, src + c0,
                      static_cast<size_t>(n1 - c0) * sizeof(float));
      }
      auto q2 = tnow();
      if (api.gemm(tkey, lm_in_.data(), lm_out_.data(), Mp, K, cols) != 0)
        return false;
      auto q3 = tnow();
      for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i)
        acc[i] += lm_out_[i];
      auto q4 = tnow();
      t_up += sec(q0, q1); t_pad += sec(q1, q2); t_gemm += sec(q2, q3); t_acc += sec(q3, q4);
    }
    if (++calls <= 3 || calls % 20 == 0)
      std::fprintf(stderr, "LMQ4BWD n=%d upload %.2f pad %.2f gemm %.2f acc %.2f s\n", calls, t_up, t_pad, t_gemm, t_acc);
    if (!fitsFp16(acc.data(), acc.size()))
      return false;
    std::memcpy(dx.getData<float>(), acc.data(), acc.size() * sizeof(float));
    return true;
  }

  /** Upload a plain Q4_0 block of N rows x K as it is stored (no repack on the
   * host) under `key`; the bridge tiles it, or takes the tiled bytes from the
   * cache. */
  bool ensureUploadedPlain(const BridgeApi &api, const void *key,
                           const std::string &name, const void *data,
                           unsigned int N, unsigned int K) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (uploaded_.count(key) && api.resident(key, 0) != 0)
      return true;
    const size_t nbytes = static_cast<size_t>(N) * (K / 32) * 18;
    const unsigned long long fp =
      streamOnly() ? kTrustHash : weightFingerprint(data, nbytes);
    if (api.upload_named_ex(key, name.c_str(), nullptr, N, K, fp, 1) == 0) {
      uploaded_.insert(key);
      return true;
    }
    if (streamOnly())
      throw std::runtime_error("HexagonComputeOps: NNTR_STREAM_ONLY but " + name +
                               " is not in the tile cache (run once without "
                               "NNTR_STREAM_ONLY to fill it)");
    if (api.upload_named_ex(key, name.c_str(), data, N, K, fp, 1) != 0)
      return false;
    uploaded_.insert(key);
    return true;
  }

  /** Upload the requantized TRANSPOSED Q4_0 copy of a frozen weight under
   * key+3 (rows = in features, reduction = out features). The tiled bytes come
   * from the cache when it has them; otherwise the forward weight is
   * dequantized, requantized with its blocks along the output dimension, and
   * handed to the bridge as plain Q4_0. */
  bool ensureUploadedT(const BridgeApi &api, const void *tkey, Tensor &weight,
                       unsigned int rows, unsigned int cols) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (uploadedT_.count(tkey) && api.resident(tkey, 0) != 0)
      return true;
    const size_t nbytes = static_cast<size_t>(rows) * (cols / 32) * 18;
    const std::string name = weight.getName() + ".T";
    const unsigned long long fp =
      streamOnly() ? kTrustHash
                   : (weightFingerprint(weight.getData(), nbytes) ^ 0x5bd1e995ull);
    if (api.upload_named_ex(tkey, name.c_str(), nullptr, rows, cols, fp, 1) ==
        0) {
      uploadedT_.insert(tkey);
      return true;
    }
    if (streamOnly())
      throw std::runtime_error(
        "HexagonComputeOps: NNTR_STREAM_ONLY but transposed weight " + name +
        " is not in the tile cache");
    Tensor w = Quantization::createQuantizer(QScheme::Q4_0)
                 ->dequantize(weight, Tdatatype::FP32);
    std::vector<uint8_t> plain(nbytes);
    quantizeRowsQ4_0(w.getData<float>(), rows, cols, plain.data());
    if (api.upload_named_ex(tkey, name.c_str(), plain.data(), rows, cols, fp,
                            1) != 0)
      return false;
    uploadedT_.insert(tkey);
    return true;
  }

  static bool loraEnabled() {
    static const bool on = [] {
      const char *v = std::getenv("NNTR_HEXAGON_LORA");
      return !(v != nullptr && v[0] == '0');
    }();
    return on;
  }

  /** FP32 factors with shapes the DSP f16 GEMM takes (multiples of 32) */
  bool loraOnDsp(const BridgeApi &api, const Tensor &x, const Tensor &A,
                 const Tensor &B, const Tensor &tmp, const Tensor &out) const {
    const unsigned int rows = rowsOf(x);
    return loraEnabled() && api.gemm_f16w && api.f16w_update &&
           x.getDataType() == Tdatatype::FP32 &&
           A.getDataType() == Tdatatype::FP32 &&
           B.getDataType() == Tdatatype::FP32 &&
           tmp.getDataType() == Tdatatype::FP32 &&
           out.getDataType() == Tdatatype::FP32 && rows >= 1 && rows <= 1024 &&
           x.width() == A.height() && A.width() == B.height() &&
           A.height() % 32 == 0 && A.width() % 32 == 0 && B.width() % 32 == 0;
  }

  /** the copies of the last lora_fwd() for this B are on the DSP with scale */
  bool loraResident(const BridgeApi &api, const void *key, float scale) {
    if (!loraEnabled() || !api.gemm_f16w || !api.resident ||
        api.resident(key, 1) == 0)
      return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = lora_scale_.find(key);
    return it != lora_scale_.end() && it->second == scale;
  }
  void forgetLora(const void *key) {
    std::lock_guard<std::mutex> lk(mtx_);
    lora_scale_.erase(key);
    lora_hash_.erase(static_cast<const char *>(key) - 2);
  }

  /** write the four FP16 factor copies for A and B (see lora_fwd) */
  bool loraRefresh(const BridgeApi &api, const Tensor &A, const Tensor &B,
                   float scale) {
    const unsigned int in = A.height(), r = A.width(), n_out = B.width();
    const float *a = A.getData<float>();
    const float *b = B.getData<float>();
    const char *ka = reinterpret_cast<const char *>(A.getData());
    const char *kb = reinterpret_cast<const char *>(B.getData());
    // The factors only change at an optimizer update; with gradient
    // accumulation (and across evaluation batches) many forward calls see the
    // same values. An exact content hash decides whether the four FP16 copies
    // on the DSP are still current.
    unsigned long long hsh = 0;
    static const bool skipOn = [] {
      const char *v = std::getenv("NNTR_LORA_REFRESH_SKIP");
      return !(v != nullptr && v[0] == '0');
    }();
    if (skipOn) {
      unsigned long long sbits = 0;
      std::memcpy(&sbits, &scale, sizeof(scale));
      hsh = contentHash(a, static_cast<size_t>(in) * r * sizeof(float), sbits) ^
            (contentHash(b, static_cast<size_t>(r) * n_out * sizeof(float),
                         sbits + 1) *
             0x100000001b3ull);
      std::lock_guard<std::mutex> lk(mtx_);
      auto it = lora_hash_.find(kb);
      if (it != lora_hash_.end() && it->second == hsh &&
          api.resident(ka + 1, 1) != 0 && api.resident(ka + 2, 1) != 0 &&
          api.resident(kb + 1, 1) != 0 && api.resident(kb + 2, 1) != 0)
        return true;
    }
    thread_local std::vector<uint16_t> buf;
    buf.resize(static_cast<size_t>(std::max(in, n_out)) * r);

    for (unsigned int i = 0; i < in; ++i) // s*A^T [r x in]
      for (unsigned int j = 0; j < r; ++j)
        buf[static_cast<size_t>(j) * in + i] =
          compute_fp32_to_fp16(scale * a[static_cast<size_t>(i) * r + j]);
    if (api.f16w_update(ka + 1, buf.data(), r, in) != 0)
      return false;
    for (size_t i = 0; i < static_cast<size_t>(in) * r; ++i) // A [in x r]
      buf[i] = compute_fp32_to_fp16(a[i]);
    if (api.f16w_update(ka + 2, buf.data(), in, r) != 0)
      return false;
    for (unsigned int j = 0; j < r; ++j) // B^T [out x r]
      for (unsigned int o = 0; o < n_out; ++o)
        buf[static_cast<size_t>(o) * r + j] =
          compute_fp32_to_fp16(b[static_cast<size_t>(j) * n_out + o]);
    if (api.f16w_update(kb + 1, buf.data(), n_out, r) != 0)
      return false;
    for (size_t i = 0; i < static_cast<size_t>(r) * n_out; ++i) // s*B [r x out]
      buf[i] = compute_fp32_to_fp16(scale * b[i]);
    if (api.f16w_update(kb + 2, buf.data(), r, n_out) != 0)
      return false;
    std::lock_guard<std::mutex> lk(mtx_);
    lora_scale_[kb + 2] = scale;
    if (hsh != 0)
      lora_hash_[kb] = hsh;
    return true;
  }

  /** TIMING PROBE (NNTR_M_PROBE=1): every other forward call is followed by one extra call with 2/3 of the rows
   * (result discarded into scratch), so one run measures the cost at M and 2M/3 under identical thermal conditions
   * (census rows are keyed by M). Training results are unaffected. */
  static unsigned int probeRows(unsigned int M) {
    static const bool on = std::getenv("NNTR_M_PROBE") != nullptr;
    static unsigned long cnt = 0;
    if (!on || M < 96)
      return 0;
    return (++cnt & 1) ? (M * 2 / 3) / 32 * 32 : 0;
  }
  static std::vector<float> &probeScratch() {
    static std::vector<float> v;
    return v;
  }

  /** only a Q4_0 weight with FP32 activations is taken by the DSP kernels */
  static bool onDsp(const Tensor &weight, const Tensor &a, const Tensor &b) {
    return weight.getDataType() == Tdatatype::Q4_0 &&
           a.getDataType() == Tdatatype::FP32 &&
           b.getDataType() == Tdatatype::FP32;
  }

  /** FP32 weight [N x K] against FP32 activations, shapes the DSP can take */
  static bool ntOnDsp(const Tensor &weight, const Tensor &a, const Tensor &b,
                      unsigned int M, unsigned int K, unsigned int N) {
    static const bool off = [] {
      const char *v = std::getenv("NNTR_HEXAGON_NT");
      return v != nullptr && v[0] == '0';
    }();
    return !off && weight.getDataType() == Tdatatype::FP32 &&
           a.getDataType() == Tdatatype::FP32 &&
           b.getDataType() == Tdatatype::FP32 && M >= 1 && M <= 1024 &&
           K % 32 == 0 && N % 32 == 0 &&
           weight.size() == static_cast<size_t>(N) * K;
  }
  /** rows of the vocabulary uploaded per FP16 chunk (multiple of 32) */
  static unsigned int ntChunk() {
    static const unsigned int c = [] {
      const char *v = std::getenv("NNTR_HEXAGON_NT_CHUNK");
      const unsigned long n = v ? std::strtoul(v, nullptr, 10) : 32768ul;
      return static_cast<unsigned int>(n >= 32 ? (n / 32) * 32 : 32768ul);
    }();
    return c;
  }
  /**
   * Vocabulary rows per backward chunk. The backward product reduces over
   * the chunk, and the DSP matmul needs the padded activation tile
   * (rows x chunk FP16) to fit its 8 MB of VTCM, so this is much smaller than
   * the forward chunk (32768 failed to solve for more than 32 rows).
   */
  static unsigned int ntBackChunk() {
    static const unsigned int c = [] {
      const char *v = std::getenv("NNTR_HEXAGON_NT_BCHUNK");
      const unsigned long n = v ? std::strtoul(v, nullptr, 10) : 8192ul;
      return static_cast<unsigned int>(n >= 32 ? (n / 32) * 32 : 8192ul);
    }();
    return c;
  }
  static bool ntCheck() {
    static const bool on = std::getenv("NNTR_HEXAGON_NT_CHECK") != nullptr;
    return on;
  }
  /** first call only: compare the DSP result with the CPU on a few rows */
  void ntCheckForward(Tensor &input, Tensor &weight, Tensor &output,
                      unsigned int M, unsigned int K, unsigned int N) {
    if (nt_checked_fwd_++)
      return;
    const unsigned int m = std::min(M, 2u);
    std::vector<float> ref(static_cast<size_t>(m) * N);
    cpu_->sgemm_fp32(0, false, true, m, N, K, 1.0f, input.getData<float>(), K,
                     weight.getData<float>(), K, 0.0f, ref.data(), N);
    double maxerr = 0, maxref = 0;
    const float *o = output.getData<float>();
    for (size_t i = 0; i < ref.size(); ++i) {
      maxerr = std::max(maxerr, static_cast<double>(std::fabs(o[i] - ref[i])));
      maxref = std::max(maxref, static_cast<double>(std::fabs(ref[i])));
    }
    ml_logi("HexagonComputeOps NT check fwd: M=%u N=%u K=%u max|err|=%.5g "
            "max|ref|=%.5g",
            M, N, K, maxerr, maxref);
  }
  void ntCheckBackward(const Tensor &dy, Tensor &weight, Tensor &dx,
                       unsigned int M, unsigned int K, unsigned int N) {
    if (nt_checked_bwd_++)
      return;
    const unsigned int m = std::min(M, 2u);
    std::vector<float> ref(static_cast<size_t>(m) * K);
    cpu_->sgemm_fp32(0, false, false, m, K, N, 1.0f, dy.getData<float>(), N,
                     weight.getData<float>(), K, 0.0f, ref.data(), K);
    double maxerr = 0, maxref = 0;
    const float *o = dx.getData<float>();
    for (size_t i = 0; i < ref.size(); ++i) {
      maxerr = std::max(maxerr, static_cast<double>(std::fabs(o[i] - ref[i])));
      maxref = std::max(maxref, static_cast<double>(std::fabs(ref[i])));
    }
    ml_logi("HexagonComputeOps NT check bwd: M=%u N=%u K=%u max|err|=%.5g "
            "max|ref|=%.5g",
            M, N, K, maxerr, maxref);
  }

  bool overflowed(const void *key) {
    std::lock_guard<std::mutex> lk(mtx_);
    return overflowed_.count(key) != 0;
  }
  void mark_overflowed(const void *key) {
    std::lock_guard<std::mutex> lk(mtx_);
    overflowed_.insert(key);
  }
  bool has_f16_copy(const void *key) {
    std::lock_guard<std::mutex> lk(mtx_);
    // With a bounded weight cache the bridge may have recycled the copy.
    if (const BridgeApi &api = get_bridge_api(); api.resident)
      return f16_resident_.count(key) != 0 && api.resident(key, 1) != 0;
    return f16_resident_.count(key) != 0;
  }
  void mark_f16_copy(const void *key) {
    std::lock_guard<std::mutex> lk(mtx_);
    f16_resident_.insert(key);
  }

  /**
   * Convert the ARM q4_0x4 weight to q4x4x2 and hand it to the bridge, once
   * per weight. All three layouts take 18 bytes per 32 values, so the two
   * scratch buffers are exactly one weight each and are reused across
   * weights: peak extra host memory is twice the largest weight, not the
   * model.
   */
  /** cheap content fingerprint of a Q4_0 weight: size plus 8 sampled 4 KB
   * windows (a cache entry also has to match name, N and K) */
  static unsigned long long weightFingerprint(const void *p, size_t nbytes) {
    unsigned long long h = 1469598103934665603ull ^ nbytes;
    const unsigned char *b = static_cast<const unsigned char *>(p);
    const size_t win = std::min<size_t>(4096, nbytes);
    for (int i = 0; i < 8; ++i) {
      const size_t off =
        nbytes > win ? (nbytes - win) / 7 * static_cast<size_t>(i) : 0;
      for (size_t j = 0; j < win; ++j)
        h = (h ^ b[off + j]) * 1099511628211ull;
    }
    return h;
  }

  void ensure_uploaded(const BridgeApi &api, void *matAdata, unsigned int N,
                       unsigned int K, const std::string *name = nullptr) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (uploaded_.count(matAdata) &&
        (!api.resident || api.resident(matAdata, 0) != 0))
      return;

    const size_t nbytes = (size_t)N * ((size_t)K / 32) * 18;
    unsigned long long fp = 0;
    if (name && api.upload_named) {
      fp = streamOnly() ? kTrustHash : weightFingerprint(matAdata, nbytes);
      // cached tiled bytes go straight into the slot, no conversion here
      if (api.upload_named(matAdata, name->c_str(), nullptr, N, K, fp) == 0) {
        uploaded_.insert(matAdata);
        return;
      }
    }
    if (streamOnly())
      throw std::runtime_error(
        "HexagonComputeOps: NNTR_STREAM_ONLY but weight " +
        (name ? *name : std::string("?")) +
        " is not in the tile cache (run once without NNTR_STREAM_ONLY to fill "
        "it)");
    if (unpack_scratch_.size() < nbytes) {
      unpack_scratch_.resize(nbytes);
      htp_scratch_.resize(nbytes);
    }
    const auto tu0 = std::chrono::steady_clock::now();
    cpu_->unpack_q4_0(matAdata, unpack_scratch_.data(), nbytes, N, K);
    repack_q4_0_to_htp_q4x4x2(htp_scratch_.data(), unpack_scratch_.data(),
                              nbytes, N, K);
    const auto tu1 = std::chrono::steady_clock::now();
    const int urc = (name && api.upload_named)
                      ? api.upload_named(matAdata, name->c_str(),
                                         htp_scratch_.data(), N, K, fp)
                      : api.upload(matAdata, htp_scratch_.data(), N, K);
    {
      const auto tu2 = std::chrono::steady_clock::now();
      static double th = 0, tb = 0, mb = 0;
      static int n = 0;
      th += std::chrono::duration<double>(tu1 - tu0).count();
      tb += std::chrono::duration<double>(tu2 - tu1).count();
      mb += nbytes / 1048576.0;
      if (++n % 50 == 0)
        fprintf(stderr,
                "Q4UPLOAD n=%d MB=%.0f host-repack %.2f s (%.0f MB/s) "
                "bridge-tile+copy %.2f s (%.0f MB/s)\n",
                n, mb, th, mb / th, tb, mb / tb);
    }
    if (urc != 0) {
      throw std::runtime_error(
        "HexagonComputeOps::ensure_uploaded: "
        "nntr_htp_bridge_upload_weight_q4x4x2 failed (see log for details)");
    }
    uploaded_.insert(matAdata);
  }

  ComputeOps *cpu_ = get_cpu_ops();

  F16Stager stager_;

  std::mutex mtx_;
  std::unordered_set<const void *> uploaded_;     /**< q4x4x2 on the DSP */
  std::unordered_set<const void *> uploadedT_; /**< transposed Q4 on the DSP */
  std::unordered_set<const void *> f16_resident_; /**< FP16 copy on the DSP */
  std::unordered_set<const void *> overflowed_; /**< forward left FP16 range */
  std::unordered_map<const void *, float> lora_scale_; /**< scale in copies */
  std::unordered_map<const void *, unsigned long long> lora_hash_; /**< content hash of A,B at the last refresh */
  std::mutex nt_mtx_;
  std::vector<float> nt_tmp_, nt_out_; /**< chunk staging for the NT ops */
  std::vector<float> lm_in_, lm_out_;   /**< padded staging for the Q4_0 lm_head */
  int nt_checked_fwd_ = 0, nt_checked_bwd_ = 0;
  std::vector<uint8_t> unpack_scratch_;
  std::vector<uint8_t> htp_scratch_;
};

ComputeOps *get_hexagon_ops() {
  static HexagonComputeOps instance;
  return &instance;
}

} // namespace nntrainer
