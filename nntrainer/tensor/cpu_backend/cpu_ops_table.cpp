// SPDX-License-Identifier: Apache-2.0
/**
 * Copyright (C) 2026 Jijoong Moon <jijoong.moon@samsung.com>
 *
 * @file   cpu_ops_table.cpp
 * @date   04 April 2026
 * @see    https://github.com/nntrainer/nntrainer
 * @author Jijoong Moon <jijoong.moon@samsung.com>
 * @bug    No known bugs except for NYI items
 * @brief  Unified CPU backend ComputeOps subclass.
 *
 * Single concrete ComputeOps subclass for ALL CPU targets (ARM /
 * x86 / fallback). The nntrainer::sgemm etc. functions are arch-
 * specialized — each arch_compute_backend.cpp defines its own body
 * — so a single forwarding wrapper is enough; build-time arch
 * dispatch picks the right symbol at link time.
 */

#include <algorithm>
#include <cpu_ops_table.h>
#include <thread_manager.h>
#include <fp16.h>
#include <vector>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <acti_func.h>
#include <quantizer.h>
#include <tensor.h>

namespace nntrainer {

ComputeOps *get_cpu_ops() {
  static CpuComputeOps instance;
  return &instance;
}

namespace {

/**
 * @todo These scalar helpers are the reference form of the activation, and the
 * baseline every other backend table is checked against. A vectorized form
 * (NEON/AVX, riding the link-time arch dispatch that nntrainer::sgemm already
 * uses) is intended but not written yet.
 */

/** gelu, tanh approximation (gelu_pytorch_tanh) */
inline float gelu_tanh_f(float x) {
  constexpr float k = 0.7978845608028654f; // sqrt(2/pi)
  return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}
/** silu, in the numerically stable x / (1 + exp(-x)) form */
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
/**
 * logistic sigmoid. The OpenCL sigmoid_glu / sigmoid_add kernels and the CUDA
 * ELTWISE_SRC ones spell it the same way (1/(1+exp(-x))) so that the three
 * backends agree token for token rather than only to within a rounding.
 */
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/**
 * @brief Run a binary element-wise op over the row window, dispatching on the
 *        activation dtype once instead of per element. FP16 operands are
 *        computed in float and rounded back, so the two dtypes agree.
 * @todo This is a scalar reference implementation, and also the cross-backend
 * correctness baseline. NEON/AVX specializations can ride the existing
 * link-time arch dispatch (the nntrainer::sgemm pattern), and row-level
 * threading applies to prefill windows; neither is done yet.
 */
template <typename Op>
void elementwise2_rows(const Tensor &in1, const Tensor &in2, Tensor &out,
                       unsigned int active_rows, unsigned int row_offset,
                       const char *op_name, Op op) {
  const unsigned int width = in1.width();
  const size_t elem_off = (size_t)row_offset * width;
  const size_t n = (size_t)active_rows * width;

  // These are the reference implementations every backend table is checked
  // against, and they index in2/out with in1's dtype and stride, so a
  // disagreeing operand would be silently reinterpreted rather than rejected.
  if (in2.getDim() != in1.getDim() || out.getDim() != in1.getDim())
    throw std::invalid_argument(std::string("CpuComputeOps::") + op_name +
                                ": operands must share shape and dtype");

  if (n == 0)
    return;

  switch (in1.getDataType()) {
  case ml::train::TensorDim::DataType::FP32: {
    const float *a = in1.getData<float>() + elem_off;
    const float *b = in2.getData<float>() + elem_off;
    float *o = out.getData<float>() + elem_off;
    // Large training tensors are split across the compute threads; the
    // decode-sized ones are not worth the hand-off.
    constexpr size_t kChunk = 16384;
    if (n >= 4 * kChunk) {
      const size_t chunks = (n + kChunk - 1) / kChunk;
      ThreadManager::Global().parallel_for(0, chunks, [&](size_t c) {
        const size_t lo = c * kChunk;
        const size_t hi = std::min(n, lo + kChunk);
        for (size_t i = lo; i < hi; ++i)
          o[i] = op(a[i], b[i]);
      });
    } else {
      for (size_t i = 0; i < n; ++i)
        o[i] = op(a[i], b[i]);
    }
    break;
  }
#ifdef ENABLE_FP16
  case ml::train::TensorDim::DataType::FP16: {
    const _FP16 *a = in1.getData<_FP16>() + elem_off;
    const _FP16 *b = in2.getData<_FP16>() + elem_off;
    _FP16 *o = out.getData<_FP16>() + elem_off;
    for (size_t i = 0; i < n; ++i)
      o[i] = static_cast<_FP16>(op((float)a[i], (float)b[i]));
    break;
  }
#endif
  default:
    throw std::invalid_argument(std::string("CpuComputeOps::") + op_name +
                                ": unsupported data type");
  }
}

/**
 * @brief (x - mean) * rsqrt(var + eps) * gamma + beta over `rows` rows of
 *        `width` elements. Mean and variance accumulate in FP32 regardless of
 *        the operand dtype.
 * @param T activation dtype
 * @param G weight dtype of gamma/beta, which need not equal T -- the core
 *          LayerNormalizationLayer requests them at the weight dtype.
 * @todo Scalar reference implementation (also the cross-backend correctness
 * baseline). An arch-specialized version can follow the existing
 * rms_norm_wrt_width_*_intrinsic pattern (x86/avx2_impl.h, arm/neon_impl.h) --
 * LayerNorm adds mean subtraction and gamma/beta but the row-wise reduction
 * structure is identical; row-level threading applies for prefill windows.
 * Not yet implemented.
 */
template <typename T, typename G>
void layernorm_rows(const T *x, const G *g, const G *b, T *y, unsigned int rows,
                    unsigned int width, float eps) {
  for (unsigned int r = 0; r < rows; ++r) {
    const T *xr = x + (size_t)r * width;
    T *yr = y + (size_t)r * width;

    float mean = 0.0f;
    for (unsigned int k = 0; k < width; ++k)
      mean += (float)xr[k];
    mean /= (float)width;

    float ssd = 0.0f;
    for (unsigned int k = 0; k < width; ++k) {
      const float d = (float)xr[k] - mean;
      ssd += d * d;
    }
    const float inv = 1.0f / std::sqrt(ssd / (float)width + eps);

    for (unsigned int k = 0; k < width; ++k)
      yr[k] = (T)((((float)xr[k] - mean) * inv) * (float)g[k] + (float)b[k]);
  }
}

/**
 * @brief GELU computed in float. The constants match __fallback_gelu_v2 /
 *        __fallback_tanh_gelu so the FP16 path agrees with the FP32 one.
 * @param tanh_mode false = erf-exact GELU, true = tanh approximation
 * @todo This is a scalar reference implementation, and also the cross-backend
 * correctness baseline. A NEON/AVX specialization can ride the existing
 * link-time arch dispatch (the nntrainer::sgemm pattern) the way the FP32 path
 * already reaches nntrainer::gelu_v2; it is not done yet.
 */
template <typename T>
void gelu_elems(const T *x, T *y, size_t n, bool tanh_mode) {
  for (size_t i = 0; i < n; ++i) {
    const float v = (float)x[i];
    const float r =
      tanh_mode
        ? 0.5f * v *
            (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)))
        : 0.5f * v * (1.0f + std::erf(v * 0.7071067811f));
    y[i] = (T)r;
  }
}

} // namespace

void CpuComputeOps::geglu(const Tensor &in1, const Tensor &in2, Tensor &out,
                          unsigned int active_rows, unsigned int row_offset) {
  elementwise2_rows(in1, in2, out, active_rows, row_offset, "geglu",
                    [](float a, float b) { return gelu_tanh_f(a) * b; });
}

void CpuComputeOps::swiglu(const Tensor &in1, const Tensor &in2, Tensor &out,
                           unsigned int active_rows, unsigned int row_offset) {
  elementwise2_rows(in1, in2, out, active_rows, row_offset, "swiglu",
                    [](float a, float b) { return silu_f(a) * b; });
}

void CpuComputeOps::sigmoid_glu(const Tensor &in1, const Tensor &in2,
                                Tensor &out, unsigned int active_rows,
                                unsigned int row_offset) {
  elementwise2_rows(in1, in2, out, active_rows, row_offset, "sigmoid_glu",
                    [](float a, float b) { return sigmoid_f(a) * b; });
}

void CpuComputeOps::sigmoid_add(const Tensor &in1, const Tensor &in2,
                                Tensor &out, unsigned int active_rows,
                                unsigned int row_offset) {
  elementwise2_rows(in1, in2, out, active_rows, row_offset, "sigmoid_add",
                    [](float a, float b) { return sigmoid_f(a) + b; });
}

void CpuComputeOps::layer_norm(const Tensor &in, Tensor &out,
                               const Tensor &gamma, const Tensor &beta,
                               float epsilon, unsigned int active_rows,
                               unsigned int row_offset) {
  using DT = ml::train::TensorDim::DataType;
  const unsigned int width = in.width();
  const size_t elem_off = (size_t)row_offset * width;
  const DT dt = in.getDataType();
  const DT gt = gamma.getDataType(); // gamma and beta always share one dtype

  if (active_rows == 0 || width == 0)
    return;

  if (dt == DT::FP32 && gt == DT::FP32) {
    layernorm_rows(in.getData<float>() + elem_off, gamma.getData<float>(),
                   beta.getData<float>(), out.getData<float>() + elem_off,
                   active_rows, width, epsilon);
#ifdef ENABLE_FP16
  } else if (dt == DT::FP16 && gt == DT::FP16) {
    layernorm_rows(in.getData<_FP16>() + elem_off, gamma.getData<_FP16>(),
                   beta.getData<_FP16>(), out.getData<_FP16>() + elem_off,
                   active_rows, width, epsilon);
  } else if (dt == DT::FP16 && gt == DT::FP32) {
    layernorm_rows(in.getData<_FP16>() + elem_off, gamma.getData<float>(),
                   beta.getData<float>(), out.getData<_FP16>() + elem_off,
                   active_rows, width, epsilon);
  } else if (dt == DT::FP32 && gt == DT::FP16) {
    layernorm_rows(in.getData<float>() + elem_off, gamma.getData<_FP16>(),
                   beta.getData<_FP16>(), out.getData<float>() + elem_off,
                   active_rows, width, epsilon);
#endif
  } else {
    throw std::invalid_argument(
      "CpuComputeOps::layer_norm: unsupported data type");
  }
}

/**
 * GELU and tanh-GELU get an explicit dtype switch instead of going through
 * ActiFunc, because ActiFunc::gelu/tanhGelu call nntrainer::gelu_v2/tanh_gelu
 * with t_in.getData<float>() unconditionally: on an FP16 activation tensor
 * that reinterprets half data as float and reads size() * 4 bytes out of a
 * size() * 2 byte buffer. The FP32 path below calls the very same backend
 * functions ActiFunc does, so FP32 output is unchanged.
 *
 * Every other mode is delegated to ActiFunc so there is ONE host
 * implementation of the activation family and every existing mode stays
 * value-identical. A partial row window is expressed as a shared-data view,
 * which is safe here because this is by definition the host path.
 */
void CpuComputeOps::activation(const Tensor &in, Tensor &out, int act_type,
                               unsigned int active_rows,
                               unsigned int row_offset) {
  using DT = ml::train::TensorDim::DataType;
  const auto at = static_cast<ActivationType>(act_type);
  const unsigned int width = in.width();
  const size_t elem_off = (size_t)row_offset * width;
  const size_t n = (size_t)active_rows * width;
  const DT dt = in.getDataType();

  if (n == 0)
    return;

  if (at == ActivationType::ACT_GELU || at == ActivationType::ACT_TANH_GELU) {
    const bool tanh_mode = (at == ActivationType::ACT_TANH_GELU);
    if (dt == DT::FP32) {
      const float *x = in.getData<float>() + elem_off;
      float *y = out.getData<float>() + elem_off;
      if (tanh_mode)
        nntrainer::tanh_gelu((unsigned int)n, x, y);
      else
        nntrainer::gelu_v2((unsigned int)n, x, y);
      return;
    }
#ifdef ENABLE_FP16
    if (dt == DT::FP16) {
      gelu_elems(in.getData<_FP16>() + elem_off,
                 out.getData<_FP16>() + elem_off, n, tanh_mode);
      return;
    }
#endif
    throw std::invalid_argument(
      "CpuComputeOps::activation: unsupported data type for gelu");
  }

  if (at == ActivationType::ACT_NONE) {
    if (in.getData<uint8_t>() == out.getData<uint8_t>())
      return;
    size_t esz;
    if (dt == DT::FP32)
      esz = sizeof(float);
    else if (dt == DT::FP16)
      esz = 2u;
    else
      throw std::invalid_argument(
        "CpuComputeOps::activation: unsupported data type");
    std::memcpy(out.getData<uint8_t>() + elem_off * esz,
                in.getData<uint8_t>() + elem_off * esz, n * esz);
    return;
  }

  ActiFunc f;
  if (dt == DT::FP16) {
#ifdef ENABLE_FP16
    f.setActiFunc<_FP16>(at);
#else
    throw std::invalid_argument(
      "CpuComputeOps::activation: fp16 needs enable-fp16");
#endif
  } else {
    f.setActiFunc<float>(at);
  }

  const TensorDim d = in.getDim();
  const unsigned int total_rows = d.batch() * d.channel() * d.height();
  const bool aliased = (in.getData<uint8_t>() == out.getData<uint8_t>());

  if (row_offset == 0 && active_rows == total_rows) {
    if (aliased && !f.supportInPlace()) {
      Tensor in_copy = out.clone();
      f.run_fn(in_copy, out);
    } else {
      f.run_fn(in, out);
    }
    return;
  }

  TensorDim wd = d;
  wd.batch(1);
  wd.channel(1);
  wd.height(active_rows);
  Tensor in_view = in.getSharedDataTensor(wd, elem_off, true);
  Tensor out_view = out.getSharedDataTensor(wd, elem_off, true);
  if (aliased && !f.supportInPlace()) {
    Tensor in_copy = in_view.clone();
    f.run_fn(in_copy, out_view);
  } else {
    f.run_fn(in_view, out_view);
  }
}

void CpuComputeOps::residual_op(Tensor &hidden, const Tensor &input,
                                bool accumulate) {
  if (accumulate)
    hidden.add_i(input);
  else
    hidden.copy(input);
}

void CpuComputeOps::fc(Tensor &input, Tensor &weight, Tensor &output) {
  input.dot(weight, output, false, false);
}

namespace {
/** Q4_0/Q6_K weights are dequantized to the activation dtype; plain float
 * weights are used as they are. */
Tensor frozen_weight_view(Tensor &weight, Tdatatype act_dtype) {
  switch (weight.getDataType()) {
  case Tdatatype::Q4_0:
    return Quantization::createQuantizer(QScheme::Q4_0)
      ->dequantize(weight, act_dtype);
  case Tdatatype::Q6_K:
    return Quantization::createQuantizer(QScheme::Q6_K)
      ->dequantize(weight, act_dtype);
  default:
    return weight;
  }
}
} // namespace

void CpuComputeOps::fc_frozen(Tensor &input, Tensor &weight, Tensor &output) {
  Tensor w = frozen_weight_view(weight, input.getDataType());
  input.dot(w, output, false, false);
}

namespace {
/** EXPERIMENT (NNTR_BWD_REQUANT=1): round-trip a dequantized [in x out] weight
 * through Q4_0 with the blocks running along `out` (the backward contraction),
 * as a Q4_0 copy of the transposed weight would hold it. */
void requantize_blocks_along_width(Tensor &w) {
  float *d = w.getData<float>();
  const size_t cols = w.width();
  const size_t rows = w.size() / cols;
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
} // namespace

void CpuComputeOps::fc_frozen_dgrad(const Tensor &dy, Tensor &weight,
                                    Tensor &dx) {
  Tensor w = frozen_weight_view(weight, dx.getDataType());
  static const bool requant = [] {
    const char *v = std::getenv("NNTR_BWD_REQUANT");
    return v != nullptr && v[0] == '1';
  }();
  if (requant && weight.getDataType() == Tdatatype::Q4_0 &&
      w.getDataType() == Tdatatype::FP32)
    requantize_blocks_along_width(w);
  dx.dot_deriv_wrt_1(w, dy, false, false);
}

void CpuComputeOps::lora_fwd(const Tensor &x, const Tensor &A, const Tensor &B,
                             float scale, Tensor &tmp, Tensor &out) {
  x.dot(A, tmp, false, false);
  tmp.multiply_i(scale);
  tmp.dot(B, out, false, false);
}

void CpuComputeOps::lora_dtmp(const Tensor &dy, const Tensor &B, float scale,
                              Tensor &dtmp) {
  dtmp.dot_deriv_wrt_1(B, dy, false, false, false);
  dtmp.multiply_i(scale);
}

void CpuComputeOps::lora_dx(const Tensor &dtmp, const Tensor &A, Tensor &dx) {
  dtmp.dot(A, dx, false, true, 1.0f);
}

namespace {
/** One row of a plain ggml Q4_0 table (blocks of 32: fp16 scale + 16 bytes,
 * element j < 16 in the low nibble of byte j, j >= 16 in the high nibble of
 * byte j - 16) expanded to FP32. */
inline void q4_0_row_to_f32(const uint8_t *row, unsigned int K, float *out) {
  for (unsigned int b = 0; b < K / 32; ++b) {
    const uint8_t *blk = row + static_cast<size_t>(b) * 18;
    uint16_t h;
    std::memcpy(&h, blk, 2);
    const float d = compute_fp16_to_fp32(h);
    const uint8_t *q = blk + 2;
    float *o = out + b * 32;
    for (int j = 0; j < 16; ++j) {
      o[j] = static_cast<float>((q[j] & 0x0F) - 8) * d;
      o[j + 16] = static_cast<float>((q[j] >> 4) - 8) * d;
    }
  }
}
} // namespace

void CpuComputeOps::fc_frozen_nt(Tensor &input, Tensor &weight,
                                 Tensor &output) {
  if (weight.getDataType() != Tdatatype::Q4_0) {
    input.dot(weight, output, false, true);
    return;
  }
  {
    static bool once = false;
    if (!once) {
      once = true;
      std::fprintf(stderr, "LMQ4 fwd: CPU ops\n");
    }
  }
  // plain Q4_0 table [N rows x K]: output[m][n] = sum_k input[m][k] * W[n][k]
  const unsigned int M = input.size() / input.width();
  const unsigned int K = input.width();
  const unsigned int N = output.width();
  const uint8_t *w = reinterpret_cast<const uint8_t *>(weight.getData());
  const float *x = input.getData<float>();
  float *y = output.getData<float>();
  const size_t rowB = static_cast<size_t>(K / 32) * 18;
  auto &tm = ThreadManager::Global();
  const size_t chunk = 256;
  tm.parallel_for(0, (N + chunk - 1) / chunk, [&](size_t c) {
    std::vector<float> row(K);
    const size_t n1 = std::min<size_t>(N, (c + 1) * chunk);
    for (size_t n = c * chunk; n < n1; ++n) {
      q4_0_row_to_f32(w + n * rowB, K, row.data());
      for (unsigned int m = 0; m < M; ++m) {
        float acc = 0.0f;
        const float *xm = x + static_cast<size_t>(m) * K;
        for (unsigned int k = 0; k < K; ++k)
          acc += xm[k] * row[k];
        y[static_cast<size_t>(m) * N + n] = acc;
      }
    }
  });
}

void CpuComputeOps::fc_frozen_nt_dgrad(const Tensor &dy, Tensor &weight,
                                       Tensor &dx) {
  if (weight.getDataType() != Tdatatype::Q4_0) {
    dy.dot(weight, dx, false, false);
    return;
  }
  {
    static bool once = false;
    if (!once) {
      once = true;
      std::fprintf(stderr, "LMQ4 bwd: CPU ops\n");
    }
  }
  // dx[m][k] = sum_n dy[m][n] * W[n][k], plain Q4_0 table [N rows x K]
  const unsigned int N = dy.width();
  const unsigned int M = dy.size() / N;
  const unsigned int K = dx.width();
  const uint8_t *w = reinterpret_cast<const uint8_t *>(weight.getData());
  const float *g = dy.getData<float>();
  float *out = dx.getData<float>();
  const size_t rowB = static_cast<size_t>(K / 32) * 18;
  const size_t chunk = 2048;
  const size_t nchunks = (N + chunk - 1) / chunk;
  std::vector<float> part(nchunks * M * K, 0.0f);
  auto &tm = ThreadManager::Global();
  tm.parallel_for(0, nchunks, [&](size_t c) {
    std::vector<float> row(K);
    float *acc = part.data() + c * M * K;
    const size_t n1 = std::min<size_t>(N, (c + 1) * chunk);
    for (size_t n = c * chunk; n < n1; ++n) {
      bool any = false;
      for (unsigned int m = 0; m < M && !any; ++m)
        any = g[static_cast<size_t>(m) * N + n] != 0.0f;
      if (!any)
        continue;
      q4_0_row_to_f32(w + n * rowB, K, row.data());
      for (unsigned int m = 0; m < M; ++m) {
        const float gv = g[static_cast<size_t>(m) * N + n];
        float *am = acc + static_cast<size_t>(m) * K;
        for (unsigned int k = 0; k < K; ++k)
          am[k] += gv * row[k];
      }
    }
  });
  std::memset(out, 0, static_cast<size_t>(M) * K * sizeof(float));
  for (size_t c = 0; c < nchunks; ++c) {
    const float *a = part.data() + c * M * K;
    for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i)
      out[i] += a[i];
  }
}

void CpuComputeOps::apply_activation(Tensor &out, int act_type) {
  if (static_cast<ActivationType>(act_type) == ActivationType::ACT_NONE)
    return;
  const TensorDim d = out.getDim();
  activation(out, out, act_type, d.batch() * d.channel() * d.height(),
             /*row_offset=*/0);
}

void CpuComputeOps::mean_rows(const Tensor &in, Tensor &out,
                              unsigned int active_rows,
                              unsigned int row_offset) {
  // Reduce through a [1, 1, active_rows, W] window and average over axis 2 --
  // exactly the shape and call a mean-pooling caller built by hand before this
  // op existed, so the reduction order (and therefore the result) is unchanged.
  const unsigned int W = in.width();
  Tensor rows =
    in.getSharedDataTensor({1, 1, active_rows, W}, (size_t)row_offset * W);
  out.copyData(rows.average(2));
}

void CpuComputeOps::l2_normalize_rows(const Tensor &in, Tensor &out,
                                      float epsilon) {
  // Same rationale as mean_rows: this is the copyData + normalization_i(3)
  // pair the callers ran before, so host numerics are unchanged.
  if (out.getData<uint8_t>() != in.getData<uint8_t>())
    out.copyData(in);
  out.normalization_i(3, 2.0f, epsilon);
}

void CpuComputeOps::rotary_embedding(const Tensor &in, Tensor &out,
                                     unsigned int head_dim,
                                     const RotaryTable &table,
                                     unsigned int start_pos, bool rotate) {
  using DataType = ml::train::TensorDim::DataType;
  const unsigned int half = head_dim / 2;
  if (head_dim == 0 || head_dim % 2 != 0 || in.width() % head_dim != 0)
    throw std::invalid_argument(
      "CpuComputeOps::rotary_embedding: head_dim must be even, non-zero and "
      "divide the row width");
  if (out.width() != in.width() || out.size() < in.size())
    throw std::invalid_argument(
      "CpuComputeOps::rotary_embedding: out must hold every row of in");
  if (rotate &&
      (table.half != half || start_pos + in.height() > table.positions))
    throw std::invalid_argument(
      "CpuComputeOps::rotary_embedding: position or head_dim outside the "
      "table");

  const unsigned int W = in.width();
  const unsigned int rows = in.batch() * in.channel() * in.height();

  if (in.getDataType() == DataType::FP16) {
#ifdef ENABLE_FP16
    if (out.getDataType() != DataType::FP16 || !rotate ||
        table.cos_fp16 == nullptr || table.sin_fp16 == nullptr)
      throw std::invalid_argument(
        "CpuComputeOps::rotary_embedding: an FP16 input rotates into an FP16 "
        "output with the fp16 table");
    const _FP16 *cos16 = reinterpret_cast<const _FP16 *>(table.cos_fp16);
    const _FP16 *sin16 = reinterpret_cast<const _FP16 *>(table.sin_fp16);
    for (unsigned int r = 0; r < rows; ++r) {
      const size_t pos = start_pos + r % in.height();
      compute_rotary_emb_value(W, head_dim, half,
                               in.getData<_FP16>() + (size_t)r * W,
                               out.getData<_FP16>() + (size_t)r * W,
                               cos16 + pos * half, sin16 + pos * half);
    }
    return;
#else
    throw std::invalid_argument(
      "CpuComputeOps::rotary_embedding: FP16 input needs enable-fp16");
#endif
  }

  const bool out_fp16 = out.getDataType() == DataType::FP16 ||
                        out.getDataType() == DataType::UINT16;
  if (in.getDataType() != DataType::FP32 ||
      (!out_fp16 && out.getDataType() != DataType::FP32))
    throw std::invalid_argument(
      "CpuComputeOps::rotary_embedding: FP32 input to FP32 / FP16 / UINT16 "
      "output, or FP16 input to FP16 output");
  if (rotate && (table.cos == nullptr || table.sin == nullptr))
    throw std::invalid_argument(
      "CpuComputeOps::rotary_embedding: an FP32 input rotates with the fp32 "
      "table");

  for (unsigned int r = 0; r < rows; ++r) {
    const size_t pos = start_pos + r % in.height();
    const float *cos_row = rotate ? table.cos + pos * half : nullptr;
    const float *sin_row = rotate ? table.sin + pos * half : nullptr;
    float *in_row = in.getData<float>() + (size_t)r * W;

    if (out_fp16) {
      // Rotate (or only convert) straight into the fp16 bits of out.
      uint16_t *out_row = out.getData<uint16_t>() + (size_t)r * W;
      compute_rotary_emb_value(W, head_dim, half, in_row, out_row, cos_row,
                               sin_row, !rotate);
      continue;
    }

    float *out_row = out.getData<float>() + (size_t)r * W;
    if (out_row != in_row)
      std::memcpy(out_row, in_row, sizeof(float) * W);
    if (rotate)
      compute_rotary_emb_value(W, head_dim, half, out_row, nullptr, cos_row,
                               sin_row, false);
  }
}

} // namespace nntrainer
