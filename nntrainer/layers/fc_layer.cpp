/**
 * Copyright (C) 2020 Samsung Electronics Co., Ltd. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *   http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 *
 * @file	fc_layer.cpp
 * @date	14 May 2020
 * @brief	This is Fully Connected Layer Class for Neural Network
 * @see		https://github.com/nntrainer/nntrainer
 * @author	Jijoong Moon <jijoong.moon@samsung.com>
 * @bug		No known bugs except for NYI items
 *
 */

#include <common_properties.h>
#include <compute_ops.h>
#include <fc_layer.h>
#include <layer_context.h>
#include <lazy_tensor.h>
#include <nntrainer_error.h>
#include <nntrainer_log.h>
#include <node_exporter.h>
#include <quantizer.h>
#include <util_func.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace nntrainer {

static constexpr size_t SINGLE_INOUT_IDX = 0;

enum FCParams { weight, bias };
enum LORAParams { loraA, loraB, loraTmp, loraOut };

namespace {
std::mutex s_registry_mutex;
std::unordered_map<std::string,
                   std::pair<std::vector<float>, std::vector<float>>>
  s_block_d_registry;
} // namespace

std::pair<std::vector<float>, std::vector<float>>
FullyConnectedLayer::getRegisteredBlockScales(const std::string &layer_name) {
  std::lock_guard<std::mutex> lock(s_registry_mutex);
  auto it = s_block_d_registry.find(layer_name);
  if (it != s_block_d_registry.end())
    return it->second;
  return {};
}

namespace {
/**
 * Continual-learning hooks for LoRA with a frozen A (all off unless an env
 * switch is set, so the default path is unchanged):
 *  NNTR_LORA_FREEZE_A=1  skip dA (A keeps its loaded value; B alone trains)
 *  NNTR_GRAM_OUT=dir     during training forwards accumulate the r x r Gram
 *                        G = E_row[tmp^T tmp] of loraTmp (= s*X*A, already
 *                        computed by the forward) per adapter; written to
 *                        dir/<layer>.g at exit (NNTR_GRAM_BETA>0: EMA)
 *  NNTR_GRAM_IN=dir      load G of the previous task; with NNTR_GRAM_LAMBDA=l
 *                        add l * G * (B - B*) to dB, the gradient of
 *                        l/2 * tr((B-B*)^T G (B-B*)), the mean squared change
 *                        of the adapter output on old-task inputs; B* is B at
 *                        the first training forward (the resumed adapter)
 */
struct LoraCL {
  std::vector<float> G;        // loaded Gram [r x r]
  std::vector<float> anchor;   // B* [r x out]
  std::vector<double> acc;     // running Gram
  double rows = 0;
  long calls = 0;
  bool g_tried = false;
};
std::mutex s_cl_mutex;
std::unordered_map<std::string, LoraCL> s_cl;
const char *clEnv(const char *k) {
  const char *v = std::getenv(k);
  return (v != nullptr && v[0] != '\0') ? v : nullptr;
}
std::string clFile(const char *dir, const std::string &name) {
  std::string f = name;
  for (auto &c : f)
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-')
      c = '_';
  return std::string(dir) + "/" + f + ".g";
}
void clDump() {
  const char *dir = clEnv("NNTR_GRAM_OUT");
  if (!dir)
    return;
  std::lock_guard<std::mutex> lk(s_cl_mutex);
  for (auto &kv : s_cl) {
    auto &st = kv.second;
    if (st.acc.empty() || st.rows <= 0)
      continue;
    std::vector<float> g(st.acc.size());
    const bool ema = [] { const char *b = clEnv("NNTR_GRAM_BETA"); return b && std::atof(b) > 0; }();
    for (size_t i = 0; i < g.size(); ++i)
      g[i] = static_cast<float>(ema ? st.acc[i] : st.acc[i] / st.rows);
    if (FILE *f = std::fopen(clFile(dir, kv.first).c_str(), "wb")) {
      std::fwrite(g.data(), sizeof(float), g.size(), f);
      std::fclose(f);
    }
  }
}
struct ClDumper {
  ~ClDumper() { clDump(); }
};
ClDumper s_cl_dumper;

/** G += tmp^T tmp over the rows of tmp [rows x r]; plain mean over all rows,
 *  or an EMA of the per-call mean with NNTR_GRAM_BETA > 0 */
void clAccumulate(const std::string &name, const float *tmp, size_t rows,
                  size_t r) {
  static const double beta = [] { const char *b = clEnv("NNTR_GRAM_BETA"); return b ? std::atof(b) : 0.0; }();
  std::vector<double> g(r * r, 0.0);
  for (size_t n = 0; n < rows; ++n) {
    const float *t = tmp + n * r;
    for (size_t i = 0; i < r; ++i)
      for (size_t j = 0; j <= i; ++j)
        g[i * r + j] += static_cast<double>(t[i]) * t[j];
  }
  bool dump = false;
  {
    std::lock_guard<std::mutex> lk(s_cl_mutex);
    auto &st = s_cl[name];
    if (st.acc.empty())
      st.acc.assign(r * r, 0.0);
    for (size_t i = 0; i < r; ++i)
      for (size_t j = 0; j <= i; ++j) {
        const double v = g[i * r + j];
        double &a = st.acc[i * r + j];
        a = beta > 0 ? (st.calls == 0 ? v / rows : (1 - beta) * a + beta * v / rows)
                     : a + v;
        st.acc[j * r + i] = a;
      }
    st.rows += rows;
    dump = (++st.calls % 3000 == 0);
  }
  if (dump)
    clDump(); // keep the files current in case the process is killed
}

/** djdlb += lambda * G * (B - B*); B is [r x out] */
void clPenalty(const std::string &name, const Tensor &B, Tensor &djdlb) {
  static const char *gin = clEnv("NNTR_GRAM_IN");
  static const double lambda = [] { const char *l = clEnv("NNTR_GRAM_LAMBDA"); return l ? std::atof(l) : 0.0; }();
  if (!gin || lambda <= 0)
    return;
  const size_t r = B.height(), out = B.width();
  std::lock_guard<std::mutex> lk(s_cl_mutex);
  auto &st = s_cl[name];
  if (!st.g_tried) {
    st.g_tried = true;
    if (FILE *f = std::fopen(clFile(gin, name).c_str(), "rb")) {
      st.G.resize(r * r);
      if (std::fread(st.G.data(), sizeof(float), r * r, f) != r * r)
        st.G.clear();
      std::fclose(f);
    }
    if (st.G.empty())
      std::fprintf(stderr, "NNTR_GRAM_IN: no Gram for %s\n", name.c_str());
  }
  if (st.G.empty())
    return;
  const float *b = B.getData<float>();
  if (st.anchor.empty())
    st.anchor.assign(b, b + r * out);
  float *g = djdlb.getData<float>();
  const float lam = static_cast<float>(lambda);
  std::vector<float> d(r);
  for (size_t o = 0; o < out; ++o) {
    for (size_t j = 0; j < r; ++j)
      d[j] = b[j * out + o] - st.anchor[j * out + o];
    for (size_t i = 0; i < r; ++i) {
      float acc = 0;
      for (size_t j = 0; j < r; ++j)
        acc += st.G[i * r + j] * d[j];
      g[i * out + o] += lam * acc;
    }
  }
}
bool clFreezeA() {
  static const bool v = clEnv("NNTR_LORA_FREEZE_A") != nullptr;
  return v;
}

/** a Q4_0/Q6_K base weight kept frozen under LoRA */
bool isFrozenQuantizedBase(const Tensor &weight) {
  return weight.getDataType() == TensorDim::DataType::Q4_0 ||
         weight.getDataType() == TensorDim::DataType::Q6_K;
}

/** the backend ops table of the layer's context (CPU table when none) */
ComputeOps *frozenOps(RunLayerContext &context) {
  ComputeOps *ops = context.getComputeOps();
  return ops != nullptr ? ops : get_cpu_ops();
}
} // namespace

FullyConnectedLayer::FullyConnectedLayer() :
  LayerImpl(),
  lora_scaling(1.0f),
  fc_props(props::Unit(), props::LoraRank(), props::LoraAlpha(),
           props::FusedActivation(), props::PlanLastRowOnly(), props::LoraQAT()),
  quantizer(nullptr) {
  weight_idx.fill(std::numeric_limits<unsigned>::max());
  lora_idx.fill(std::numeric_limits<unsigned>::max());
}

/**
 * Per-block Q4_0 fake quantization of a LoRA factor (QAT).
 *
 * x is [K x N] (height K = reduction axis, width N). The GEMM kernel reads the
 * factor output-major, so Q4_0 block b is elements b*32..b*32+31 of the N x K
 * order (the layout the Q4_0 encoder expects when the adapter is saved). Scale of a block: max|w| / 8, tracked by
 * an EMA with momentum qat_momentum during training (bootstrapped from the first
 * observed value, read-only otherwise). Value: d * clip(round(w / d), -8, 7).
 */
void FullyConnectedLayer::fakeQuantizeQ4_0(const Tensor &x, Tensor &out,
                                           std::vector<float> &block_d,
                                           bool update) {
  const size_t K = x.getDim().height();
  const size_t N = x.getDim().width();
  NNTR_THROW_IF((K * N) % 32 != 0, std::invalid_argument)
    << "lora_qat needs the element count of each LoRA factor to be a multiple "
       "of 32 (Q4_0 block size), got "
    << K * N;
  if (out.empty() || out.getDim() != x.getDim())
    out = Tensor(x.getDim(), true);
  const size_t num_blocks = (K * N) / 32;
  if (block_d.size() != num_blocks)
    block_d.assign(num_blocks, 0.0f);

  const float *src = x.getData<float>();
  float *dst = out.getData<float>();
  for (size_t b = 0; b < num_blocks; ++b) {
    // block b = elements b*32..b*32+31 of the output-major (N x K) order;
    // element nk is (n = nk / K, k = nk % K), stored at k * N + n
    size_t idx[32];
    float m = 0.0f;
    for (size_t j = 0; j < 32; ++j) {
      const size_t nk = b * 32 + j;
      idx[j] = (nk % K) * N + nk / K;
      m = std::max(m, std::abs(src[idx[j]]));
    }
    float &d = block_d[b];
    const float fresh = (m > 1e-8f) ? m / 8.0f : 0.0f;
    if (d < 1e-10f)
      d = fresh;
    else if (update)
      d = (1.0f - qat_momentum) * d + qat_momentum * fresh;
    for (size_t j = 0; j < 32; ++j) {
      if (d < 1e-10f) {
        dst[idx[j]] = src[idx[j]];
      } else {
        float q = std::round(src[idx[j]] / d);
        q = std::max(-8.0f, std::min(7.0f, q));
        dst[idx[j]] = q * d;
      }
    }
  }
}

void FullyConnectedLayer::finalize(InitLayerContext &context) {
  auto &weight_regularizer =
    std::get<props::WeightRegularizer>(*layer_impl_props);
  auto &weight_regularizer_constant =
    std::get<props::WeightRegularizerConstant>(*layer_impl_props);
  auto &weight_initializer =
    std::get<props::WeightInitializer>(*layer_impl_props);
  auto &weight_decay = std::get<props::WeightDecay>(*layer_impl_props);
  auto &bias_decay = std::get<props::BiasDecay>(*layer_impl_props);
  auto &bias_initializer = std::get<props::BiasInitializer>(*layer_impl_props);
  auto &disable_bias = std::get<props::DisableBias>(*layer_impl_props);

  const auto &unit = std::get<props::Unit>(fc_props).get();
  const auto &lora_rank = (std::get<props::LoraRank>(fc_props).empty())
                            ? 0
                            : std::get<props::LoraRank>(fc_props).get();
  lora_scaling = (lora_rank && !std::get<props::LoraAlpha>(fc_props).empty())
                   ? (float)std::get<props::LoraAlpha>(fc_props) / lora_rank
                   : 1;
  if (!std::get<props::SkipPrefill>(*layer_impl_props).empty())
    skip_prefill = std::get<props::SkipPrefill>(*layer_impl_props).get();

  NNTR_THROW_IF(context.getNumInputs() != 1, std::invalid_argument)
    << "Fully connected layer takes only one input";

  std::vector<TensorDim> output_dims(1);

  /// @todo fc actaully supports multidimensions. EffDimFlag shouldn't be fixed
  /// like this.
  context.setEffDimFlagInputDimension(0, 0b1001);
  context.setDynDimFlagInputDimension(0, 0b1000);

  bool is_nchw = (context.getFormat() == Tformat::NCHW);
  /** set output dimensions */
  auto const &in_dim = context.getInputDimensions()[0];

  /// The CPU kernels take the input in the activation dtype. With an FP32
  /// input in an FP16-activation model the dot is dispatched on the FP32
  /// input and writes FP32 results into the FP16 output, so the layer returns
  /// NaN or garbage without an error. The input layer keeps the dtype it is
  /// declared with, so an FP16 model fed straight from an input layer has to
  /// declare input_dtype=FP16 there.
  const auto act_dtype = context.getActivationDataType();
  const auto in_dtype = in_dim.getDataType();
  const auto float_name = [](TensorDim::DataType t) -> const char * {
    return t == TensorDim::DataType::FP32   ? "FP32"
           : t == TensorDim::DataType::FP16 ? "FP16"
                                            : nullptr;
  };
  NNTR_THROW_IF(float_name(act_dtype) && float_name(in_dtype) &&
                  in_dtype != act_dtype,
                std::invalid_argument)
    << "fully_connected layer '" << context.getName() << "': input dtype is "
    << float_name(in_dtype) << " but the model activation dtype is "
    << float_name(act_dtype) << "; feed it in " << float_name(act_dtype)
    << " (e.g. input_dtype=" << float_name(act_dtype) << " on the input layer)";

  output_dims[0] = in_dim;
  is_nchw ? output_dims[0].width(unit) : output_dims[0].channel(unit);

  // Same planning contract the neutral FC states, so the property reads the
  // same whichever engine resolves "fully_connected": a head the model has
  // declared to produce only its last row is planned at height 1 instead of
  // the graph-build height, whose rows above the first are allocated and never
  // written. Read with skip_prefill, which is what makes the rest of the plane
  // dead in the first place.
  auto &plan_last_row_only = std::get<props::PlanLastRowOnly>(fc_props);
  if (skip_prefill && !plan_last_row_only.empty() && plan_last_row_only.get())
    output_dims[0].height(1);

  output_dims[0].setTensorType(
    {context.getFormat(), context.getActivationDataType()});

  context.setOutputDimensions(output_dims);

  /** set weight specifications */
  // @todo : This NCHW format setting is just temporal, it needs to be set by
  // global configuration

  /** Bias Dimension : (1, 1, 1, unit) */
  /// @note Bias is un-quantized and added directly to the activation. Its
  /// storage dtype must match how it is laid out on disk:
  ///  - float weight (FP16/FP32): bias is stored in the activation dtype, so
  ///    request it as such (no cast needed at the add site).
  ///  - quantized weight (Q4_0/Q6_K/QINT*/...): bias is stored FP32 on disk;
  ///    requesting it as the (possibly FP16) activation dtype would reinterpret
  ///    the FP32 bytes and corrupt it. Request FP32 and cast to the activation
  ///    dtype at the add site below.
  const auto weight_dtype = context.getWeightDataType();
  const bool weight_is_float = (weight_dtype == TensorDim::DataType::FP32 ||
                                weight_dtype == TensorDim::DataType::FP16);
  const auto bias_dtype = weight_is_float ? context.getActivationDataType()
                                          : TensorDim::DataType::FP32;
  TensorDim bias_dim(1, is_nchw ? 1 : unit, 1, is_nchw ? unit : 1,
                     TensorDim::TensorType(context.getFormat(), bias_dtype),
                     is_nchw ? 0b0001 : 0b0100);

  /** Weight Dimension : (1, 1, in_dim.width(), unit)*/
  TensorDim weight_dim(
    1, is_nchw ? 1 : unit, is_nchw ? in_dim.width() : 1,
    is_nchw ? unit : in_dim.channel(),
    TensorDim::TensorType(context.getFormat(), context.getWeightDataType()),
    is_nchw ? 0b0011 : 0b0101);

  weight_idx[FCParams::weight] = context.requestWeight(
    weight_dim, weight_initializer, weight_regularizer,
    weight_regularizer_constant, weight_decay, "weight", (lora_rank == 0));

  if (disable_bias.empty() || disable_bias.get() == false) {
    weight_idx[FCParams::bias] =
      context.requestWeight(bias_dim, bias_initializer, WeightRegularizer::NONE,
                            1.0f, bias_decay, "bias", (lora_rank == 0));
  }

  /** create weights for LoRA */
  if (lora_rank) {

    // LoRA adapters are always FP32: gradients and the optimizer need the
    // precision, and they are tiny next to the Q4_0 base weight.
    const auto lora_dtype = TensorDim::DataType::FP32;

    /** loraA Dimension : (1, 1, in_dim.width, lora_rank) */
    TensorDim loraA_dim(1, is_nchw ? 1 : lora_rank,
                        is_nchw ? in_dim.width() : 1,
                        is_nchw ? lora_rank : in_dim.channel(),
                        TensorDim::TensorType(context.getFormat(), lora_dtype),
                        is_nchw ? 0b0011 : 0b0101);

    /** loraB Dimension : (1, 1, lora_rank, unit) */
    TensorDim loraB_dim(1, is_nchw ? 1 : unit, is_nchw ? lora_rank : 1,
                        is_nchw ? unit : lora_rank,
                        TensorDim::TensorType(context.getFormat(), lora_dtype),
                        is_nchw ? 0b0011 : 0b0101);

    /** loraTmp Dimension : (B, 1, in_dim.height(), lora_rank) */
    TensorDim loraTmp_dim(
      in_dim.batch(), is_nchw ? 1 : lora_rank, is_nchw ? in_dim.height() : 1,
      is_nchw ? lora_rank : in_dim.width(),
      TensorDim::TensorType(context.getFormat(),
                            context.getActivationDataType()),
      is_nchw ? 0b1011 : 0b1101);

    /** loraTmp Dimension : (B, 1, in_dim.height(), unit) */
    TensorDim loraOut_dim(
      in_dim.batch(), is_nchw ? 1 : unit, is_nchw ? in_dim.height() : 1,
      is_nchw ? unit : in_dim.width(),
      TensorDim::TensorType(context.getFormat(),
                            context.getActivationDataType()),
      is_nchw ? 0b1011 : 0b1101);

    /**
     * @note Standard LoRA initialization (Hu et al. 2021): A is drawn from a
     * zero-mean distribution and B is zero, so the adapter contributes
     * B*A == 0 at step 0 and the pretrained model is reproduced exactly.
     *
     * The reverse assignment (A zero, B random) also gives B*A == 0, but the
     * first update to A is then steered entirely by the random B, which made
     * training diverge above lr ~1e-6 on Qwen3-0.6B; this ordering is stable
     * at 1e-4.
     */
    lora_idx[LORAParams::loraA] = context.requestWeight(
      loraA_dim, Initializer::LECUN_NORMAL, weight_regularizer,
      weight_regularizer_constant, weight_decay, "loraA", true);

    lora_idx[LORAParams::loraB] = context.requestWeight(
      loraB_dim, Initializer::ZEROS, weight_regularizer,
      weight_regularizer_constant, weight_decay, "loraB", true);

    lora_idx[LORAParams::loraTmp] =
      context.requestTensor(loraTmp_dim, "hidden_tmp_lora", Initializer::NONE,
                            true, TensorLifespan::FORWARD_GRAD_LIFESPAN);

    lora_idx[LORAParams::loraOut] =
      context.requestTensor(loraOut_dim, "hidden_lora", Initializer::NONE, true,
                            TensorLifespan::FORWARD_FUNC_LIFESPAN);
    layer_name_ = context.getName();
  }

  ///@todo this quantizaer should be moved to tensor, not layer!
  switch (context.getWeightDataType()) {
  case ml::train::TensorDim::DataType::QINT4:
  case ml::train::TensorDim::DataType::QINT8:
  case ml::train::TensorDim::DataType::QINT16:
    quantizer =
      Quantization::createQuantizer(nntrainer::QScheme::PER_TENSOR_AFFINE);
    break;
  default:
    quantizer = nullptr;
    break;
  }

  // inline fused activation: if the FusionRealizer moved an activation onto
  // this FC (fused_activation set), build the SAME ActiFunc the standalone
  // ActivationLayer would use, so the fused forward is value-identical.
  auto &fused_act = std::get<props::FusedActivation>(fc_props);
  rejectFusedActivationOnTrainingGraph(fused_act, context.getExecutionMode(),
                                       "FC");
  if (!fused_act.empty() && fused_act.get() != ActivationType::ACT_NONE) {
    if (context.getActivationDataType() == TensorDim::DataType::FP16) {
#ifdef ENABLE_FP16
      acti_func.setActiFunc<_FP16>(fused_act.get());
#else
      throw std::invalid_argument(
        "[FC] fused fp16 activation needs enable-fp16");
#endif
    } else {
      acti_func.setActiFunc<float>(fused_act.get());
    }
  }
}

void FullyConnectedLayer::exportTo(
  Exporter &exporter, const ml::train::ExportMethods &method) const {
  LayerImpl::exportTo(exporter, method);
  exporter.saveResult(fc_props, method, this);
}

void FullyConnectedLayer::setProperty(const std::vector<std::string> &values) {
  auto remain_props = loadProperties(values, fc_props);
  LayerImpl::setProperty(remain_props);
}

void FullyConnectedLayer::setBatch(nntrainer::RunLayerContext &context,
                                   unsigned int batch) {
  if (!std::get<props::LoraRank>(fc_props).empty()) {
    // update Lora Tensor's batch info.
    context.updateTensor(lora_idx[LORAParams::loraTmp], batch);
    context.updateTensor(lora_idx[LORAParams::loraOut], batch);
  }
}

void FullyConnectedLayer::pack(RunLayerContext &context) {
  for (auto &w : context.getWeights()) {
    Tensor &var = w->getVariableRef();
    if (var.getDataType() == TensorDim::DataType::QS4CX)
      var.pack();
  }
}

namespace {
struct FcFwdAcc { double *fc = nullptr, *lora = nullptr, *add = nullptr; long *n = nullptr; };
thread_local FcFwdAcc fc_fwd_acc;
} // namespace

void FullyConnectedLayer::forwarding(RunLayerContext &context, bool training) {
  Tensor &weight = context.getWeight(weight_idx[FCParams::weight]);
  Tensor &hidden_ = context.getOutput(SINGLE_INOUT_IDX);
  Tensor &input_ = context.getInput(SINGLE_INOUT_IDX);
  bool fused_lora = false; // LoRA branch already computed by the fused op
  // factors the LoRA products run on: the FP32 masters, or with lora_qat their
  // Q4_0 images (the optimizer still updates the masters)
  Tensor *lora_a_use = nullptr, *lora_b_use = nullptr;
  if (!std::get<props::LoraRank>(fc_props).empty()) {
    lora_a_use = &context.getWeight(lora_idx[LORAParams::loraA]);
    lora_b_use = &context.getWeight(lora_idx[LORAParams::loraB]);
    if (loraQAT()) {
      fakeQuantizeQ4_0(*lora_a_use, a_fq, lora_a_block_d, training);
      fakeQuantizeQ4_0(*lora_b_use, b_fq, lora_b_block_d, training);
      lora_a_use = &a_fq;
      lora_b_use = &b_fq;
      if (training) {
        std::lock_guard<std::mutex> lk(s_registry_mutex);
        s_block_d_registry[layer_name_] = {lora_a_block_d, lora_b_block_d};
      }
    }
  }

  ///@todo This dequantization action should be moved to tensor.dot()
  if (quantizer != nullptr) {
    Tensor weight_ = quantizer->dequantize(weight, input_.getDataType());
    input_.dot(weight_, hidden_, false, false);
  } else if (isFrozenQuantizedBase(weight)) {
    // LoRA on a quantized base: the frozen weight is multiplied at the
    // activation's full precision (the fused W4A8 kernel would quantize the
    // activation as well, and that noise stops training from converging).
    // The op table owns the matmul, so an accelerator can keep the weight
    // resident and run it there.
    static double t_fc = 0, t_lora = 0, t_add = 0; static long nf = 0;
    const auto f0 = std::chrono::steady_clock::now();
    // fused path: frozen product and the LoRA branch with fewer accelerator
    // round trips; when the backend takes it, both results are ready and the
    // separate operators below are skipped
    if (!std::get<props::LoraRank>(fc_props).empty() &&
        frozenOps(context)->fc_frozen_lora_fwd(
          input_, weight, *lora_a_use, *lora_b_use, lora_scaling, hidden_,
          context.getTensor(lora_idx[LORAParams::loraTmp]),
          context.getTensor(lora_idx[LORAParams::loraOut]))) {
      fused_lora = true;
    } else {
      frozenOps(context)->fc_frozen(input_, weight, hidden_);
    }
    t_fc += std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count();
    fc_fwd_acc = {&t_fc, &t_lora, &t_add, &nf};
  } else {
    input_.dot(weight, hidden_, false, false);
  }

  if (!std::get<props::LoraRank>(fc_props).empty()) {
    Tensor &loraA = *lora_a_use;
    Tensor &loraB = *lora_b_use;
    Tensor &hidden_tmp_lora = context.getTensor(lora_idx[LORAParams::loraTmp]);
    Tensor &hidden_out_lora = context.getTensor(lora_idx[LORAParams::loraOut]);

    // Scale the small [rows x rank] intermediate instead of the full
    // [rows x out] LoRA output. loraTmp therefore holds scaling * (X*A),
    // which is what calcGradient expects.
    const auto l0 = std::chrono::steady_clock::now();
    if (!fused_lora)
      frozenOps(context)->lora_fwd(input_, loraA, loraB, lora_scaling,
                                   hidden_tmp_lora, hidden_out_lora);
    const auto l1 = std::chrono::steady_clock::now();
    if (training && clEnv("NNTR_GRAM_OUT") != nullptr)
      clAccumulate(layer_name_, hidden_tmp_lora.getData<float>(),
                   hidden_tmp_lora.size() / loraA.width(), loraA.width());
    hidden_.add_i(hidden_out_lora);
    const auto l2 = std::chrono::steady_clock::now();
    if (fc_fwd_acc.fc) {
      *fc_fwd_acc.lora += std::chrono::duration<double>(l1 - l0).count();
      *fc_fwd_acc.add += std::chrono::duration<double>(l2 - l1).count();
      if (++*fc_fwd_acc.n % 1000 == 0)
        std::fprintf(stderr, "FCFWD-LAYER n=%ld frozen-fc %.2f lora_fwd %.2f add_i %.2f s\n", *fc_fwd_acc.n, *fc_fwd_acc.fc, *fc_fwd_acc.lora, *fc_fwd_acc.add);
    }
  }

  if (auto &disable_bias = std::get<props::DisableBias>(*layer_impl_props);
      disable_bias.empty() || disable_bias.get() == false) {
    Tensor &bias = context.getWeight(weight_idx[FCParams::bias]);
    if (bias.getDataType() != hidden_.getDataType()) {
      Tensor bias_cast = bias.clone(hidden_.getDataType());
      hidden_.add_i(bias_cast);
    } else {
      hidden_.add_i(bias);
    }
  }

  // fused activation epilogue: apply the activation inline on the GEMM
  // output, eliminating the separate ActivationLayer node. In-place when the
  // activation supports it (relu/sigmoid/tanh); otherwise via a temp input
  // copy, exactly mirroring ActivationLayer's run_fn(input, output) ->
  // value-identical.
  auto &fused_act = std::get<props::FusedActivation>(fc_props);
  if (!fused_act.empty() && fused_act.get() != ActivationType::ACT_NONE) {
    if (acti_func.supportInPlace()) {
      acti_func.run_fn(hidden_, hidden_);
    } else {
      Tensor in_copy = hidden_.clone();
      acti_func.run_fn(in_copy, hidden_);
    }
  }
}

void FullyConnectedLayer::incremental_forwarding(RunLayerContext &context,
                                                 unsigned int from,
                                                 unsigned int to,
                                                 bool training) {
  Tensor &weight = context.getWeight(weight_idx[FCParams::weight]);
  Tensor &input_ = context.getInput(SINGLE_INOUT_IDX);
  Tensor &hidden_ = context.getOutput(SINGLE_INOUT_IDX);
  Tensor loraA, loraB;
  TensorDim hidden_tmp_lora_dim, hidden_out_lora_dim;

  bool is_prefill = !from || (to - from) > 1;
  if (skip_prefill && is_prefill)
    return;

  const bool has_lora = !std::get<props::LoraRank>(fc_props).empty();
  if (has_lora) {
    loraA = context.getWeight(lora_idx[LORAParams::loraA]);
    loraB = context.getWeight(lora_idx[LORAParams::loraB]);
    /**
     * @note loraTmp/loraOut are requested with FORWARD_GRAD_LIFESPAN /
     * FORWARD_FUNC_LIFESPAN, which are not allocated when the graph is
     * compiled without a backward pass (pure inference). This function is
     * the inference/decode path, so only shape metadata is read from them
     * here (always valid, independent of data allocation); the actual
     * scratch computation below uses freshly-allocated local tensors rather
     * than a shared-data view into this possibly-unallocated storage.
     */
    hidden_tmp_lora_dim =
      context.getTensor(lora_idx[LORAParams::loraTmp]).getDim();
    hidden_out_lora_dim =
      context.getTensor(lora_idx[LORAParams::loraOut]).getDim();
  }

  TensorDim input_dim = input_.getDim();
  TensorDim hidden_dim = hidden_.getDim();

  TensorDim input_step_dim = input_dim;
  TensorDim hidden_step_dim = hidden_dim;

  input_step_dim.batch(1);
  if (input_dim.height() > 1)
    input_step_dim.height(to - from);
  hidden_step_dim.batch(1);
  if (hidden_dim.height() > 1)
    hidden_step_dim.height(to - from);

  auto &fused_act = std::get<props::FusedActivation>(fc_props);

  // @todo make it parallelized with batch axis
  for (unsigned int b = 0; b < hidden_.batch(); ++b) {
    // input_ and hidden_ (output) generally have different widths (e.g. Q/K/V
    // projections, up/down/gate projections), so each tensor's per-batch
    // offset must use its own featureLen. Using hidden_dim's featureLen for
    // input_ (as before) either overflows input_'s backing memory when
    // hidden_'s width is larger (thrown by getSharedDataTensor's bounds
    // check), or silently reads from the wrong offset when it is smaller.
    Tensor input_step = input_.getSharedDataTensor(
      input_step_dim, b * input_dim.getFeatureLen(), true);
    Tensor hidden_step = hidden_.getSharedDataTensor(
      hidden_step_dim, b * hidden_dim.getFeatureLen(), true);

    input_step.dot(weight, hidden_step, false, false);

    if (has_lora) {
      nntrainer::TensorDim hidden_tmp_lora_step_dim = hidden_tmp_lora_dim;
      hidden_tmp_lora_step_dim.batch(1);
      if (hidden_tmp_lora_step_dim.height() > 1)
        hidden_tmp_lora_step_dim.height(to - from);

      nntrainer::TensorDim hidden_out_lora_step_dim = hidden_out_lora_dim;
      hidden_out_lora_step_dim.batch(1);
      if (hidden_out_lora_step_dim.height() > 1)
        hidden_out_lora_step_dim.height(to - from);

      nntrainer::Tensor hidden_tmp_lora_step(hidden_tmp_lora_step_dim, true);
      nntrainer::Tensor hidden_out_lora_step(hidden_out_lora_step_dim, true);

      input_step.dot(loraA, hidden_tmp_lora_step, false, false);
      hidden_tmp_lora_step.dot(loraB, hidden_out_lora_step, false, false);
      hidden_out_lora_step.multiply_i(lora_scaling);
      hidden_step.add_i(hidden_out_lora_step);
    }

    if (auto &disable_bias = std::get<props::DisableBias>(*layer_impl_props);
        disable_bias.empty() || disable_bias.get() == false) {
      Tensor &bias = context.getWeight(weight_idx[FCParams::bias]);
      if (bias.getDataType() != hidden_step.getDataType()) {
        Tensor bias_cast = bias.clone(hidden_step.getDataType());
        hidden_step.add_i(bias_cast);
      } else {
        hidden_step.add_i(bias);
      }
    }

    // The same epilogue forwarding() applies. Without it one layer with one
    // fused_activation value would produce two different results depending on
    // which entry point ran, and the incremental path -- the one an LLM graph
    // takes -- would return pre-activation values.
    if (!fused_act.empty() && fused_act.get() != ActivationType::ACT_NONE) {
      if (acti_func.supportInPlace()) {
        acti_func.run_fn(hidden_step, hidden_step);
      } else {
        Tensor in_copy = hidden_step.clone();
        acti_func.run_fn(in_copy, hidden_step);
      }
    }
  }
}

void FullyConnectedLayer::calcDerivative(RunLayerContext &context) {
  Tensor &weight = context.getWeight(weight_idx[FCParams::weight]);

  const Tensor &derivative_ = context.getIncomingDerivative(SINGLE_INOUT_IDX);
  Tensor &ret_ = context.getOutgoingDerivative(SINGLE_INOUT_IDX);

  if (!std::get<props::LoraRank>(fc_props).empty()) {
    // lora_qat: the backward runs on the same Q4_0 images as the forward
    // (straight-through estimator)
    Tensor &lora_A =
      loraQAT() ? a_fq : context.getWeight(lora_idx[LORAParams::loraA]);
    Tensor &lora_B =
      loraQAT() ? b_fq : context.getWeight(lora_idx[LORAParams::loraB]);

    if (quantizer == nullptr && isFrozenQuantizedBase(weight)) {
      // dx = dy * (W + s*A*B)^T. The frozen base term goes through the op table
      // (exact dequantization on the CPU, resident weight on an accelerator);
      // the LoRA term is (dy * B^T) * A^T * s, which avoids forming the dense
      // [in x out] product A*B.
      frozenOps(context)->fc_frozen_dgrad(derivative_, weight, ret_);
      TensorDim tmp_dim = derivative_.getDim();
      tmp_dim.width(lora_A.width());
      Tensor tmp(tmp_dim, true);
      frozenOps(context)->lora_dtmp(derivative_, lora_B, lora_scaling, tmp);
      // accumulate into ret_ (beta = 1) instead of building a full-size
      // temporary and adding it
      frozenOps(context)->lora_dx(tmp, lora_A, ret_);
    } else {
      Tensor w_deq = quantizer != nullptr
                       ? quantizer->dequantize(weight, ret_.getDataType())
                       : weight;
      Tensor lora_contrib = lora_A.dot(lora_B).multiply(lora_scaling);
      ret_.dot_deriv_wrt_1(w_deq.add(lora_contrib), derivative_, false, false);
    }
  } else {
    ret_.dot_deriv_wrt_1(weight, derivative_, false, false);
  }
}

namespace {
/** closes an asynchronous scope on every exit path */
struct AsyncScope {
  explicit AsyncScope(ComputeOps *o) : ops(o) { ops->async_begin(); }
  ~AsyncScope() { end(); }
  void end() {
    if (open) {
      open = false;
      ops->async_end();
    }
  }
  ComputeOps *ops;
  bool open = true;
};
} // namespace

bool FullyConnectedLayer::calcBackwardFused(RunLayerContext &context) {
  if (std::get<props::LoraRank>(fc_props).empty())
    return false;
  Tensor &weight = context.getWeight(weight_idx[FCParams::weight]);
  if (quantizer != nullptr || !isFrozenQuantizedBase(weight))
    return false;
  ComputeOps *ops = frozenOps(context);
  if (!ops->async_supported() ||
      !context.isGradientFirstAccess(lora_idx[LORAParams::loraTmp]))
    return false;

  Tensor &djdla = context.getWeightGrad(lora_idx[LORAParams::loraA]);
  Tensor &djdlb = context.getWeightGrad(lora_idx[LORAParams::loraB]);
  Tensor &djdtmp = context.getTensorGrad(lora_idx[LORAParams::loraTmp]);
  const Tensor &dy = context.getIncomingDerivative(SINGLE_INOUT_IDX);
  Tensor &ret_ = context.getOutgoingDerivative(SINGLE_INOUT_IDX);
  Tensor &input_ = context.getInput(SINGLE_INOUT_IDX);
  Tensor &loraA =
    loraQAT() ? a_fq : context.getWeight(lora_idx[LORAParams::loraA]);
  Tensor &loraB =
    loraQAT() ? b_fq : context.getWeight(lora_idx[LORAParams::loraB]);
  Tensor &loraTmp = context.getTensor(lora_idx[LORAParams::loraTmp]);
  auto doDA = [&]() {
    if (clFreezeA()) { // A is frozen: no dA product, a zero gradient
      if (context.isGradientFirstAccess(lora_idx[LORAParams::loraA]))
        djdla.setZero();
      return;
    }
    input_.dot_deriv_wrt_2(djdla, djdtmp, false, false, !context.isGradientFirstAccess(lora_idx[LORAParams::loraA]));
  };
  auto penalty = [&]() { clPenalty(layer_name_, loraB, djdlb); };

  // dx may share memory with the input (the planner reuses it), and dA reads
  // the input. So the base dx is only written back, at the end of its scope,
  // after dA has been computed.
  using clk = std::chrono::steady_clock;
  auto dur = [](clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };
  static struct Acc {
    double v[10] = {0};
    long n = 0;
    void print() {
      std::fprintf(stderr,
                   "FCBWD n=%ld | scope1: begin %.2f dtmp-call %.2f submit %.2f"
                   " dB-cpu %.2f end-wait %.2f | scope2: begin %.2f"
                   " dgrad-call %.2f submit %.2f dA-cpu %.2f end-wait %.2f |"
                   " lora_dx %.2f s\n",
                   n, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8],
                   v[9], v[10 - 1] * 0 + tail);
    }
    double tail = 0;
  } acc;
  acc.n++;
  auto t = clk::now();
  auto lap = [&](int i) {
    auto now = clk::now();
    acc.v[i] += dur(t, now);
    t = now;
  };
  // NNTR_FUSED_LORA=1: two accelerator round trips instead of three. The
  // adapter's dtmp and the frozen dgrad both read only dy, so they share one
  // flush (dB runs on the CPU meanwhile); the adapter's dx product then
  // queues under the dA product. Same arithmetic and order as below. Not taken
  // when dx may share memory with the input (dA must read X before dx lands).
  static const bool fused_bwd = [] {
    const char *v = std::getenv("NNTR_FUSED_LORA");
    return v != nullptr && v[0] == '1';
  }();
  if (fused_bwd) {
    const char *pa = reinterpret_cast<const char *>(ret_.getData());
    const char *pb = reinterpret_cast<const char *>(input_.getData());
    const bool shared = pa < pb + input_.bytes() && pb < pa + ret_.bytes();
    if (!shared) {
      ops->async_begin();
      ops->lora_dtmp(dy, loraB, lora_scaling, djdtmp);
      ops->fc_frozen_dgrad(dy, weight, ret_);
      ops->async_submit();
      loraTmp.dot_deriv_wrt_2(djdlb, dy, false, false, !context.isGradientFirstAccess(lora_idx[LORAParams::loraB]));
      ops->async_end();
      thread_local std::vector<float> acc;
      acc.resize(static_cast<size_t>(ret_.size()));
      ops->async_begin();
      const bool queued = ops->lora_dx_queue(djdtmp, loraA, acc.data());
      ops->async_submit();
      doDA();
      ops->async_end();
      if (queued) {
        float *d = ret_.getData<float>();
        for (size_t i = 0; i < acc.size(); ++i)
          d[i] += acc[i];
      } else {
        ops->lora_dx(djdtmp, loraA, ret_);
      }
      penalty();
      return true;
    }
  }
  {
    ops->async_begin();
    lap(0);
    ops->lora_dtmp(dy, loraB, lora_scaling, djdtmp);
    lap(1);
    ops->async_submit();
    lap(2);
    loraTmp.dot_deriv_wrt_2(djdlb, dy, false, false, !context.isGradientFirstAccess(lora_idx[LORAParams::loraB]));
    lap(3);
    ops->async_end();
    lap(4);
  }
  // With registered (zero-copy) activations the accelerator writes dx straight
  // into the pool, so if dx shares memory with the input the two must not be
  // in flight together: dA has to read X before dx lands.
  auto overlaps = [](const Tensor &a, const Tensor &b) {
    const char *pa = reinterpret_cast<const char *>(a.getData());
    const char *pb = reinterpret_cast<const char *>(b.getData());
    return pa < pb + b.bytes() && pb < pa + a.bytes();
  };
  if (overlaps(ret_, input_)) {
    doDA();
    lap(8);
    ops->async_begin();
    ops->fc_frozen_dgrad(dy, weight, ret_);
    ops->async_end();
    lap(9);
  } else {
    ops->async_begin();
    lap(5);
    ops->fc_frozen_dgrad(dy, weight, ret_);
    lap(6);
    ops->async_submit();
    lap(7);
    doDA();
    lap(8);
    ops->async_end();
    lap(9);
  }
  ops->lora_dx(djdtmp, loraA, ret_);
  acc.tail += dur(t, clk::now());
  if (acc.n % 392 == 0)
    acc.print();
  penalty();
  return true;
}

void FullyConnectedLayer::calcGradient(RunLayerContext &context) {

  /** (default) calcGradient - compute gradient of weight and bias */
  if (std::get<props::LoraRank>(fc_props).empty()) {
    Tensor &djdw = context.getWeightGrad(weight_idx[FCParams::weight]);
    djdw.setZero();

    const Tensor &derivative_ = context.getIncomingDerivative(SINGLE_INOUT_IDX);
    Tensor &input_ = context.getInput(SINGLE_INOUT_IDX);

    if (auto &disable_bias = std::get<props::DisableBias>(*layer_impl_props);
        disable_bias.empty() || disable_bias.get() == false) {
      Tensor &djdb = context.getWeightGrad(weight_idx[FCParams::bias]);
      djdb.setZero();

      if (context.isGradientFirstAccess(weight_idx[FCParams::bias])) {
        derivative_.sum({0, 1, 2}, djdb);
      } else {
        /// @todo optimize below by adding beta to Tensor::sum
        Tensor t = derivative_.sum({0, 1, 2});
        djdb.add_i(t);
      }
    }

    input_.dot_deriv_wrt_2(
      djdw, derivative_, false, false,
      !context.isGradientFirstAccess(weight_idx[FCParams::weight]));
  } else {
    /** (lora) calcGradient - compute gradients of LoRA params only */
    Tensor &djdla = context.getWeightGrad(lora_idx[LORAParams::loraA]);
    Tensor &djdlb = context.getWeightGrad(lora_idx[LORAParams::loraB]);
    Tensor &djdtmp = context.getTensorGrad(lora_idx[LORAParams::loraTmp]);

    const Tensor &derivative_ = context.getIncomingDerivative(SINGLE_INOUT_IDX);
    Tensor &input_ = context.getInput(SINGLE_INOUT_IDX);
    Tensor &loraB =
      loraQAT() ? b_fq : context.getWeight(lora_idx[LORAParams::loraB]);
    Tensor &loraTmp = context.getTensor(lora_idx[LORAParams::loraTmp]);
    // The forward already folded the scaling into loraTmp, so dB needs no
    // extra factor and the scaling is applied to the small d(loraTmp) below
    // instead of copying and scaling the full dY.
    const Tensor &lora_derivative_ = derivative_;

    loraTmp.dot_deriv_wrt_2(
      djdlb, lora_derivative_, false, false,
      !context.isGradientFirstAccess(lora_idx[LORAParams::loraB]));

    if (context.isGradientFirstAccess(lora_idx[LORAParams::loraTmp])) {
      frozenOps(context)->lora_dtmp(lora_derivative_, loraB, lora_scaling,
                                    djdtmp);
    } else {
      Tensor dtmp(djdtmp.getDim(), true);
      frozenOps(context)->lora_dtmp(lora_derivative_, loraB, lora_scaling,
                                    dtmp);
      djdtmp.add_i(dtmp);
    }
    if (clFreezeA()) {
      if (context.isGradientFirstAccess(lora_idx[LORAParams::loraA]))
        djdla.setZero();
    } else {
      input_.dot_deriv_wrt_2(
        djdla, djdtmp, false, false,
        !context.isGradientFirstAccess(lora_idx[LORAParams::loraA]));
    }
    clPenalty(layer_name_, loraB, djdlb);
  }
}

} /* namespace nntrainer */
