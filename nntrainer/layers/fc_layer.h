// SPDX-License-Identifier: Apache-2.0
/**
 * Copyright (C) 2020 Parichay Kapoor <pk.kapoor@samsung.com>
 *
 * @file   fc_layer.h
 * @date   14 May 2020
 * @brief  This is Fully Connected Layer Class of Neural Network
 * @see    https://github.com/nntrainer/nntrainer
 * @author Jijoong Moon <jijoong.moon@samsung.com>
 * @bug    No known bugs except for NYI items
 *
 */

#ifndef __FC_LAYER_H__
#define __FC_LAYER_H__
#ifdef __cplusplus

#include <acti_func.h>
#include <common_properties.h>
#include <layer_impl.h>

#include <vector>
#include <utility>
#include <unordered_map>
#include <string>
#include <mutex>

namespace nntrainer {

/**
 * @class   FullyConnecedLayer
 * @brief   fully connected layer
 */
class FullyConnectedLayer : public LayerImpl {
public:
  /**
   * @brief     Constructor of Fully Connected Layer
   */
  FullyConnectedLayer();

  /**
   * @brief     Destructor of Fully Connected Layer
   */
  ~FullyConnectedLayer() = default;

  /**
   *  @brief  Move constructor.
   *  @param[in] FullyConnected &&
   */
  FullyConnectedLayer(FullyConnectedLayer &&rhs) noexcept = default;

  /**
   * @brief  Move assignment operator.
   * @parma[in] rhs FullyConnectedLayer to be moved.
   */
  FullyConnectedLayer &operator=(FullyConnectedLayer &&rhs) = default;

  /**
   * @copydoc Layer::finalize(InitLayerContext &context)
   */
  void finalize(InitLayerContext &context) override;

  /**
   * @copydoc Layer::forwarding(RunLayerContext &context, bool training)
   */
  void forwarding(RunLayerContext &context, bool training) override;

  /**
￼   * @copydoc Layer::incremental_forwarding(RunLayerContext &context, unsigned
￼   * int from, unsigned int to, bool training)
￼   */
  void incremental_forwarding(RunLayerContext &context, unsigned int from,
                              unsigned int to, bool training) override;

  /**
   * @copydoc Layer::calcDerivative(RunLayerContext &context)
   */
  void calcDerivative(RunLayerContext &context) override;

  /**
   * @copydoc Layer::calcGradient(RunLayerContext &context)
   * @note
   * [note for LoRA] implicit calcDerivative is implicitly applied.
   * The weight is already updated with the LoRA's (W = W + W_lora)
   */
  void calcGradient(RunLayerContext &context) override;

  /**
   * @copydoc Layer::calcBackwardFused(RunLayerContext &context)
   * @details LoRA on a frozen quantized base, when the op table can run an
   * asynchronous scope: the derivative products go to the accelerator while
   * the CPU computes dB, then dA.
   */
  bool calcBackwardFused(RunLayerContext &context) override;

  /**
   * @copydoc Layer::exportTo(Exporter &exporter, ml::train::ExportMethods
   * method)
   */
  void exportTo(Exporter &exporter,
                const ml::train::ExportMethods &method) const override;

  /**
   * @copydoc Layer::getType()
   */
  const std::string getType() const override {
    return FullyConnectedLayer::type;
  };

  /**
   * @copydoc Layer::supportBackwarding()
   */
  bool supportBackwarding() const override { return true; }

  /**
   * @copydoc Layer::setProperty(const PropertyType type, const std::string
   * &value)
   */
  void setProperty(const std::vector<std::string> &values) override;

  /**
   * @copydoc Layer::setBatch(RunLayerContext &context, unsigned int batch)
   */
  void setBatch(nntrainer::RunLayerContext &context,
                unsigned int batch) override;

  /**
   * @copydoc Layer::pack(RunLayerContext &context)
   */
  void pack(RunLayerContext &context) override;

  static constexpr const char *type = "fully_connected";

private:
  float lora_scaling;
  std::tuple<props::Unit, props::LoraRank, props::LoraAlpha,
             props::FusedActivation, props::PlanLastRowOnly, props::LoraQAT>
    fc_props;                             /**< fc layer properties :
                                                unit - number of output neurons,
                                                lora_rank - rank of lora (optional)
                                                lora_scaling - scaling factor of LoRA apply, i.e.,
                                             lora_scaling = alpha / lora_rank
                                                fused_activation - inline activation
                                             applied after GEMM+bias
                                                plan_last_row_only - plan the output at height 1
                                             because only the last row is ever produced */
  std::array<unsigned int, 2> weight_idx; /**< indices of the weights */
  std::array<unsigned int, 4> lora_idx;   /**< indices of the lora weights */
  std::unique_ptr<nntrainer::Quantizer> quantizer;
  bool skip_prefill = false;

  /** Per-block Q4_0 quantization-aware training of the LoRA factors
   *  (lora_qat). The forward runs on the Q4_0 images a_fq/b_fq of loraA/loraB;
   *  the backward products use the same images and the gradients flow to the
   *  FP32 masters unchanged (straight-through). The images live in layer-owned
   *  buffers of fixed address, because an accelerator keys its device copies of
   *  the factors by address. */
  Tensor a_fq, b_fq;
  std::vector<float> lora_a_block_d, lora_b_block_d; /**< EMA block scales */
  float qat_momentum = 0.1f;
  bool loraQAT() const {
    return !std::get<props::LoraQAT>(fc_props).empty() &&
           std::get<props::LoraQAT>(fc_props).get();
  }
  /** x -> Q4_0 image in out (same shape; allocated on first use); scales are
   *  updated by EMA when update is set */
  void fakeQuantizeQ4_0(const Tensor &x, Tensor &out,
                        std::vector<float> &block_d, bool update);
  std::string layer_name_; /**< captured in finalize(); keys the registry */

public:
  /** EMA block scales of a layer's two LoRA factors (A, B), published after
   *  every QAT forward so the application can write the adapter as Q4_0 with
   *  exactly the scales it trained against. Empty before the first forward. */
  static std::pair<std::vector<float>, std::vector<float>>
  getRegisteredBlockScales(const std::string &layer_name);

private:
  ActiFunc acti_func; /**< inline fused activation; inert unless
                           fused_activation is set by the FusionRealizer */
};
} // namespace nntrainer

#endif /* __cplusplus */
#endif /* __FC_LAYER_H__ */
