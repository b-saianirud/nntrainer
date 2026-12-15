# LoRA fine-tuning of Qwen3 on a phone NPU (nntrainer + ggml-hexagon bridge)

This branch is the exact code we run our experiments with. It trains a LoRA adapter on a 4-bit (Q4_0) Qwen3
on the Hexagon NPU of a Snapdragon phone, from the nntrainer `nntr_lora_train` binary. It contains the nntrainer
changes and, in `ggml-hexagon-bridge/`, a patch for the DSP bridge that lives in ggml-hexagon.
Nothing here is upstream-ready: the history keeps our WIP and profiling commits as they were.

## 0. Quick start: run it without building anything

`prebuilt/android-arm64-sm8850/` holds the exact binaries our experiments ran with (Android arm64, built for the
Snapdragon 8 Elite Gen 5 / HTP v81). `sample_data/` holds the SST-2 train and dev files used in section 5.
The Qwen3-0.6B model file is **not** in git (870 MB, over GitHub's 100 MB file limit): ask us for
`nntr_qwen3_0.6b_q40_embdfp32_ARM.bin` and its `nntr_config.json` and tokenizer files, or make one with
`nntr_quantize` (section 4).

```bash
adb shell mkdir -p /data/local/tmp/nntr
adb push prebuilt/android-arm64-sm8850/. /data/local/tmp/nntr/
adb push sample_data /data/local/tmp/nntr/data
adb push <model_dir> /data/local/tmp/nntr/model        # the Q4_0 ARM model, tokenizer, nntr_config.json
adb shell chmod +x /data/local/tmp/nntr/nntr_lora_train /data/local/tmp/nntr/nntr_quantize
```

then run the command in section 5 from `/data/local/tmp/nntr`.

md5 of the prebuilt files (the library pair `libggml-hexagon.so` + `libggml-htp-v81.so` is built from the bridge in
`ggml-hexagon-bridge/`; the rest from this branch):

```
5ebf12a4175e60d48ea5f5d06134242e  libnntrainer.so
dcfcd514b58e6a133d1dc21d19bd73b5  libcausallm.so
747fc0b1b6080ac9f469efe4e8dda007  libccapi-nntrainer.so
da68c58bbd704db64429c0d01a0b66a8  libggml-hexagon.so
657a478585a152c642121ed55e6bbe0d  libggml-htp-v81.so
f972666cbc596da9ac06703df20cd51f  libggml-base.so
50ca2c7bbaa20cd774237f814c07639f  libc++_shared.so
42a1d5a768b319b07836aab0ec0fdacc  nntr_lora_train
dbafe4a1a3b05b47bb60d157fb77b463  nntr_quantize
```

These binaries were built on our machines and contain our build paths. The DSP skeleton `libggml-htp-v81.so` is built with
the Qualcomm Hexagon SDK; check the SDK license before redistributing it elsewhere. Only the SM8850 (v81) phones were
tested; other chips need their own skeleton (section 3.2).

## 1. What is where

| Piece | Where | Pinned to |
|---|---|---|
| nntrainer (training, LoRA, QAT, NPU compute ops) | this branch | upstream `nntrainer/nntrainer` main at `22978a695`, plus 25 commits and one final commit |
| FastRPC bridge to the DSP (`nntr-htp-bridge.cpp`) | `ggml-hexagon-bridge/nntr-bridge-on-upstream.patch` | upstream `ggml-org/ggml` commit `d9fe7bff3d2bf4d077e25c654486d02c321734aa` |
| DSP kernels (HMX matmul, flash attention, queue) | upstream ggml-hexagon, **unchanged** (`src/ggml-hexagon/htp/`) | same upstream commit |

The bridge patch touches only the host side (4 files under `src/ggml-hexagon/`). It applies cleanly to that upstream
commit (checked with `git apply --check`). A newer upstream was not tried; upstream's hexagon code changed in
34 commits since, so expect to port.

How it fits together: layers call a compute-operator table and never name a backend. `HexagonComputeOps`
(`nntrainer/hexagon/hexagon_compute_ops.cpp`) overrides the Q4_0 GEMMs, the LoRA products, the tied head and
attention; everything else falls through to the CPU table. The ops call the bridge through `dlopen("libggml-hexagon.so")`,
so nntrainer does not link the Hexagon SDK. Without the library every op silently runs on the CPU.

## 2. Hardware and toolchain we used

- Phones: Snapdragon 8 Elite Gen 5 (SM8850, HTP v81): `SM-F976U` and `SM-S942U`. A phone whose DSP
  arch has no skeleton falls back to the newest older one (the SM-S958U, HTP v85, runs the v81 skeleton).
- Android NDK r26 (the bridge was built with r26d), `arm64-v8a`.
- Hexagon SDK 6.4.0.2 with Hexagon tools 19.0.04, only to build the DSP skeleton `libggml-htp-v81.so`.
- `adb` access to the phone. Everything below runs in `/data/local/tmp/<some dir>`.

## 3. Build

### 3.1 nntrainer (host library, trainer, quantizer)

```bash
ANDROID_NDK=/path/to/android-ndk ./Applications/CausalLM/build_android.sh -Denable-hexagon-cdsp=true
```

Our deployed build has these meson options: `buildtype=release`, `platform=android`, `enable-fp16=true`,
`enable-hexagon-cdsp=true`, `openblas-num-threads=1`, `enable-htp=false`. (`LORA_TRAINING.md` suggests
`-Dopenblas-num-threads=4`; our experiments did not use it.) Re-check these with
`meson configure builddir` if you change anything.

Incremental rebuild after editing a source file (this is what we do day to day, about 25 s for one file):

```bash
cd builddir/jni && ndk-build
```

Artifacts to push: `nntr_lora_train`, `nntr_quantize`, `libnntrainer.so`, `libccapi-nntrainer.so`, `libcausallm.so`,
`libggml-base.so`, `libc++_shared.so`.

### 3.2 Bridge and DSP skeleton

```bash
git clone https://github.com/ggml-org/ggml && cd ggml
git checkout d9fe7bff3d2bf4d077e25c654486d02c321734aa
git apply /path/to/ggml-hexagon-bridge/nntr-bridge-on-upstream.patch
cmake -B build-hex -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DGGML_HEXAGON=ON -DGGML_HEXAGON_HTP_BUILD_TYPE=Release \
  -DHEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.4.0.2 \
  -DHEXAGON_TOOLS_ROOT=/path/to/Hexagon_SDK/6.4.0.2/tools/HEXAGON_Tools/19.0.04
ninja -C build-hex
```

Outputs: `build-hex/src/ggml-hexagon/libggml-hexagon.so` (host side, about 11 s to rebuild after a bridge edit) and
`libggml-htp-v81.so` (DSP skeleton; only rebuilt when `htp/` changes). Put both next to `nntr_lora_train` on the phone.
The bridge looks beside `libggml-hexagon.so` for the newest skeleton not newer than the DSP it detects.

## 4. Model and data

Steps use tools that are in this repo; we have not re-run this exact chain from scratch for this handover, so
check the md5/size of what you produce against what you were given.

1. Download the Hugging Face model (`Qwen/Qwen3-0.6B`, or `Qwen/Qwen3-4B`) to a directory `HF/`.
2. Convert it to an nntrainer FP32 weight file (host Python with `torch` and `transformers`; CPU is fine for 0.6B):

   ```bash
   python3 Applications/CausalLM/res/qwen3/qwen3-4b/weight_converter.py \
       --model_path HF/ --output_name model_fp32/nntr_qwen3_0.6b_fp32.bin
   ```

3. Copy `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json` from `HF/` into
   `model_fp32/` and add `model_fp32/nntr_config.json` (start from `res/qwen3/qwen3-4b/nntr_config.json`: set
   `model_file_name` to the file above and `"model_tensor_type": "FP32-FP32"`).
4. Quantize on the ARM layout (the x86 layout gives NaN on a phone); `nntr_quantize` is in `prebuilt/` for the phone, or build the host one:

   ```bash
   nntr_quantize model_fp32 --fc_dtype Q4_0 --embd_dtype FP32 --isa ARM -o model_q4
   ```

   The output directory has the Q4_0 `.bin` and its `nntr_config.json`. The config we train with looks like this:

   ```json
   {"model_type": "CausalLM", "model_tensor_type": "Q4_0-FP32", "fc_layer_dtype": "Q4_0",
    "embedding_dtype": "FP32", "lmhead_dtype": "FP32",
    "model_file_name": "nntr_qwen3_0.6b_q40_embdfp32_ARM.bin",
    "lora_rank": 0, "lora_alpha": 0, "lora_target": [], "bad_word_ids": [], "fsu": false,
    "init_seq_len": 1024, "max_seq_len": 2048, "batch_size": 1, "num_to_generate": 512,
    "tokenizer_file": "<absolute path of tokenizer.json ON THE PHONE>"}
   ```

   **Gotcha:** `tokenizer_file` is an absolute path and must be edited to where the file lives on the phone. LoRA rank and alpha
   come from the `nntr_lora_train` flags, not from this file.

Data is a plain text file of chat-format samples, one after another; the trainer detects the format. An SST-2 sample
(from `sample_data/sst2_train.txt`):

```
<|im_start|>user
What is the sentiment of the following sentence? Answer with 1 for positive or 0 for negative, without further explanation. sentence: <text><|im_end|>
<|im_start|>assistant
1
```

The loss is on the last token by default; `--full_seq_loss` trains on every token. `sample_data/` has the SST-2 train (27,680 lines,
6,920 samples) and dev files. The LaMP-2 files we also use are not in this branch: ask us for them.

## 5. Run Qwen3-0.6B on the NPU (SST-2 example)

```bash
cd /data/local/tmp/mydir        # has the binaries, libs, model/ and data/
export LD_LIBRARY_PATH=. NNTR_NUM_THREADS=4 NNTR_USE_HEXAGON_CDSP=1 NNTR_WARMUP=20 NNTR_NO_SHUFFLE=1
./nntr_lora_train model data/sst2_train.txt --val_data data/sst2_dev.txt --max_val_samples 8 \
  --batch_size 4 --seq_len 96 --lora_rank 32 --lora_alpha 64 --lr 0.0001 --lr_decay_steps 1000 \
  --epochs 1 --clip_grad 1.0 --seed 42 --max_samples 128 --output adapter.bin
```

The adapter file is FP32 `loraA`/`loraB`. Add `--lora_qat` for quantization-aware (fake-quantized) adapters, and
`--lora_path <file>` to resume from an adapter. `--lr 0 --max_samples 8` plus a full `--val_data` gives an evaluation-only run.

Check the NPU is really used, because a silent fallback still finishes with a plausible loss. The log must contain
`ggml-hex: Hexagon Arch version v81`, `nntr-htp-bridge: allocated Q4 weight arena` and `nntr-htp-bridge: flash_attn called`.
Then compare with a CPU run (same command with `NNTR_USE_HEXAGON_CDSP` **unset**); per-step losses agree to about 0.05%
(FP16 accumulation on the matrix unit).

### Environment variables

| Variable | Effect |
|---|---|
| `NNTR_USE_HEXAGON_CDSP` | NPU on if the variable is **set to anything**. `=0` does **not** turn it off; unset it. (This produced one invalid ablation of ours.) |
| `NNTR_HEXAGON_ASYNC=0` | disables the asynchronous queue (default on); this one is value-checked |
| `NNTR_NUM_THREADS` | nntrainer's own thread pool (not OpenBLAS) |
| `NNTR_DYN_SEQ=1` | shrink each batch to its real length (we use it only with batch size 1 and last-token loss; the reference runs below do not set it) |
| `NNTR_GRAD_ACCUM=K` | average K micro-batch gradients before an optimizer step |
| `NNTR_ATTN_BATCHED=1` | batch the attention dispatches (used in our LaMP-2 runs, not in the reference runs below) |
| `NNTR_FUSED_LORA` | fused LoRA forward/backward |
| `NNTR_WARMUP` | warm-up steps before timing is reported |
| `NNTR_NO_SHUFFLE=1` | fixed sample order (for bit-exact comparisons) |
| `NNTR_LORA_FREEZE_A`, `NNTR_GRAM_OUT`, `NNTR_GRAM_IN`, `NNTR_GRAM_LAMBDA`, `NNTR_GRAM_BETA` | experimental continual-learning switches (frozen `A`, Gram statistic, penalty); documented at the top of `nntrainer/layers/fc_layer.cpp`. Not validated. |

### Reference results from our setup (so you can check yours)

Qwen3-0.6B, SST-2, batch 4, sequence 96, rank 32, one SM8850 phone, our SST-2 file, `NNTR_NO_SHUFFLE=1`:

| Run | Per step | Adapter md5 (first 8) |
|---|---|---|
| CPU only | about 24 s | `fbfc9ece` after 32 samples |
| NPU, queue off | about 2.0 s | `6be3bc05` after 32 samples |
| NPU, queue on | about 1.85 s | `6be3bc05` after 32 samples |

Queue on and off must give the same adapter. The md5 values hold only with our data file and our build, so treat them as
a self-consistency check, not a golden value. Keep the phone cool (we wait for the hottest CPU thermal zone to fall
below 36-40 C before each timed run); timings drift by 10% or more when it is hot.

## 6. Where Qwen3 is wired in (what to touch for a new model)

- `Applications/CausalLM/models/qwen3/qwen3_causallm.cpp`, `models/transformer.cpp`: graph construction. FC layers get
  `engine=htp` through `withHexagonEngine()`; attention (`mha_core`) is tagged `engine=htp` for training.
- `Applications/CausalLM/layers/mha_core_train.cpp`: attention forward/backward for training, calling the DSP.
- `Applications/CausalLM/lora_train.cpp`, `train_qwen3_lora.cpp`: data pipeline and the `nntr_lora_train` driver.
- `nntrainer/layers/fc_layer.cpp`: frozen Q4_0 base plus LoRA (`A`, `B`), QAT, the transposed-Q4 backward.
- `nntrainer/hexagon/hexagon_compute_ops.cpp`: the operator table that talks to the bridge.
- `ggml-hexagon-bridge/`: bridge ops (Q4_0 and FP16 GEMM, flash attention forward/backward, weight upload and streaming).

Assumptions Qwen3 satisfies that a new model may not: attention-only blocks with GQA, `head_dim` 128, Q4_0 FC weights,
tied or FP32 head, at most 1024 activation rows (`batch * seq`) per accelerated matmul (larger falls back to the CPU),
no sliding window and no logit softcapping in the training path. A model with convolution, recurrent or state-space
layers needs a backward for them in nntrainer and, to run on the NPU, a bridge op. We have not tried any other model.

## 7. Known limits and traps

- `NNTR_USE_HEXAGON_CDSP` is presence-checked (see the table).
- Q4_0 files are platform specific: use `nntr_quantize --isa ARM` for the phone.
- The deployed `libggml-hexagon.so` must come from the same bridge as the host library; mixing versions fails at session start.
- Only attention-only Qwen3 (0.6B and 4B) has been run. Speed numbers need a cooled phone.
- The 4B model needs weight streaming (the ring); see `NNTR_HTP_RING_*` in `hexagon_compute_ops.cpp`.
- `LORA_TRAINING.md` in `Applications/CausalLM/` documents the training code, the NaN investigations and the CPU path in detail.
