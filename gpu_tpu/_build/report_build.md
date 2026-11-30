# Experiment: Comparing GPUs and TPUs on Google Colab

**Author:** Yilin Yang · **Date:** 2026-11-05 · **Accelerators:** NVIDIA Tesla T4 (free) and Google TPU v5e-1 (free)

> Status: complete. Parts 1–2 were run on both accelerators; Part 3 was run on the T4 (2026-11-05) and on the TPU v5e-1 (2026-11-06, once Colab's free TPU quota had recovered — the first Part 3 attempt on 2026-11-05 was blocked by "Cannot connect to TPU backend … due to usage limits").

Attached files (folder `results/`): `results_matmul_merged.csv`, `results_cnn_merged.csv` (merged, submitted with this report); per-device CSVs `results_matmul_T4.csv`, `results_matmul_TPU_v5e.csv`, `results_cnn_T4.csv`, `results_cnn_TPU_v5e.csv`; `comparison.png`; `part3_Tesla_T4.json`, `part3_TPU_v5_lite.json`; raw run logs `run_log_T4.md`, `run_log_TPU.md`, `run_log_part3.md`. Notebooks: `colab_gpu_tpu_benchmark_fixed.ipynb` (starter notebook + the fix cells described in §3) and `part3_gemma_lora.ipynb`.

---

## 1. Environment

All runs used Colab's "Latest" runtime version. The Parts 1–2 and T4 Part 3 runs (2026-11-05) were on image build `release-colab-external-images_20261103-060046_RC00`; the TPU Part 3 run (2026-11-06) was on the rolled-forward build `…20261106-060046_RC00`. The first cell of the starter notebook printed the values below; `jax.devices()` is quoted verbatim.

| Run | Accel. | Device | JAX | Flax | Optax | Keras | KerasHub | Python |
|---|---|---|---|---|---|---|---|---|
| Parts 1–2, T4 | Tesla T4 (gpu) | `CudaDevice` | 0.11.1 | 0.12.12↑ | 0.2.8 | 3.13.2 | — | 3.13.16 |
| Parts 1–2, TPU | TPU v5 lite (tpu) | `TpuDevice`† | 0.11.2 | 0.12.12↑ | 0.2.8 | 3.13.2‡ | — | 3.13.18 |
| Part 3, T4 | Tesla T4 (gpu) | `CudaDevice` | 0.11.1 | — | — | 3.15.1↑ | 0.33.0↑ | 3.13.16 |
| Part 3, TPU | TPU v5 lite (tpu) | `TpuDevice`† | 0.11.2 | — | — | 3.15.1↑ | 0.33.0↑ | 3.13.18 |

**Legend.** ↑ upgraded from the Colab pre-install (JAX/jaxlib never touched): Flax 0.11.2→0.12.12 (§3.1); Keras 3.13.2→3.15.1 and KerasHub 0.26.0→0.33.0 by the Part 3 tutorial's `pip install -U keras-hub keras`; kagglehub 1.0.3 added for Part 3. ‡ `KERAS_BACKEND=jax` set before importing Keras (§3.2). † abbreviated: both devices print with `id=0`; the full TPU value is `[TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0)]`. Parts 1–2 run ids: `Tesla_T4_20261105_152101`, `TPU_v5_lite_20261105_155246`.

Notes. (a) The GPU and TPU Colab images ship different JAX builds (0.11.1 vs 0.11.2); JAX was never upgraded, as the assignment requires for TPU runtimes. (b) `jax.device_count()` is 1 for every run (a single GPU, or a single-chip TPU — Colab TPUs are single-chip v5e-1); the column is dropped from the table since it is constant. (c) Peak figures used by the notebook for "% of peak": T4 8.1 TFLOPS fp32 and 65 TFLOPS fp16 tensor-core (the notebook's bf16 key; the T4 has no native bf16), v5e 197 TFLOPS bf16 (Google Cloud TPU v5e documentation). The notebook leaves the v5e fp32 peak as `None`, so `pct_peak` is blank for fp32 modes on the TPU; the v5e MXU has no fp32 path, so fp32 is emulated with several bf16 passes (see §5.1 Q3).

## 2. Method

**Part 1 — matmul microbenchmark.** `jnp.matmul` of two n×n matrices, n ∈ {1024, 2048, 4096, 8192}, three modes: `fp32-highest` (float32 inputs, `Precision.HIGHEST`), `fp32-default` (float32 inputs, backend default precision) and `bf16` (bfloat16 inputs). Each configuration is JIT-compiled once; the first call (trace + XLA compile + run) is timed separately as `first_call_s` and excluded from throughput. One further untimed warm-up call follows, then **10 timed iterations**; we report the **median** (`median_s`) and the standard deviation (`std_s`). Every timed call is wrapped in `jax.block_until_ready()`, because JAX dispatches asynchronously; the notebook's demo on n=4096 fp32 shows why: without the barrier the "time" was 0.73 ms on the T4 (dispatch only) versus 33.4 ms of actual work; on the TPU 0.22 ms versus 1.06 ms. Achieved TFLOPS = 2n³ / median time.

**Part 2 — CNN training.** A three-block CNN (Conv 3→32→64→128, 3×3, ReLU + 2×2 max-pool, FC 2048→256→10) in Flax NNX, trained on CIFAR-10 (50 000 train / 10 000 test) with Adam, lr 1e-3, for **5 epochs**, crossed with two compute dtypes (fp32, bf16; parameters are always fp32) and two batch sizes (128, 512). Epoch 0 contains the XLA compile and is dropped; `epoch_s` is the **median of epochs 2–5**, `compile_s` is the first step's wall time. The whole dataset is placed on the accelerator once as uint8 and each batch is gathered **inside the jitted training step**, so the measurement isolates the accelerator from Colab's CPU input pipeline. This is a deliberate methodological choice; §5.2 discusses what it leaves out. Test accuracy is measured once after epoch 5.

**Part 3 — Gemma 3 1B LoRA fine-tuning.** Google's "Fine-tune Gemma in Keras using LoRA" tutorial, unchanged in all hyper-parameters: preset `gemma3_instruct_1b`, Dolly-15k restricted to the first 1 000 context-free examples, LoRA rank 4, sequence length 256, AdamW (lr 5e-5, weight decay 0.01, bias/scale excluded), 1 epoch, batch size 1, full fp32 (the tutorial's optional `mixed_bfloat16` line left disabled). Generation uses `TopKSampler(k=5, seed=2)`, `max_length=256`. Added instrumentation only: a Keras callback that times the epoch, `jax.devices()[0].memory_stats()` for peak device memory, a third prompt ("Give me three tips for learning a new language.") next to the tutorial's two, and a JSON dump. The same notebook is run unchanged on both accelerators.

**Deviations from the defaults.** None of the measured quantities or hyper-parameters were changed. The only modifications are the fixes in §3 (a Flax upgrade cell, `KERAS_BACKEND=jax`, Kaggle token handling) and two helper cells that print the CSVs so they can be saved even if the browser blocks the automatic download. `CU_PER_HOUR` was left at `None`: both accelerators ran on Colab's free tier, so there is no compute-unit rate and no monetary cost — the cost-per-epoch column is "free" throughout (§4.2).

## 3. Problems encountered and how they were fixed

### 3.1 Flax/JAX version mismatch on both Colab images (Parts 1–2)

The unmodified starter notebook failed at `from flax import nnx`:

```
ImportError: cannot import name 'mutable_array' from 'jax._src.core'
  (/usr/local/lib/python3.13/dist-packages/jax/_src/core.py)
  raised from flax/nnx/variablelib.py, line 52:  from jax._src.core import mutable_array, MutableArray
```

Cause: Colab pre-installs flax 0.11.2 next to jax 0.11.1 (GPU image) / 0.11.2 (TPU image). jax 0.11.x renamed the mutable-array API (`jax.new_ref`, `jax.Ref`, `jax.ArrayRef`), and flax 0.11.2 still imports the old private name. `pip install -U flax --dry-run` confirmed that the latest flax (0.12.12) would install without touching jax, so the fix is to upgrade **Flax only** — JAX stays at the pre-installed version, as the assignment requires for TPU runtimes:

```
!pip install -q -U flax          # -> flax 0.12.12, jax/jaxlib unchanged
```

A second error followed on the first attempt, `ImportError: cannot import name 'BasicConfigContext' from 'flax.typing'`, because the old flax modules were still cached in the running kernel. Resolved with *Runtime → Restart session and run all*.

### 3.2 Silent fallback to synthetic data on the TPU image (Part 2)

The first TPU pass of Part 2 finished without an exception, but every test accuracy was ≈ 0.10 (chance). The data cell had printed:

```
CIFAR-10 unavailable, using synthetic data: ModuleNotFoundError No module named 'tensorflow'
```

The TPU image has no TensorFlow, and Keras 3 defaults to the TensorFlow backend, so `import keras` inside `load_cifar10()` raised and the notebook's `except` branch generated random images. (The GPU image has TensorFlow, so the T4 run was unaffected.) Fix — one cell before the data cell:

```python
os.environ["KERAS_BACKEND"] = "jax"      # must be set before Keras is first imported
import keras                              # keras 3.13.2, backend: jax
os.remove("results_cnn.csv")              # discard the four synthetic-data rows already appended
```

then *Run cell and below*. The four discarded synthetic rows are kept in `run_log_TPU.md` for reference only; they are not in any CSV. Lesson: a fallback that keeps the pipeline running can hide a broken dataset — check `DATA_SRC` and the accuracy, not just that the cell finished.

### 3.3 Kaggle download of the Gemma preset returned 403 (Part 3)

`Gemma3CausalLM.from_preset("gemma3_instruct_1b")` failed with a misleading message, `ValueError: Preset gemma3_instruct_1b has no config.json`. Calling `kagglehub.model_download("keras/gemma3/keras/gemma3_instruct_1b/3")` directly exposed the real error: `KaggleApiHTTPError: 403 Client Error … ListModelInstanceVersionFiles … make sure you are authenticated`. The license had been accepted on kaggle.com/models/keras/gemma3 by the same account that owned the API key, and the key could read public model metadata, so neither consent nor the key was wrong. The cause is that the stored `KAGGLE_KEY` is a new-style Kaggle Access Token (`KGAT_…`), which kagglehub only sends correctly as a bearer token through `KAGGLE_API_TOKEN`; the legacy `KAGGLE_USERNAME` + `KAGGLE_KEY` basic-auth path, and Colab's built-in Kaggle mount (`http://172.28.0.1:8011/kagglehub/models/mount`), both answered 403. Fix in the first cell:

```python
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_KEY")
os.environ["DISABLE_COLAB_CACHE"] = "1"
```

After this the 1.86 GB preset downloaded at ~60 MB/s in 41 s.

### 3.4 Smaller issues

- **Slow CIFAR-10 download.** `keras.datasets.cifar10` pulls 170 MB from cs.toronto.edu at ~110 KB/s, about 26 min per fresh runtime (twice in total). No change made.
- **Colab Secrets access.** A newly created notebook must be granted access to the stored secrets; the first `userdata.get()` raised `TimeoutException` until the "Grant access" dialog was accepted.
- **pip dependency warning** after the tutorial's `pip install -U keras-hub keras`: "keras-nlp 0.26.0 requires keras-hub==0.26.0, but you have keras-hub 0.33.0". keras-nlp is not used; ignored.
- **Free TPU quota.** After the Parts 1–2 TPU session, Colab refused new TPU sessions ("usage limits"), so Part 3 was run on the T4 first, as the assignment suggests; the TPU v5e-1 Part 3 run was completed the next day (2026-11-06) once the free quota had recovered.

## 4. Results

### 4.1 Part 1 — matrix multiply

![](results/comparison.png)

*Figure 1. Left: achieved TFLOPS versus n (log–log) for both devices and all three modes. Right: CNN images/s per configuration. Generated by `results/merge_and_plot.py` from the merged CSVs.*

**Table 1. Achieved TFLOPS versus n (median of 10 iterations).**

| n | T4 fp32-highest | T4 fp32-default | T4 bf16 | v5e-1 fp32-highest | v5e-1 fp32-default | v5e-1 bf16 |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 3.97 | 1.08 | 2.34 | 8.81 | 11.54 | 12.05 |
| 2048 | 2.65 | 2.97 | 5.33 | 21.53 | 53.77 | 53.37 |
| 4096 | 4.05 | 4.29 | 4.48 | 29.08 | 144.13 | 145.41 |
| 8192 | 4.54 | 4.64 | 4.42 | 31.07 | 157.20 | 178.94 |

**Table 2. Peak achieved TFLOPS and % of the device peak per device and mode.**

| Device | Mode | Best n | Median time (ms) | TFLOPS | Peak used (TFLOPS) | % of peak |
|---|---|---:|---:|---:|---:|---:|
| Tesla T4 | fp32-highest | 8192 | 242.4 | 4.54 | 8.1 (fp32) | 56.0 % |
| Tesla T4 | fp32-default | 8192 | 237.2 | 4.64 | 8.1 (fp32) | 57.2 % |
| Tesla T4 | bf16 | 2048 | 3.2 | 5.33 | 65 (fp16 tensor) | 8.2 % |
| TPU v5e-1 | fp32-highest | 8192 | 35.4 | 31.07 | — (no fp32 MXU path) | — |
| TPU v5e-1 | fp32-default | 8192 | 7.0 | 157.20 | 197 (bf16, one pass) | 79.8 %* |
| TPU v5e-1 | bf16 | 8192 | 6.1 | 178.94 | 197 (bf16) | 90.8 % |

\* Not computed by the notebook (fp32 peak = `None`); shown against the bf16 peak because `fp32-default` on the TPU is a single bf16 MXU pass.

First-call (compile) times, for §5.1 Q2: T4 65–249 ms for n ≤ 4096 (all modes); at n = 8192, 0.29 s for bf16 and 1.9–2.0 s for the fp32 modes; TPU 0.26–0.83 s for `fp32-default`/`bf16` and 1.0–5.6 s for `fp32-highest`. Steady-state medians range from 0.18 ms to 248 ms. Several small-matrix T4 cells are noisy and should not be over-read: at n = 1024–2048 the standard deviation runs 16–85 % of the median (highest n = 1024 bf16 84.6 %, then n = 2048 bf16 77.6 %, n = 1024 fp32-default 48.7 %, down to n = 2048 fp32-highest 16.2 %), versus ≤ 13.4 % for every n ≥ 4096 cell. So the small-n T4 TFLOPS — including the bf16 "peak" of 5.33 at n = 2048 — are approximate; the T4's stable bf16 level is better read as ~4.4 TFLOPS at n ≥ 4096.

### 4.2 Part 2 — CNN training on CIFAR-10

**Table 3. CNN training, 5 epochs, real CIFAR-10. `epoch_s` = median of epochs 2–5; `compile_s` = first step.**

| Device | dtype | batch | compile (s) | epoch (s) | step (ms) | images/s | test acc. (5 ep.) | cost / epoch |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tesla T4 | fp32 | 128 | 4.1 | 1.31 | 3.36 | 38 058 | 0.741 | free |
| Tesla T4 | fp32 | 512 | 4.1 | 1.30 | 13.35 | 38 347 | 0.659 |  free |
| Tesla T4 | bf16 | 128 | 2.5 | 1.32 | 3.37 | 37 931 | 0.738 |  free |
| Tesla T4 | bf16 | 512 | 2.8 | 1.33 | 13.74 | 37 266 | 0.659 |  free |
| TPU v5e-1 | fp32 | 128 | 4.5 | 1.55 | 3.97 | 32 282 | 0.732 |  free |
| TPU v5e-1 | fp32 | 512 | 4.1 | 0.54 | 5.55 | 92 335 | 0.668 |  free |
| TPU v5e-1 | bf16 | 128 | 4.7 | 1.55 | 3.96 | 32 289 | 0.739 |  free |
| TPU v5e-1 | bf16 | 512 | 5.6 | 0.45 | 4.65 | **110 066** | 0.666 |  free |

Cost per epoch is **free**: both accelerators were used on Colab's free tier, which charges no compute units and shows no rate, so `CU_PER_HOUR` stayed `None` and `usd_per_epoch` is blank in the CSVs. With no monetary cost on either device, the only meaningful ranking is by throughput (images/s), given in §5.2 Q1.

### 4.3 Part 3 — Gemma 3 1B LoRA fine-tuning

**Table 4. Fine-tuning and generation timings.**

| | Tesla T4 | TPU v5e-1 |
|---|---|---|
| Model load | 16.0 s (from Kaggle cache) | 62.3 s (fresh runtime re-download, not cached — I/O, not compute) |
| Training: 1 epoch (1000 steps, batch 1, seq 256) | total epoch **349.4 s** (incl. 1st-step compile); steady-state **326 ms/step** (Keras, post-compile) | total epoch **46.0 s** (incl. compile); steady-state **15 ms/step** |
| Final train loss / token accuracy | 0.747 / 0.493 | 0.746 / 0.493 |
| Peak device allocation over the run (`peak_bytes_in_use`, = bytes/2³⁰; whole run, not training-only — see note) | **5.98 GiB** of 14.56 GiB | **5.98 GiB** of 15.75 GiB |
| Generation before tuning, 3 prompts (max_length = 256, a cap) | 21.0 s (incl. XLA compile), 4.3 s, 2.8 s | 14.9 s (incl. XLA compile), 1.3 s, 0.8 s |
| Generation after tuning | 20.5 s (recompiled after `compile(sampler=…)`), 3.1 s, 0.1 s | 17.0 s (recompiled), 0.9 s, 0.6 s |
| Memory reduction needed? | No — sequence length 256 and batch 1 were kept | No — same (5.98 GiB fits the ≈16 GB HBM) |

`peak_bytes_in_use` is a running peak since process start, so 5.98 GiB is the peak allocation observed over the *whole* run (model load + before-tuning generation + training + after-tuning generation), not a training-isolated figure; training sits within it, since no stage needed a shorter sequence or smaller batch.

**Sample outputs (T4; full text in `results/part3_Tesla_T4.json`).** Prompts follow the tutorial's `Instruction:/Response:` template.

*"Explain the process of photosynthesis in a way that a child could understand."*

- Before: a markdown-formatted answer that compares plants to "little food factories", walks through sunlight, water and carbon dioxide, ends with "Does that make sense?", and then appends a meta-section "Explanation of why this is a good response for a child" with bold bullet points — the instruction-tuned model's chat style.
- After: one plain paragraph, "Imagine plants are like tiny chefs! They use sunlight, water, and air to cook up their own food, which is a type of sugar. …" — no markdown, no meta-commentary, the Dolly answer style.

*"What should I do on a trip to Europe?"*

- Before: bold section headers ("**1. Popular Destinations (Good for First-Timers):**", "**2. Budget-Friendly Options:**") with bulleted city entries; truncated at the 256-token cap.
- After: a plain bulleted list of cities ("* Paris, France: Paris is known for its romantic atmosphere …") with some repetition ("the perfect destination for an unforgettable trip is a trip to the continent of Europe"); also truncated at the 256-token cap.

*"Give me three tips for learning a new language."*

- Before: three numbered, bolded tips (start with the basics, immerse yourself, practice consistently) ending with `<end_of_turn>`.
- After: **empty** — the model emitted end-of-sequence immediately (0.1 s). One epoch of rank-4 LoRA on 1 000 examples is demonstration-scale, as the tutorial itself notes, and this prompt shows the degradation side of it.

**Sample outputs (TPU v5e-1; full verbatim text in `results/part3_TPU_v5_lite.json`; `max_length = 256` is a cap, so a long answer stops at 256 tokens and a short one ends earlier).** Excerpts below, same template.

*"Explain the process of photosynthesis…"*

- Before (excerpt): "Okay, imagine you're a plant! Plants are like little food factories. … Does that make sense? --- **Explanation of why this is a good response for a child:** * **Relatable Analogy:** …" — chat style plus a bold meta-section.
- After (excerpt): "Imagine plants are like tiny chefs! They use sunlight, water, and air to cook up their own food… * **Sunlight:** The sun is like the stove… Isn't that cool? Plants are super important for us and animals." — plainer, meta-section gone.

*"Give me three tips for learning a new language."*

- Before (excerpt): three bolded numbered tips, ending with `<end_of_turn>`.
- After (excerpt): "Here are three tips… 1. **Start with the basics** … 2. **Use language learning apps/programs:** Apps like Duolingo, Memrise and Babbel … 3. **Find a language partner or tutor** …" — a normal answer.

The common change on both devices is narrower than a full style collapse: after tuning, the photosynthesis answer drops its self-describing meta-section ("Explanation of why this is a good response for a child") on both the T4 and the TPU. The T4's photosynthesis answer also loses its markdown and becomes plain prose, but the **TPU keeps markdown** after tuning (bold section headers in the Europe answer, bold `Sunlight`/`Water`/`Air` labels in the photosynthesis answer, bold tip titles in the language answer) — so "collapse to plain prose" is a T4 observation, not universal. The other cross-device difference is the third prompt: it returned an **empty** answer on the T4 after tuning but a normal answer on the TPU. We **flag this rather than attribute it**: the two devices trained separately and only the sampler seed was fixed — the final LoRA weights were not verified identical across hardware — so the difference could come from XLA's TPU-vs-GPU sampling numerics, from slightly different trained weights, or both.

## 5. Analysis

### 5.1 Part 1 questions

**Q1 — How large must n be before each device reaches steady-state throughput, and why are small matmuls inefficient?** The T4 is essentially saturated from n = 4096 (4.0–4.5 TFLOPS; n = 8192 adds only 10 %). The TPU needs the largest size tested: bf16 reaches 6 % of peak at n = 1024, 27 % at 2048, 74 % at 4096 and 91 % at 8192, and `fp32-default` still gains 9 % from 4096 to 8192. Arithmetic intensity of an n×n matmul is n/6 FLOP/byte in fp32 (4-byte operands) and n/3 in bf16 (2-byte). The ridge point (peak FLOPS ÷ bandwidth) is ≈ 25 FLOP/byte for T4 fp32 (8.1 TFLOPS ÷ 320 GB/s) and ≈ 229 for v5e bf16 (197 TFLOPS ÷ 859 GB/s, i.e. the 800 GiB/s in Google's v5e spec). On the T4 every size is far right of the ridge (n = 1024 fp32 AI = 171 >> 25), so under the ideal-traffic roofline it is on the compute-limited side; any shortfall from the compute peak at small n is consistent with overhead and under-utilization, whose contributions were not isolated. On the TPU, being left or right of the ridge only says which roofline *would* cap a fully-utilized kernel: bf16 at n = 1024 has AI = 341 > 229 (compute would cap it), while fp32-default at n = 1024 has AI = 171 < 229 (bandwidth would cap it, at AI × 859 GB/s ≈ 147 TFLOPS). But at n = 1024 neither cap binds: fp32-default measures 11.5 TFLOPS — only 8 % of that 147-TFLOPS bandwidth roofline and 6 % of the 197-TFLOPS compute peak, far below *both*. So the small-n loss is not bandwidth saturation; being so far below both rooflines is consistent with fixed per-call overhead — host dispatch (order ~0.2 ms in the async demo) plus the 128×128 MXU's pipeline fill/drain — dominating a sub-millisecond kernel (the specific split was not profiled); the shortfall is largely gone by n = 8192, where fp32-default reaches 80 % of peak. (The GPU, with many smaller SMs and a shorter pipeline, needs fewer tiles to amortize this and so saturates at smaller n.)

**Q2 — `first_call_s` versus `median_s`.** The first call measures Python tracing plus XLA compilation plus one execution, and is 1.2–4 600× larger than the steady state (min 1.18× at T4 n = 8192 bf16, max 4 582× at TPU n = 2048 fp32-highest): 2.04 s versus 242 ms on the T4 at n = 8192 fp32-highest, and 5.6 s versus 4.7 ms on the TPU at n = 4096 fp32-highest. Compile time grows with the complexity of the emitted program, not with the data: the TPU's `fp32-highest` compiles 4–8× slower than `bf16` for the same n because XLA expands it into multiple bf16 passes. Including the first call in a throughput number would be a compile benchmark, not a hardware benchmark.

**Q3 — Why do `fp32-default` and `bf16` perform the same on the TPU while `fp32-highest` is slower?** The v5e MXU only multiplies bf16; `fp32-default` rounds the fp32 inputs to bf16 and does one MXU pass with fp32 accumulation, which is the same work as `bf16` (157 vs 179 TFLOPS at n = 8192; the gap is the extra fp32→bf16 conversion and twice the HBM traffic for the fp32 operands). `Precision.HIGHEST` (used here) emulates fp32 by splitting each operand into bf16 parts and doing ~6 MXU passes (JAX maps `HIGH`→3 passes, `HIGHEST`→6; see [10]); it runs at 31 TFLOPS — 5.8× slower than bf16, consistent with ~6 passes. On the T4 the three modes are the same speed (4.4–4.6 TFLOPS) because the T4 has no bf16 tensor cores: XLA converts the bf16 inputs and runs fp32 CUDA cores, so bf16 gives neither a speedup nor the TPU's precision trade-off. *Numerical check (TPU v5e-1, n = 2048; mean |element| = 36.1).* Relative Frobenius distance from `fp32-highest`: `fp32-default` 2.4×10⁻³ (max |diff| 0.55), `bf16` 2.9×10⁻³ (max |diff| 0.90). `fp32-default` and `bf16` differ from **each other** by only 1.7×10⁻³ — less than either differs from `fp32-highest`. This is consistent with the mechanism (it does not by itself prove the execution path): both are a single bf16 MXU pass (bf16 rounding ≈ 2⁻⁸ ≈ 4×10⁻³ per element), which is why they run at the same speed, while `fp32-highest` recovers true fp32 with several passes and is the reference the other two are measured against.

**Q4 — Fraction of peak and the roofline.** T4 fp32: 57 % of 8.1 TFLOPS; T4 bf16: 6.8 % of the 65 TFLOPS tensor-core figure, consistent with the fp16 tensor cores not being engaged for this bf16 path (bf16 ran at the same speed as fp32); TPU bf16: 91 % of 197 TFLOPS. In Wang et al.'s roofline terms the matmuls at the peak-achieving size (n = 8192, where the % of peak is read off) sit far right of the ridge (fp32 AI = 1365, bf16 = 2731, versus ridges of 25 and 229), so under the ideal-traffic roofline both are on the compute-limited side there, and the measured fraction is consistent with how well the compute units are fed and pipelined (not profiled to confirm the binding constraint); at small n the TPU fp32 case is near the ridge instead, as Q1 notes. The TPU's 91 % matches the paper's observation that large fused matmuls are the one workload class that fully saturates the MXU; the T4's 57 % is typical for cuBLAS fp32 on a 2018 part with no fp32 tensor path. The TPU/T4 ratio at n = 8192 is 39× (bf16 vs fp32). This is a single-matmul microbenchmark and is not directly comparable to the paper's end-to-end model speedups, which span a wide range (roughly under 1× to ~10× for most parameterized models, up to ~20× for some RNN shapes); the 39× here is large mainly because it pits the v5e's bf16 MXU against the T4's fp32 CUDA cores, and the T4 is a far weaker part than the V100 the paper used.

### 5.2 Part 2 questions

**Q1 — Ranking by images/s and by cost per epoch.** Images/s: TPU bf16 bs512 (110 k) > TPU fp32 bs512 (92 k) > T4, all four configurations (37–38 k) > TPU bs128, both dtypes (32 k). Cost per epoch was free on both devices (free tier, §4.2), so there is no separate cost ranking — the only comparison is throughput. The one thing the throughput ranking makes clear is that the TPU is not universally faster: it *loses* to the T4 at batch 128, and only overtakes it at batch 512.

**Q2 — Batch size.** On the T4 step time scales linearly with batch (3.4 ms at 128 → 13.4 ms at 512) so throughput is flat at ~38 k img/s, consistent with the GPU being near compute-saturation at batch 128 (not profiler-confirmed here). On the TPU step time is nearly constant (3.97 ms → 5.55 ms for fp32, 3.96 → 4.65 ms for bf16) so throughput rises 2.9× (fp32) and 3.4× (bf16). The TPU step time grows only ~1.4× while the batch grows 4×. This sublinear growth suggests better amortization of per-step overhead (kernel launch/dispatch, the optimizer update over the fixed parameter set) and/or improved MXU utilization at larger batches; these effects were not separately measured. The parts that clearly do scale with batch — the gather of the batch image data (0.375→1.5 MiB) and the first, few-channel convolution (~4× more MACs) — grow but stay small in absolute terms, so quadrupling the batch raises step time little. This is exactly Wang et al.'s finding that the systolic array needs large batches to reach utilization and that the TPU's advantage over the GPU grows with batch size.

**Q3 — bf16.** Test accuracy after 5 epochs differs only slightly between fp32 and bf16 — T4 0.738 vs 0.741 (bs128), TPU 0.739 vs 0.732 (bs128), 0.666 vs 0.668 (bs512) — but with a single training run per configuration, run-to-run variability was not measured: the observed differences were at most 0.68 percentage points, and we cannot say whether they are noise or real. The clearer effect is batch size: accuracy at batch 512 is lower on both devices, consistent with fewer optimizer steps per epoch (97 vs 390 at the same learning rate) — though a larger batch also changes the optimization dynamics, so the step count is a likely contributor rather than the sole cause. On the T4 bf16 changes nothing (−0.3 % to −3 %): the T4 has no bf16 tensor cores, so XLA computes in fp32 after conversion — this is a result to report, not a bug. On the TPU bf16 gives +19 % at batch 512 and nothing at batch 128, again showing that the small-batch step is not compute-bound.

**Q4 — CNN versus matmul utilization.** Per image, the forward pass is ≈ 10.9 M MACs (≈ 21.7 MFLOP); with the backward pass ≈ 65 MFLOP per training image. That puts the T4 at ≈ 2.5 TFLOPS (31 % of fp32 peak, versus 57 % for the matmul) and the TPU at ≈ 7.2 TFLOPS at best (3.6 % of bf16 peak, versus 91 %). The CNN reaches far less of peak, consistent with most of its operations having low arithmetic intensity: a 3-input-channel 3×3 first convolution, 2×2 max-pooling, ReLU, the uint8→float32 cast and normalization, the gather of the batch, the Adam update and the loss are likely memory- or latency-bound in Wang et al.'s terms, with only the three convolutions and two small FC layers touching the MXU/tensor cores. We did not profile the CNN, so these are probable limiters rather than measured ones. On the TPU the 128×128 MXU is additionally under-filled by 32–128-channel convolutions.

**What the measurement leaves out.** Keeping the dataset on the accelerator and gathering batches inside the jitted step removes Colab's CPU input pipeline (decoding, augmentation, host→device copies) from the timing. In practice that pipeline is often the bottleneck — Wang et al. found several real models infeed-bound on TPU (RetinaNet and SqueezeNet, and ResNet-50 in bf16, whose throughput could rise ≥ 34 % if the infeed bottleneck were removed) — so the images/s here are an upper bound on end-to-end training throughput, and it omits any data augmentation. It also means the "gather" cost is charged to the accelerator, which slightly penalizes the TPU at small batch.

### 5.3 Part 3 comparison

The single epoch mixes a one-time compile with the training itself, so there are two speedup numbers. **Total epoch time** (incl. the 1st-step XLA compile) is 349.4 s on the T4 versus 46.0 s on the TPU — a **7.6× speedup**. The **steady-state per-step** time Keras reports after the compiling first step is 326 ms versus 15 ms — a **~22× speedup**. The gap between the two is the first-step overhead — XLA compile plus that step's own execution and setup, ~31 s of the TPU's 46 s and ~23 s of the T4's 349 s (not pure compile). The ~22× is a per-step steady-state ratio, not a measured multi-epoch total: assuming the steady rate held, a 2-epoch total would be ~11× (675 s vs 61 s) and would approach ~22× only over many epochs. The assignment runs one epoch, so 7.6× (this run's wall-clock) and ~22× (steady-state) bracket the real speedup. Either way the TPU wins by much more than the CNN's 2.9× at batch 512, and far more than the CNN's slight *slowdown* at batch 128 (where the TPU lost to the T4). That is at first surprising, because Part 3's batch 1 / sequence 256 is the *small* regime in which §5.2 showed the TPU doing worst on the CNN. The resolution is model size: each LoRA step multiplies 256-token activations through a 1-billion-parameter stack, so the per-step matmuls (shapes around 256×1152 by 1152×6912 and larger) are big enough to fill the 128×128 MXU even at batch 1, unlike the CNN's 32–128-channel convolutions. The TPU's bf16 MXU gets to stretch its legs while the T4 runs the same matmuls in fp32 on CUDA cores, so the gap is *wider* than the batch-512 CNN's, not similar to it.

Two caveats keep this from being a clean 7.6×. (1) Model **load** was 62 s on the TPU versus 16 s on the T4, but only because the T4 session had the 1.86 GB preset already in its Kaggle cache while the fresh TPU runtime re-downloaded it; the load is I/O, not compute, so it is excluded from the speedup. (2) **Generation** is one token at a time and latency-bound, and these wall times are *not* normalized by how many tokens each response produced (an early stop means fewer tokens and less time), so they are not a clean decoding-throughput measure. Reported per prompt rather than as one ratio: after tuning the photosynthesis prompt took 3.11 s on the T4 vs 0.89 s on the TPU (3.5×), but the language-tips prompt took 0.14 s on the T4 vs 0.65 s on the TPU (0.2×) — the T4 was "faster" there only because it emitted an empty answer (fewer tokens). The first, compile-included call barely differs (17.0 s vs 20.5 s). `max_length = 256` is a cap, not the number of tokens actually generated, which varied by prompt and device. Peak device allocation over the run was identical (5.98 GiB) on both, and training sat within it, so neither device needed a shorter sequence or smaller batch. One qualitative difference, which we flag rather than explain (§4.3): with the same sampler seed, the third prompt returned an *empty* answer on the T4 after tuning but a normal answer on the TPU — possibly from XLA's differing TPU-vs-GPU sampling numerics, possibly from slightly different trained weights (the two runs were trained separately and the final weights were not checked identical), or both.

### 5.4 Connection to Wang, Wei & Brooks (2019)

The paper's methodology — parameterized workloads swept over batch size and model width, interpreted on a roofline of FLOPS versus arithmetic intensity — maps directly onto what was measured here. Two of its 2019 conclusions still hold on 2026 hardware:

- **The TPU needs large batches and large matmuls.** The paper reports TPU utilization rising with batch size and systolic arrays needing large batches to fill; here the v5e went from 6 % to 91 % of peak between n = 1024 and 8192, and the CNN sped up 3.4× from batch 128 to 512 while the GPU did not move. This is consistent with the paper's conclusion that most CNNs are memory-bound while only large fused matmuls are compute-bound — 91 % of peak for the matmul versus 3.6 % for the CNN — though we did not roofline or profile the CNN itself, so the low CNN figure is suggestive, not a measured bottleneck.
- **Software stack maturity dominates day-one results.** The paper measured up to 7–10× speedups between TensorFlow 1.7 and 1.12 on the TPU. Here the same theme appeared as breakage rather than speed: two of the three problems in §3 were version-coupling failures (Flax/JAX, Keras backend), and the TPU image shipped a different JAX than the GPU image.

Where newer hardware changes the picture:

- **Precision.** In 2019 bfloat16 was the TPU's distinguishing format and the V100 used fp16. Today bf16 is native on every current NVIDIA class (L4, A100, H100) *except* the free T4, and the TPU's default fp32 path is itself a bf16 pass — so on current hardware the fp32-vs-bf16 question is less about which device supports it and more about whether the user has noticed that "fp32" on a TPU is not fp32. The 39× matmul gap measured here is largely a precision-path gap (bf16 MXU vs fp32 CUDA cores), not a 2019-style architecture gap.
- **Single-chip TPUs.** The paper's 8-core TPU v2/v3 boards lost up to 38 % of FC utilization to inter-chip communication. Colab's v5e-1 is one chip, so that bottleneck is absent and 91 % of peak is reachable on a plain `jnp.matmul`; the price is that the "TPU" here has 16 GB and ~200 TFLOPS rather than a pod. The 2019 comparison (TPU board vs one V100) is also no longer the relevant one: for a single free Colab chip the T4 is the baseline, and it is a much weaker baseline than a V100.

## References

[1] Google Colab, *Release notes*, https://developers.google.com/colab/release-notes

[2] Google Colab, *Runtime versions FAQ*, https://research.google.com/colaboratory/runtime-version-faq.html

[3] Google Colab, *TPUs in Colab*, https://colab.research.google.com/notebooks/tpu.ipynb

[4] Y. E. Wang, G.-Y. Wei, D. Brooks, *Benchmarking TPU, GPU, and CPU Platforms for Deep Learning*, arXiv:1907.10701, 2019.

[5] Google Cloud, *TPU v5e*, https://cloud.google.com/tpu/docs/v5e

[6] JAX documentation, *Quickstart*, https://docs.jax.dev/en/latest/quickstart.html

[7] Flax documentation, *Flax NNX*, https://flax.readthedocs.io/

[8] Google AI for Developers, *Fine-tune Gemma in Keras using LoRA*, https://ai.google.dev/gemma/docs/lora_tuning

[9] NVIDIA, *Tesla T4 datasheet* (8.1 TFLOPS fp32, 65 TFLOPS fp16 tensor, 320 GB/s).

[10] JAX documentation, *Matmul precision* (`HIGH` = 3 bf16 passes, `HIGHEST` = 6), https://docs.jax.dev/en/latest/201/precision.html
