# 6385 — November Assignments

Two independent assignments, one per top-level directory. Each directory is self-contained: it holds the assignment handout, the report, the code that was run, and every raw log and CSV the report's numbers come from.

| Directory | Assignment | Report to grade | Outcome in one line |
|---|---|---|---|
| [`gpu_tpu/`](gpu_tpu/) | Comparing GPUs and TPUs on Google Colab (Parts 1–3) | [`gpu_tpu/report.md`](gpu_tpu/report.md) | All three parts run on both a T4 GPU and a v5e-1 TPU. |
| [`meltdown_spectre/`](meltdown_spectre/) | Experiments with Meltdown and Spectre attacks | [`meltdown_spectre/report-meltdown-spectre.md`](meltdown_spectre/report-meltdown-spectre.md) | Spectre v1 reproduced (best run 34/34 bytes); Meltdown not reproduced — the host CPU is AMD and not affected. |

Both reports are written to be read on their own; everything below is for checking the numbers in them against the raw files.

---

## `gpu_tpu/` — GPU vs. TPU on Colab

### What to read

- **[`report.md`](gpu_tpu/report.md)** — the submission. Sections follow the handout: Environment, Method, Problems and fixes, Results (Parts 1/2/3), Analysis. The eight questions printed in the starter notebook after Parts 1 and 2 are answered in §5.1 and §5.2; the Part 3 comparison is §5.3.
- [`experiment-colab_gpu_tpu.pdf`](gpu_tpu/experiment-colab_gpu_tpu.pdf) — the handout, kept for reference.

### Code

| File | What it is |
|---|---|
| [`colab_gpu_tpu_benchmark.ipynb`](gpu_tpu/colab_gpu_tpu_benchmark.ipynb) | The starter notebook **as given**, unmodified. |
| [`colab_gpu_tpu_benchmark_fixed.ipynb`](gpu_tpu/colab_gpu_tpu_benchmark_fixed.ipynb) | The version actually run. Differs only by the two fixes in report §3.1–3.2 (a Flax-only upgrade cell; `KERAS_BACKEND=jax` before Keras is first imported), a version-printing cell, and a cell that prints the CSVs so they can be copied out if the browser blocks the download. No measured quantity or hyper-parameter was changed. |
| [`part3_gemma_lora.ipynb`](gpu_tpu/part3_gemma_lora.ipynb) | Part 3: Gemma 3 1B LoRA fine-tuning, following Google's tutorial with its hyper-parameters unchanged. Added instrumentation only (epoch timer, `memory_stats()`, a third prompt, JSON dump). Run unchanged on both devices. |

Outputs are cleared from all three notebooks; the saved evidence is in `results/` instead.

### Results

[`results/`](gpu_tpu/results/) holds the raw per-run CSVs, the merged CSVs the handout asks for, and the run logs:

- `results_matmul_T4.csv`, `results_matmul_TPU_v5e.csv` → merged into **`results_matmul_merged.csv`** (24 rows = 2 devices × 4 sizes × 3 precision modes).
- `results_cnn_T4.csv`, `results_cnn_TPU_v5e.csv` → merged into **`results_cnn_merged.csv`** (8 rows = 2 devices × 2 dtypes × 2 batch sizes).
- `part3_Tesla_T4.json`, `part3_TPU_v5_lite.json` — Part 3 timings and the **full verbatim** generated text before and after fine-tuning. The report quotes excerpts; these files have everything.
- `comparison.png` — Figure 1 in the report. `summary.md` — the same tables as plain text.
- `run_log_T4.md`, `run_log_TPU.md`, `run_log_part3.md` — what was run, in order, including the failed attempts described in report §3.

Every environment column (JAX/Flax/Optax versions, Colab image build, device kind, run id) is carried inside each CSV row, so any number in the report can be traced to the run that produced it.

To regenerate the merged CSVs, the figure and `summary.md` from the per-device CSVs:

```bash
cd gpu_tpu/results
pip install pandas matplotlib tabulate
python merge_and_plot.py
```

That script is section 3 of the starter notebook, moved out so merging does not require re-uploading the CSVs into Colab. It drops any synthetic-data row by construction (`data == "cifar10"`), which is why the discarded rows from the bug in report §3.2 cannot leak into the results.

`_build/` is PDF-rendering scaffolding (Pandoc filters, a LaTeX header, page screenshots used to check the layout). It is not part of the submission and can be ignored.

### Reproducing from scratch

Open `colab_gpu_tpu_benchmark_fixed.ipynb` in Colab, pick the runtime (`Runtime → Change runtime type`), and run top to bottom once per accelerator; the CSVs append. Then run `part3_gemma_lora.ipynb` on each accelerator — it needs a Kaggle account that has accepted the Gemma license, with the token in Colab's Secrets panel (see report §3.3 for the 403 that a new-style `KGAT_…` token causes and the one-line fix). Numbers will not match exactly: Colab hardware and image builds drift, and CIFAR-10 training was run once per configuration, not repeated.

---

## `meltdown_spectre/` — Meltdown and Spectre

### What to read

- **[`report-meltdown-spectre.md`](meltdown_spectre/report-meltdown-spectre.md)** — the submission. Sections follow the handout: how both attacks work, setup and what was tried (including the setups that were abandoned and why), results with screenshots, and mitigations at the software and hardware level.
- [`experiment-meltdown-and-spectre.pdf`](meltdown_spectre/experiment-meltdown-and-spectre.pdf) — the handout.

### Setup under test

VirtualBox VM, Ubuntu 22.04.5 LTS, kernel 6.8.0-138, gcc 11.4.0, on an AMD Ryzen 9 7940HX host. **Kernel mitigations were left at their defaults** — no `mitigations=off`, no GRUB changes; `results/env_baseline.txt` and the `/proc/cmdline` line in report §2.2 are the evidence. Spectre v1 still succeeds because the kernel's `spectre_v1` mitigations protect kernel code, not the user-space bounds check inside the PoC.

The PoCs are the two repositories named in the handout (`flxwu/spectre-attack-demo` at `d55ec25`, `IAIK/meltdown` at `094b4be`), built unmodified; the commit IDs are in report §2.3. They are not vendored here — clone them to rebuild.

### Code and results

[`run_spectre.py`](meltdown_spectre/run_spectre.py) runs the compiled Spectre PoC 10 times, scores each position's best guess against the ground-truth secret read out of `spectre.c`, and keeps every raw run log:

```bash
# inside the VM, with spectre_build already compiled:
python3 run_spectre.py baseline              # 10 unmodified runs
python3 run_spectre.py pinned taskset -c 1   # 10 runs pinned to guest CPU 1
```

It expects the PoC at `~/ms_lab/spectre-attack-demo/`; edit `BIN`/`SRC` at the top if yours is elsewhere. Output lands in `results/<tag>/`.

[`results/`](meltdown_spectre/results/) contains, for each of the two batches, the 10 raw run logs plus a `summary.txt`; `meltdown_build.log` and `meltdown_test.log` for the Meltdown attempt; and `env_baseline.txt` with `uname`, `lscpu`, `/proc/cmdline` and the kernel's `vulnerabilities/*` verdicts. Per-byte accuracy in report §3.1 is computed from these logs, not transcribed by hand — `results/baseline/run04.log` is the full-recovery run.

[`figures/`](meltdown_spectre/figures/) holds the terminal screenshots embedded in the report and the accuracy-versus-time plot.

### Not in this repo

The Ubuntu installer ISO used to build the VM (~4.7 GB) is excluded by [`.gitignore`](.gitignore) — it is an unmodified upstream image and exceeds GitHub's file size limit.
