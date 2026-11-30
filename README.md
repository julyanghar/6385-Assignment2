# 6385 — Assignment 2

This repo has two experiments. Each one has its own directory. Each directory holds everything for that experiment: the handout, the report, the code we ran, and the raw logs and CSV files behind the numbers in the report.

| Directory | Experiment | Report to grade | Result in one line |
|---|---|---|---|
| [`gpu_tpu/`](gpu_tpu/) | Comparing GPUs and TPUs on Google Colab (Parts 1–3) | [`gpu_tpu/report.md`](gpu_tpu/report.md) | All three parts ran on both a T4 GPU and a v5e-1 TPU. |
| [`meltdown_spectre/`](meltdown_spectre/) | Experiments with Meltdown and Spectre attacks | [`meltdown_spectre/report-meltdown-spectre.md`](meltdown_spectre/report-meltdown-spectre.md) | Spectre v1 worked. The best run read 34 of 34 bytes. Meltdown did not work, because the host CPU is AMD and is not affected. |

You can read each report on its own. The rest of this page shows where the files are, so you can check the numbers in the reports.

---

## `gpu_tpu/` — GPU vs. TPU on Colab

### What to read

- **[`report.md`](gpu_tpu/report.md)** is the report. Its sections follow the handout: Environment, Method, Problems and fixes, Results for Parts 1–3, and Analysis. The starter notebook prints four questions after Part 1 and four after Part 2. All eight are answered in §5.1 and §5.2. The Part 3 comparison is §5.3.
- **[`report.pdf`](gpu_tpu/report.pdf)** is the same report as a PDF, 9 pages. This is the file we submit to the course Team, together with the two merged CSV files. It adds a title block with the author and date; nothing else differs.
- [`experiment-colab_gpu_tpu.pdf`](gpu_tpu/experiment-colab_gpu_tpu.pdf) is the handout. We keep it here for reference.

### Code

| File | What it is |
|---|---|
| [`colab_gpu_tpu_benchmark.ipynb`](gpu_tpu/colab_gpu_tpu_benchmark.ipynb) | The starter notebook, exactly as given. We did not change it. |
| [`colab_gpu_tpu_benchmark_fixed.ipynb`](gpu_tpu/colab_gpu_tpu_benchmark_fixed.ipynb) | The notebook we actually ran. It adds the two fixes from report §3.1 and §3.2: one cell upgrades Flax only, and one cell sets `KERAS_BACKEND=jax` before Keras is first imported. It also adds a cell that prints the package versions, and a cell that prints the CSV files. The second one is a backup, in case the browser blocks the download. We changed no measured value and no hyper-parameter. |
| [`part3_gemma_lora.ipynb`](gpu_tpu/part3_gemma_lora.ipynb) | Part 3: LoRA fine-tuning of Gemma 3 1B. It follows Google's tutorial and keeps all its hyper-parameters. We only added measurement code: an epoch timer, `memory_stats()`, a third prompt, and a JSON dump. We ran this same file on both devices. |

We cleared the outputs in all three notebooks. The saved results are in `results/` instead.

### Results

[`results/`](gpu_tpu/results/) holds the raw CSV file from each run, the merged CSV files the handout asks for, and the run logs.

- `results_matmul_T4.csv` and `results_matmul_TPU_v5e.csv` merge into **`results_matmul_merged.csv`**. It has 24 rows: 2 devices × 4 matrix sizes × 3 precision modes.
- `results_cnn_T4.csv` and `results_cnn_TPU_v5e.csv` merge into **`results_cnn_merged.csv`**. It has 8 rows: 2 devices × 2 dtypes × 2 batch sizes.
- `part3_Tesla_T4.json` and `part3_TPU_v5_lite.json` hold the Part 3 timings. They also hold the **full text** the model generated before and after fine-tuning. The report quotes short parts of it. These files have all of it.
- `comparison.png` is Figure 1 in the report. `summary.md` has the same tables as plain text.
- `run_log_T4.md`, `run_log_TPU.md` and `run_log_part3.md` list what we ran, in order. They include the failed attempts described in report §3.

Each CSV row also stores its environment: the JAX, Flax and Optax versions, the Colab image build, the device, and a run id. So you can trace any number in the report back to the run that produced it.

To build the merged CSV files, the figure and `summary.md` again from the per-device CSV files:

```bash
cd gpu_tpu/results
pip install pandas matplotlib tabulate
python merge_and_plot.py
```

This script is section 3 of the starter notebook. We moved it out of the notebook so that merging does not need a CSV upload to Colab. The script keeps only rows where `data == "cifar10"`. This is why the bad rows from the bug in report §3.2, which used synthetic data, cannot reach the results.

`_build/` holds the files that turn `report.md` into `report.pdf`: a Pandoc filter, a LaTeX header, the report text with its title block, and some older screenshots we used to check the layout. To build the PDF again, run `sh _build/build.sh` from inside `gpu_tpu/`. It needs Pandoc and XeLaTeX.

### How to run it again

Open `colab_gpu_tpu_benchmark_fixed.ipynb` in Colab. Pick the accelerator under `Runtime → Change runtime type`. Run the notebook top to bottom once per accelerator. Each run appends to the CSV files.

Then run `part3_gemma_lora.ipynb` on each accelerator. It needs a Kaggle account that has accepted the Gemma license, with the token stored in Colab's Secrets panel. A new-style token, which starts with `KGAT_`, returns a 403 error. Report §3.3 explains why and gives a one-line fix.

The numbers will not match ours exactly. Colab changes its hardware and its images over time. We also trained the CNN once per setting, without repeats.

---

## `meltdown_spectre/` — Meltdown and Spectre

### What to read

- **[`report-meltdown-spectre.md`](meltdown_spectre/report-meltdown-spectre.md)** is the report. Its sections follow the handout: how both attacks work, our setup and what we tried, the results with screenshots, and how these attacks can be fixed in software and in hardware. It also covers the setups we gave up on, and why.
- [`experiment-meltdown-and-spectre.pdf`](meltdown_spectre/experiment-meltdown-and-spectre.pdf) is the handout.

### The setup we tested

A VirtualBox VM with Ubuntu 22.04.5 LTS, kernel 6.8.0-138 and gcc 11.4.0. The host CPU is an AMD Ryzen 9 7940HX.

**We did not turn off the kernel mitigations.** We did not use `mitigations=off` and we did not change GRUB. You can check this in `results/env_baseline.txt` and in the `/proc/cmdline` line in report §2.2. Spectre v1 still worked, because the kernel's `spectre_v1` mitigations protect kernel code. They do not protect the user-space bounds check inside the PoC.

The PoCs are the two repositories named in the handout: `flxwu/spectre-attack-demo` at commit `d55ec25`, and `IAIK/meltdown` at commit `094b4be`. We built both without changes. Report §2.3 lists the commit IDs. We did not copy the repositories into this repo, so clone them if you want to build them again.

### Code and results

[`run_spectre.py`](meltdown_spectre/run_spectre.py) runs the compiled Spectre PoC 10 times. For each position it compares the guessed byte with the real secret, which it reads from `spectre.c`. It keeps every raw run log.

```bash
# inside the VM, after spectre_build is compiled:
python3 run_spectre.py baseline              # 10 normal runs
python3 run_spectre.py pinned taskset -c 1   # 10 runs pinned to guest CPU 1
```

The script expects the PoC in `~/ms_lab/spectre-attack-demo/`. If yours is somewhere else, edit `BIN` and `SRC` at the top. The output goes to `results/<tag>/`.

[`results/`](meltdown_spectre/results/) holds the 10 raw run logs and a `summary.txt` for each of the two batches. It also holds `meltdown_build.log` and `meltdown_test.log` from the Meltdown attempt, and `env_baseline.txt` with the output of `uname` and `lscpu`, the `/proc/cmdline` line, and the kernel's `vulnerabilities/*` entries. The script computes the accuracy numbers in report §3.1 from these logs. We did not type them by hand. `results/baseline/run04.log` is the run that read the whole secret.

[`figures/`](meltdown_spectre/figures/) holds the terminal screenshots used in the report, and the plot of accuracy against run time.

### Not in this repo

The Ubuntu installer ISO we used to build the VM is about 4.7 GB. [`.gitignore`](.gitignore) excludes it. It is an unchanged image from Ubuntu, and it is larger than GitHub's file size limit.
