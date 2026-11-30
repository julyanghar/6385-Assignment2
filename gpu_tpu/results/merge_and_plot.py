"""Merge per-device CSVs (results_matmul_*.csv, results_cnn_*.csv) and produce
   results_matmul_merged.csv, results_cnn_merged.csv, comparison.png, summary.md
   Same logic as section 3 of the starter notebook, run locally so no Colab upload is needed."""
import glob, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_all(prefix):
    fs = sorted(p for p in glob.glob(f"{prefix}_*.csv") if "merged" not in p)
    return pd.concat([pd.read_csv(p) for p in fs], ignore_index=True).drop_duplicates()

mm, cnn = load_all("results_matmul"), load_all("results_cnn")
cnn = cnn[cnn["data"] == "cifar10"]            # never report synthetic-data rows
mm.to_csv("results_matmul_merged.csv", index=False)
cnn.to_csv("results_cnn_merged.csv", index=False)
print(len(mm), "matmul rows,", len(cnn), "cnn rows from", mm["device_kind"].unique())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for (kind, mode), g in mm.groupby(["device_kind", "mode"]):
    g = g.groupby("n", as_index=False)["tflops"].median()
    axes[0].plot(g["n"], g["tflops"], marker="o", label=f"{kind} · {mode}")
axes[0].set(xscale="log", yscale="log", xlabel="matrix size n", ylabel="achieved TFLOPS", title="Matmul throughput")
axes[0].set_xticks([1024, 2048, 4096, 8192]); axes[0].set_xticklabels([1024, 2048, 4096, 8192]); axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); axes[0].legend(fontsize=7)
c = cnn.groupby(["device_kind", "dtype", "batch"], as_index=False)["img_per_s"].median()
c["label"] = c["device_kind"] + "\n" + c["dtype"] + " bs" + c["batch"].astype(str)
axes[1].barh(c["label"], c["img_per_s"]); axes[1].set(xlabel="images / second", title="CNN training throughput (CIFAR-10)")
axes[1].tick_params(axis="y", labelsize=7)
plt.tight_layout(); plt.savefig("comparison.png", dpi=150)

with open("summary.md", "w") as f:
    f.write("## Part 1 — peak achieved TFLOPS per device and mode (best n)\n\n")
    best = mm.loc[mm.groupby(["device_kind", "mode"])["tflops"].idxmax()]
    f.write(best[["device_kind", "mode", "n", "median_s", "tflops", "pct_peak"]].round(3).to_markdown(index=False) + "\n\n")
    f.write("## Part 1 — TFLOPS vs n\n\n")
    f.write(mm.pivot_table(index="n", columns=["device_kind", "mode"], values="tflops").round(2).to_markdown() + "\n\n")
    f.write("## Part 2 — CNN (CIFAR-10, 5 epochs)\n\n")
    f.write(cnn[["device_kind", "dtype", "batch", "compile_s", "epoch_s", "step_ms", "img_per_s", "test_acc", "usd_per_epoch"]]
            .round(3).to_markdown(index=False) + "\n")
print(open("summary.md").read())
