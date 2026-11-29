cat > plot_results.py <<'PY'
import argparse
import pathlib
import struct

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("--out", default="../plots")
p.add_argument("--expected-runs", type=int, default=207)
a = p.parse_args()

out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)

base = pathlib.Path(__file__).resolve().parent
df = pd.read_csv(a.csv)

# Validate benchmark data.
if len(df) != a.expected_runs:
    print(f"WARNING: Expected {a.expected_runs} runs, found {len(df)}")

if df["iterations"].nunique() != 1:
    raise ValueError("Benchmarks contain different iteration counts.")

keys = ["implementation", "size", "ranks", "threads"]

if df.duplicated(keys + ["trial"]).any():
    raise ValueError("Duplicate benchmark trials detected.")

correct = df["correct"].astype(str).str.lower().str.strip()

if not correct.eq("true").all():
    raise ValueError("Some benchmark correctness tests failed.")

if df["max_abs_difference"].max() > 1e-9:
    raise ValueError("Correctness tolerance exceeded.")

if (df["T_total"] <= 0).any():
    raise ValueError("Invalid runtime detected.")

print("Total trials:", len(df))
print("Maximum error:", df["max_abs_difference"].max())

# Calculate average runtimes and sample standard deviation.
g = df.groupby(
    keys + ["workers"], as_index=False
).agg(
    T_total=("T_total", "mean"),
    T_computation=("T_computation", "mean"),
    T_other=("T_other", "mean"),
    std_dev=("T_total", "std"),
    trials=("T_total", "count")
)

g["std_dev"] = g["std_dev"].fillna(0)

order = {
    "serial": 0,
    "pth": 1,
    "omp": 2,
    "mpi": 3,
    "hybrid": 4
}

names = {
    "serial": "Serial",
    "pth": "Pthreads",
    "omp": "OpenMP",
    "mpi": "MPI",
    "hybrid": "Hybrid"
}

colors = {
    "serial": "#777777",
    "pth": "#4472C4",
    "omp": "#ED7D31",
    "mpi": "#70AD47",
    "hybrid": "#8064A2"
}

g["order"] = g["implementation"].map(order)

g = g.sort_values(
    ["size", "order", "workers", "ranks", "threads"]
)

def make_label(r):
    impl = r["implementation"]

    if impl == "serial":
        return "Serial"

    if impl == "hybrid":
        return f"Hybrid {r['ranks']}x{r['threads']}"

    return f"{names[impl]} {r['workers']}"

g["label"] = g.apply(make_label, axis=1)

baseline = g[g.implementation == "serial"].set_index(
    "size"
)["T_total"]

g["serial_runtime"] = g["size"].map(baseline)

if g["serial_runtime"].isna().any():
    raise ValueError("Missing serial baseline.")

g["speedup"] = g["serial_runtime"] / g["T_total"]

g["efficiency"] = (
    g["speedup"] / g["workers"] * 100
)

g["overhead_percent"] = (
    g["T_other"] / g["T_total"] * 100
)

g.drop(columns=["order"]).to_csv(
    out / "summary.csv", index=False
)

def save(fig, filename):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)

# Generate graphs for each grid size.
for size, sub in g.groupby("size"):

    x = np.arange(len(sub))
    bar_colors = sub["implementation"].map(colors)

    # 1. Runtime with standard deviation error bars.
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x, sub["T_total"],
        yerr=sub["std_dev"],
        capsize=3,
        color=bar_colors
    )

    ax.set_xticks(x, sub["label"], rotation=45, ha="right")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title(f"Average Runtime: {size} x {size}")
    ax.grid(axis="y", alpha=0.25)

    save(fig, f"runtime_{size}.png")

    # 2. Computation and overhead breakdown.
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x, sub["T_computation"],
        label="Computation"
    )

    ax.bar(
        x, sub["T_other"],
        bottom=sub["T_computation"],
        label="Other / overhead"
    )

    ax.set_xticks(x, sub["label"], rotation=45, ha="right")
    ax.set_ylabel("Time (seconds)")
    ax.set_title(f"Time Breakdown: {size} x {size}")
    ax.legend()

    save(fig, f"overhead_{size}.png")

    parallel = sub[sub.implementation != "serial"]

    # 3. Speedup.
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(parallel))

    ax.bar(
        x, parallel["speedup"],
        color=parallel["implementation"].map(colors),
        label="Measured speedup"
    )

    ax.scatter(
        x, parallel["workers"],
        marker="_", s=180,
        color="black",
        label="Ideal speedup"
    )

    ax.set_xticks(
        x, parallel["label"],
        rotation=45, ha="right"
    )

    ax.set_ylabel("Speedup (x)")
    ax.set_title(f"Speedup: {size} x {size}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save(fig, f"speedup_{size}.png")

    # 4. Parallel efficiency.
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.bar(
        x, parallel["efficiency"],
        color=parallel["implementation"].map(colors)
    )

    ax.axhline(
        100, linestyle="--",
        color="black", label="Ideal efficiency"
    )

    ax.set_xticks(
        x, parallel["label"],
        rotation=45, ha="right"
    )

    ax.set_ylabel("Efficiency (%)")
    ax.set_title(f"Parallel Efficiency: {size} x {size}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save(fig, f"efficiency_{size}.png")

    # 5. Standard deviation.
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(sub))

    ax.bar(x, sub["std_dev"], color=bar_colors)

    ax.set_xticks(
        x, sub["label"],
        rotation=45, ha="right"
    )

    ax.set_ylabel("Standard deviation (seconds)")
    ax.set_title(f"Runtime Variability: {size} x {size}")

    save(fig, f"std_dev_{size}.png")

    # 6. Hybrid configuration comparison.
    hybrid = sub[sub.implementation == "hybrid"]

    if not hybrid.empty:
        fig, ax = plt.subplots(figsize=(11, 5))

        labels = [
            f"{r}x{t}"
            for r, t in zip(
                hybrid["ranks"], hybrid["threads"]
            )
        ]

        ax.bar(
            labels,
            hybrid["T_total"],
            yerr=hybrid["std_dev"],
            capsize=4,
            color=colors["hybrid"]
        )

        ax.set_xlabel("MPI ranks x OpenMP threads")
        ax.set_ylabel("Runtime (seconds)")
        ax.set_title(
            f"Hybrid Configuration Comparison: {size} x {size}"
        )

        save(fig, f"hybrid_{size}.png")

# Runtime versus grid size for every configuration.
fig, ax = plt.subplots(figsize=(12, 7))

for label, sub in g.groupby("label"):
    sub = sub.sort_values("size")

    ax.plot(
        sub["size"],
        sub["T_total"],
        marker="o",
        label=label
    )

ax.set_xlabel("Grid width / height")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("Runtime vs Grid Size")
ax.set_xticks(sorted(g["size"].unique()))
ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1))
ax.grid(alpha=0.25)

save(fig, "runtime_vs_size.png")

# Best measured configuration for each implementation.
best = g.loc[
    g.groupby(["size", "implementation"])["T_total"].idxmin()
].sort_values(["size", "order"])

best.drop(columns=["order"]).to_csv(
    out / "best_configurations.csv", index=False
)

fig, ax = plt.subplots(figsize=(10, 6))

for impl, sub in best.groupby("implementation"):
    sub = sub.sort_values("size")

    ax.plot(
        sub["size"],
        sub["T_total"],
        marker="o",
        linewidth=2,
        color=colors[impl],
        label=names[impl]
    )

ax.set_xlabel("Grid width / height")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("Best Configuration by Implementation")
ax.set_xticks(sorted(g["size"].unique()))
ax.legend()
ax.grid(alpha=0.25)

save(fig, "best_runtime_vs_size.png")

# Temperature heatmaps.
# Locate binary grids relative to the script, not the CSV.
grid_files = sorted(base.glob("serial_*.dat"))

for file in grid_files:

    with open(file, "rb") as f:
        nr, nc = struct.unpack("ii", f.read(8))

        grid = np.fromfile(
            f, dtype=np.float64, count=nr * nc
        ).reshape(nr, nc)

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        grid, cmap="coolwarm", vmin=0, vmax=1
    )

    fig.colorbar(im, ax=ax, label="Temperature")

    ax.set_title(f"Final Temperature: {nr} x {nc}")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    save(fig, f"heatmap_{file.stem}.png")

if not grid_files:
    print("No serial binary grids found. Heatmaps skipped.")

print("Saved plots and summaries in:", out.resolve())
PY