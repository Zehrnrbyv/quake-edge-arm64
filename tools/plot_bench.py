"""Plot benchmark comparison across C and hand-tuned ARM64 Assembly backends.

Usage:
    python tools/plot_bench.py <c0,c1,c2,c3> <k0,k1,k2,k3> [out.png]
  Example:
    python tools/plot_bench.py 800,400,200,100 12.0,6.0,3.0,1.5 docs/img/benchmark_speedup.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = [
    "Scalar C\n(-fno-tree-vec)",
    "GCC -O2 C\n(auto-vec)",
    "ARMv8.0 NEON\nASM (smull)",
    "ARMv8.2 SDOT\nASM (4-row tiled)",
]
COLORS = ["#94a3b8", "#60a5fa", "#34d399", "#059669"]


def parse_quad(s: str):
    vals = [float(x.strip()) for x in s.split(",")]
    if len(vals) != 4:
        raise ValueError(f"Expected 4 comma-separated floats, got: {s}")
    return np.array(vals, dtype=np.float64)


def draw_panel(ax, vals: np.ndarray, title: str, ylabel: str, fmt: str) -> None:
    x = np.arange(len(LABELS))
    bars = ax.bar(x, vals, width=0.58, color=COLORS, edgecolor="#1e293b", linewidth=0.8)
    ax.set_xticks(x, LABELS, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(0, vals.max() * 1.24)
    ax.grid(axis="y", alpha=0.28)

    for bar, v in zip(bars, vals):
        sp = vals[0] / v
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + vals.max() * 0.025,
            f"{fmt.format(v)}\n({sp:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cnn_us = parse_quad(sys.argv[1])
    kern_us = parse_quad(sys.argv[2])
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("docs/img/benchmark_speedup.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    draw_panel(ax1, cnn_us, "Full INT8 1D-CNN Inference (393,280 MACs)", "Latency per Window [us] (lower is better)", "{:.1f} us")
    draw_panel(ax2, kern_us, "Isolated Conv3 Kernel (32x160 = 5,120 MACs)", "Latency per Call [us] (lower is better)", "{:.2f} us")

    fig.suptitle("quake-edge AArch64 Benchmark (qemu-aarch64 -cpu max, bit-exact 0 diff)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
