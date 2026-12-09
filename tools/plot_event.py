"""Plot the Pazarcik (KHMN) accelerometer recording of the 2023 mainshock.

Usage:  python tools/plot_event.py   -> docs/img/khmn_mainshock.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import read, read_inventory, UTCDateTime

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "img"
ORIGIN = UTCDateTime("2023-02-06T01:17:35")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    st = read(str(RAW / "KO.KHMN.mainshock.mseed"))
    inv = read_inventory(str(RAW / "KO.KHMN.xml"))
    st.detrend("demean")
    st.remove_sensitivity(inv)          # counts -> m/s^2
    st.sort(keys=["channel"], reverse=True)  # Z, N, E

    fig, axes = plt.subplots(len(st), 1, figsize=(11, 7), sharex=True)
    for ax, tr in zip(axes, st):
        t = tr.times(reftime=ORIGIN)
        g = tr.data / 9.81
        ax.plot(t, g, lw=0.5, color="black")
        ax.set_ylabel(f"{tr.stats.channel}\n[g]")
        ax.grid(alpha=0.3)
        print(f"{tr.id}: PGA = {abs(g).max():.3f} g, {tr.stats.sampling_rate} Hz, "
              f"{tr.stats.npts} samples")
    axes[0].set_title("KO.KHMN (Pazarcik, Kahramanmaras) accelerometer - "
                      "2023-02-06 Mw 7.7 mainshock")
    axes[-1].set_xlabel("Time since origin (s)")
    fig.tight_layout()
    path = OUT / "khmn_mainshock.png"
    fig.savefig(path, dpi=120)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
