"""Generate data/false_alarms.qew: real Turkish station background noise + 3 non-seismic events.

Injects 3 realistic disturbances that all trip a classic STA/LTA > 4.0 detector:
  1) t = +18.0 s : Mechanical knock / door slam near sensor
  2) t = +42.0 s : Footsteps (3 sequential impacts)
  3) t = +68.0 s : Passing heavy truck narrowband vibration

Used to verify end-to-end in QEMU that Stage-1 STA/LTA triggers 3 times while
Stage-2 INT8 1D-CNN suppresses all 3 false alarms (0 false alerts).
"""
import struct
from math import pi
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    raw = (ROOT / "data" / "khmn.qew").read_bytes()
    fs, nch, _, _ = struct.unpack("<IIIf", raw[4:20])
    khmn = np.frombuffer(raw, dtype="<f4", offset=20).reshape(-1, nch)

    # Tile real pre-earthquake ambient noise from Pazarcik (first 25 seconds before P-wave)
    ambient = khmn[:2500].copy()
    ambient -= ambient.mean(axis=0, keepdims=True)
    npts = 90 * fs  # 90 seconds
    reps = (npts // len(ambient)) + 2
    rec = np.tile(ambient, (reps, 1))[:npts].copy()

    rng = np.random.default_rng(123)
    sigma = float(np.std(ambient)) + 1e-7
    t = np.arange(npts, dtype=np.float32) / fs

    # Event 1 @ t = 18.0 s: Door slam / mechanical knock
    m1 = (t >= 18.0) & (t < 19.5)
    dt1 = t[m1] - 18.0
    p1 = (22.0 * sigma) * np.exp(-dt1 / 0.08) * np.sin(2 * pi * 24.0 * dt1)
    rec[m1] += p1[:, None] * np.array([[0.7, -0.5, 0.5]], dtype=np.float32)

    # Event 2 @ t = 42.0 s: Footsteps (3 short thuds 0.55 s apart)
    for step_i in range(3):
        ts = 42.0 + step_i * 0.55
        ms = (t >= ts) & (t < ts + 0.6)
        dts = t[ms] - ts
        ps = (18.0 * sigma) * np.exp(-dts / 0.045) * np.sin(2 * pi * 21.0 * dts)
        rec[ms] += ps[:, None] * np.array([[0.8, 0.4, -0.4]], dtype=np.float32)

    # Event 3 @ t = 68.0 s: Passing heavy truck vibration (16 Hz narrowband Gaussian envelope)
    env3 = np.exp(-0.5 * ((t - 68.5) / 0.42) ** 2)
    for k, ph in enumerate((0.0, 1.1, 2.3)):
        rec[:, k] += (14.0 * sigma) * env3 * np.sin(2 * pi * 16.5 * t + ph)

    # Add slight white sensor jitter so tiled background isn't periodic
    rec += rng.normal(0.0, 0.15 * sigma, size=rec.shape).astype(np.float32)

    out = ROOT / "data" / "false_alarms.qew"
    with open(out, "wb") as f:
        f.write(b"QEW1")
        f.write(struct.pack("<IIIf", fs, 3, npts, 0.0))
        f.write(rec.astype("<f4").tobytes())
    print(f"Saved {out} ({npts} samples, {npts / fs:.1f} s)")


if __name__ == "__main__":
    main()
