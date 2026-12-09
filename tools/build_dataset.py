"""Build a labeled 3-axis seismic dataset from real Turkish KOERI recordings.

Strictly excludes the entire Feb 5-12, 2023 Kahramanmaras sequence so that our
Feb 6, 2023 mainshock recordings (KHMN, KRTS, KMRS) remain 100% unseen test demos.

Classes:
  1 = Real earthquake P-wave onset window (256 samples @ 100 Hz: 1.00 s pre + 1.56 s post)
  0 = Non-earthquake false-trigger / noise window (real KO station noise + impulsive
      transients, traffic bursts, steps, and ambient triggers that trip STA/LTA)

Output: data/dataset_tr.npz
"""
from math import pi
from pathlib import Path
import time
import urllib.request

import numpy as np
from scipy.signal import lfilter
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "dataset_tr.npz"

FS = 100
PRE_SAMPLES = 100    # 1.00 s before STA/LTA trigger
POST_SAMPLES = 156   # 1.56 s after STA/LTA trigger
WIN_LEN = PRE_SAMPLES + POST_SAMPLES  # 256 samples (2.56 s)


def causal_highpass_and_stalta(xyz: np.ndarray, fs: float = 100.0,
                               sta_s: float = 0.5, lta_s: float = 10.0):
    """Vectorized IIR match of qe_stalta_step() in src/qe_stalta.c."""
    rc = 1.0 / (2.0 * pi * 0.5)
    hp_a = float(rc / (rc + 1.0 / fs))
    c_sta = float(1.0 / (sta_s * fs))
    c_lta = float(1.0 / (lta_s * fs))
    warmup = int(lta_s * fs)

    # y[n] - a*y[n-1] = a*x[n] - a*x[n-1]
    hp = lfilter([hp_a, -hp_a], [1.0, -hp_a], xyz.astype(np.float64), axis=0).astype(np.float32)
    cf = np.sum(hp.astype(np.float64) ** 2, axis=1)

    # sta[n] = (1 - c)*sta[n-1] + c*cf[n], initialized at sta[0] = cf[0]
    zi_s = [cf[0] * (1.0 - c_sta)]
    zi_l = [cf[0] * (1.0 - c_lta)]
    sta, _ = lfilter([c_sta], [1.0, -(1.0 - c_sta)], cf, zi=zi_s)
    lta, _ = lfilter([c_lta], [1.0, -(1.0 - c_lta)], cf, zi=zi_l)

    ratios = np.zeros(len(cf), dtype=np.float32)
    valid = (np.arange(len(cf)) >= warmup) & (lta > 1e-20)
    ratios[valid] = (sta[valid] / lta[valid]).astype(np.float32)
    return hp, ratios


def make_4ch_int8(win_hp_3ch: np.ndarray) -> np.ndarray:
    """Soft-saturating RMS normalization (Automatic Gain Control) -> (256, 4) int8.
    Prevents a huge near-fault S-wave at the end of the window (e.g. Pazarcik Mw 7.7)
    from crushing the earlier P-wave onset to zero, while preserving transient decay.
    Matches C preprocessing bit-for-bit: x_norm = x / sqrt(x^2 + s^2), s = 2.5 * rms.
    """
    rms = float(np.sqrt(np.mean(win_hp_3ch.astype(np.float64) ** 2)))
    s = max(2.5 * rms, 1e-8)
    norm3 = win_hp_3ch / np.sqrt(win_hp_3ch * win_hp_3ch + s * s)
    env = np.minimum(1.0, (np.abs(norm3[:, 0]) + np.abs(norm3[:, 1]) + np.abs(norm3[:, 2])) * 0.57735027)
    feat4 = np.column_stack([norm3, env])
    return np.clip(np.round(feat4 * 127.0), -127, 127).astype(np.int8)


def synthesize_false_triggers(noise_hp: np.ndarray, rng: np.random.Generator, count: int):
    """Create realistic non-earthquake false-trigger windows overlaid on real station noise."""
    samples = []
    n = len(noise_hp)
    if n < WIN_LEN + 120:
        return samples

    for m in range(count):
        start = int(rng.integers(20, n - WIN_LEN - 20))
        base = noise_hp[start : start + WIN_LEN].copy()
        sigma = float(np.std(base)) + 1e-8
        t = np.arange(WIN_LEN, dtype=np.float32) / FS
        t_imp = PRE_SAMPLES / FS

        kind = m % 4
        transient = np.zeros_like(base)
        amp = sigma * float(rng.uniform(8.0, 35.0))

        if kind == 0:
            # Mechanical knock / door slam / dropped object: short damped pulse
            tau = float(rng.uniform(0.03, 0.16))
            freq = float(rng.uniform(12.0, 38.0))
            mask = t >= t_imp
            dt = t[mask] - t_imp
            pulse = amp * np.exp(-dt / tau) * np.sin(2 * pi * freq * dt)
            pol = rng.normal(0, 1, size=3).astype(np.float32)
            pol /= np.linalg.norm(pol) + 1e-6
            transient[mask] = pulse[:, None] * pol[None, :]
        elif kind == 1:
            # Footsteps / double impact (1 - 3 short thuds)
            n_steps = int(rng.integers(1, 4))
            gap = float(rng.uniform(0.45, 0.85))
            tau = float(rng.uniform(0.025, 0.08))
            freq = float(rng.uniform(15.0, 32.0))
            for s_idx in range(n_steps):
                t0 = t_imp + s_idx * gap
                mask = t >= t0
                dt = t[mask] - t0
                pulse = amp * float(rng.uniform(0.6, 1.1)) * np.exp(-dt / tau) * np.sin(2 * pi * freq * dt)
                pol = rng.normal(0, 1, size=3).astype(np.float32)
                pol /= np.linalg.norm(pol) + 1e-6
                transient[mask] += pulse[:, None] * pol[None, :]
        elif kind == 2:
            # Passing vehicle / machinery narrowband vibration
            freq = float(rng.uniform(10.0, 28.0))
            center = float(rng.uniform(0.8, 1.5))
            width = float(rng.uniform(0.25, 0.55))
            env = np.exp(-0.5 * ((t - center) / width) ** 2)
            for k in range(3):
                phase = float(rng.uniform(0, 2 * pi))
                transient[:, k] = amp * 0.5 * env * np.sin(2 * pi * freq * t + phase)
        else:
            # ADC glitch spike / calibration pulse
            idx = PRE_SAMPLES + int(rng.integers(-3, 5))
            width = int(rng.integers(1, 5))
            for k in range(3):
                if rng.random() < 0.7:
                    transient[idx : idx + width, k] = amp * float(rng.choice([-1.0, 1.0]))

        samples.append(make_4ch_int8(base + transient))
    return samples


def fetch_ko_stations_fast():
    """Fetch KO 100 Hz HN/HH stations using lightweight FDSN text format (~20 KB vs 50 MB XML)."""
    stations = {}
    for pref in ("HH", "HN"):  # HN overrides HH if a station has both!
        url = (f"https://eida.koeri.boun.edu.tr/fdsnws/station/1/query?"
               f"network=KO&channel={pref}Z&starttime=2022-01-01&level=channel&format=text")
        text = urllib.request.urlopen(url, timeout=25).read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) >= 15 and abs(float(parts[14]) - 100.0) < 0.5:
                stations[parts[1].strip()] = (float(parts[4]), float(parts[5]), pref)
    return stations


def main() -> None:
    t_start_all = time.time()
    rng = np.random.default_rng(42)
    usgs = Client("USGS")
    koeri = Client("KOERI")
    taup = TauPyModel("iasp91")

    print("1) Querying KOERI 100 Hz 3-axis stations (fast text endpoint)...", flush=True)
    stations = fetch_ko_stations_fast()
    print(f"   Found {len(stations)} KO stations in {time.time() - t_start_all:.1f}s", flush=True)

    print("2) Querying USGS catalog for Turkiye M>=4.4 earthquakes (excluding Feb 5-12, 2023)...", flush=True)
    evs = usgs.get_events(starttime=UTCDateTime("2019-06-01"),
                          endtime=UTCDateTime("2024-09-01"),
                          minlatitude=35.8, maxlatitude=41.3,
                          minlongitude=26.2, maxlongitude=43.5,
                          minmagnitude=4.4, limit=110)

    excl_a = UTCDateTime("2023-02-05T00:00:00")
    excl_b = UTCDateTime("2023-02-13T00:00:00")

    bulk = []
    req_meta = []
    kept_events = 0

    for ev_idx, ev in enumerate(evs):
        o = ev.preferred_origin() or ev.origins[0]
        if excl_a <= o.time <= excl_b:
            continue
        depth_km = max(2.0, (o.depth or 10000.0) / 1000.0)
        if depth_km > 60.0:
            continue

        cand = []
        for code, (slat, slon, pref) in stations.items():
            d_km = gps2dist_azimuth(o.latitude, o.longitude, slat, slon)[0] / 1000.0
            if 15.0 <= d_km <= 160.0:
                cand.append((d_km, code, slat, slon, pref))
        cand.sort()
        if not cand:
            continue

        kept_events += 1
        for d_km, code, slat, slon, pref in cand[:3]:
            deg = locations2degrees(o.latitude, o.longitude, slat, slon)
            arrs = taup.get_travel_times(source_depth_in_km=depth_km,
                                         distance_in_degree=deg, phase_list=["p", "P"])
            tp_rel = arrs[0].time if arrs else d_km / 6.0
            tp_abs = o.time + tp_rel
            w_start = tp_abs - 25.0
            w_end = tp_abs + 22.0
            bulk.append(("KO", code, "*", f"{pref}?", w_start, w_end))
            req_meta.append((code, pref, w_start, ev_idx, tp_abs))
        if len(bulk) >= 150:
            break

    cache_mseed = ROOT / "data" / "raw" / "bulk_tr.mseed"
    if cache_mseed.exists() and cache_mseed.stat().st_size > 100000:
        print(f"3) Loading cached bulk waveforms from {cache_mseed}...", flush=True)
        from obspy import read as obspy_read
        all_st = obspy_read(str(cache_mseed))
    else:
        print(f"3) Downloading {len(bulk)} 3-axis segments across {kept_events} events in bulk...", flush=True)
        all_st = Stream()
        batch_sz = 30
        for b in range(0, len(bulk), batch_sz):
            chunk = bulk[b : b + batch_sz]
            t_b = time.time()
            try:
                st = koeri.get_waveforms_bulk(chunk)
                all_st += st
                print(f"   Batch {b // batch_sz + 1}/{(len(bulk)+batch_sz-1)//batch_sz}: "
                      f"got {len(st)} traces ({time.time() - t_b:.1f}s)", flush=True)
            except Exception as exc:
                print(f"   Batch {b // batch_sz + 1} skipped ({exc})", flush=True)
        cache_mseed.parent.mkdir(parents=True, exist_ok=True)
        all_st.write(str(cache_mseed), format="MSEED")

    X_list, y_list, ev_id_list = [], [], []
    p_count = 0
    noise_real_count = 0
    noise_trans_count = 0

    for code, pref, w_start, ev_idx, tp_abs in req_meta:
        sub = all_st.select(station=code, channel=f"{pref}?").slice(w_start, w_start + 46.5).copy()
        if len(sub) < 3:
            continue
        sub.merge(fill_value="interpolate")
        comps = {tr.stats.channel[-1]: tr for tr in sub}
        if not all(c in comps for c in ("Z", "N", "E")):
            continue
        trs = [comps["Z"], comps["N"], comps["E"]]
        if any(abs(tr.stats.sampling_rate - FS) > 0.5 or tr.stats.npts < 4000 for tr in trs):
            continue
        npts = min(tr.stats.npts for tr in trs)
        xyz = np.stack([tr.data[:npts].astype(np.float32) for tr in trs], axis=1)
        if np.any(~np.isfinite(xyz)) or np.std(xyz) < 1e-6:
            continue

        hp, ratios = causal_highpass_and_stalta(xyz, fs=FS)
        p_idx_est = int((tp_abs - trs[0].stats.starttime) * FS)
        if p_idx_est < 1500 or p_idx_est + 500 >= npts:
            continue

        lo = max(1050, p_idx_est - 300)
        hi = min(npts - POST_SAMPLES - 30, p_idx_est + 500)
        local_r = ratios[lo:hi]
        trig_rel = np.where(local_r > 3.5)[0]
        if len(trig_rel) == 0:
            continue
        trig_idx = lo + int(trig_rel[0])

        pre_rms = float(np.sqrt(np.mean(hp[trig_idx - 100 : trig_idx] ** 2))) + 1e-9
        post_rms = float(np.sqrt(np.mean(hp[trig_idx : trig_idx + 150] ** 2)))
        if post_rms / pre_rms < 2.8:
            continue

        for j_i, jitter in enumerate((-12, -4, 0, +6, +14)):
            c_idx = trig_idx + jitter
            if c_idx - PRE_SAMPLES >= 80 and c_idx + POST_SAMPLES < npts:
                w_seg = hp[c_idx - PRE_SAMPLES : c_idx + POST_SAMPLES].copy()
                if j_i == 4:
                    # Near-fault P->S growth augmentation (models close epicentral stations <25 km)
                    ramp = np.ones(WIN_LEN, dtype=np.float32)
                    ramp[PRE_SAMPLES + 60 :] = np.exp(np.linspace(0.0, 3.2, WIN_LEN - PRE_SAMPLES - 60))
                    w_seg *= ramp[:, None]
                X_list.append(make_4ch_int8(w_seg))
                y_list.append(1)
                ev_id_list.append(ev_idx)
                p_count += 1

        pre_zone = hp[120 : max(120, lo - 100)]
        if len(pre_zone) >= WIN_LEN + 130:
            for _ in range(2):
                s0 = int(rng.integers(0, len(pre_zone) - WIN_LEN))
                X_list.append(make_4ch_int8(pre_zone[s0 : s0 + WIN_LEN]))
                y_list.append(0)
                ev_id_list.append(ev_idx)
                noise_real_count += 1

            for sw in synthesize_false_triggers(pre_zone, rng, count=3):
                X_list.append(sw)
                y_list.append(0)
                ev_id_list.append(ev_idx)
                noise_trans_count += 1

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    ev_ids = np.array(ev_id_list, dtype=np.int64)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, X=X, y=y, ev_ids=ev_ids)
    print(f"Saved {OUT_PATH}: total={len(y)} windows | P-wave={p_count}, "
          f"real_noise={noise_real_count}, transient_false_triggers={noise_trans_count} "
          f"in {time.time() - t_start_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
