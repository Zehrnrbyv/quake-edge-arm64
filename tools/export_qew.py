"""Convert a 3-component miniSEED recording to the simple .qew format read by the C engine.

.qew layout (little-endian):
    char[4]  magic   = "QEW1"
    uint32   fs      sampling rate in Hz
    uint32   nch     number of channels (always 3: Z, N, E)
    uint32   npts    samples per channel
    float32  t0      start time relative to event origin (s)
    float32  data[npts][nch]   acceleration in g, interleaved Z,N,E

Usage:
    python tools/export_qew.py data/raw/KO.KHMN.mainshock.mseed data/raw/KO.KHMN.xml data/khmn.qew
"""
import struct
import sys
from pathlib import Path

import numpy as np
from obspy import read, read_inventory, UTCDateTime

ORIGIN = UTCDateTime("2023-02-06T01:17:35")
G = 9.81


def export(mseed: str, xml: str, out: str, origin: UTCDateTime = ORIGIN) -> None:
    st = read(mseed)
    inv = read_inventory(xml)
    st.merge(fill_value="interpolate")
    st.remove_sensitivity(inv)
    unit = inv.select(channel=st[0].stats.channel)[0][0][0].response \
        .instrument_sensitivity.input_units.lower()
    if unit not in ("m/s**2", "m/s2"):
        # velocity sensor -> differentiate to acceleration
        st.differentiate()

    st.trim(max(tr.stats.starttime for tr in st), min(tr.stats.endtime for tr in st))
    comps = {}
    for tr in st:
        comps[tr.stats.channel[-1]] = tr
    traces = [comps["Z"], comps["N"], comps["E"]]
    fs = int(round(traces[0].stats.sampling_rate))
    npts = min(tr.stats.npts for tr in traces)
    data = np.stack([tr.data[:npts] / G for tr in traces], axis=1).astype("<f4")
    t0 = float(traces[0].stats.starttime - origin)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"QEW1")
        f.write(struct.pack("<IIIf", fs, 3, npts, t0))
        f.write(data.tobytes())
    print(f"{out}: fs={fs} Hz, npts={npts}, t0={t0:.2f} s")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    export(*sys.argv[1:])
