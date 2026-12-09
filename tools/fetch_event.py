"""Download real 2023 Kahramanmaras earthquake recordings from KOERI (Kandilli).

Data source: KOERI EIDA FDSN web service (open access, no registration).
Mainshock: 2023-02-06 01:17:35 UTC, Mw 7.7-7.8, Pazarcik (Kahramanmaras).

Usage:  python tools/fetch_event.py
"""
from pathlib import Path

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ORIGIN = UTCDateTime("2023-02-06T01:17:35")
# (network, station, channels) - KHMN is a strong-motion accelerometer in Pazarcik
STATIONS = [
    ("KO", "KHMN", "HN?"),  # accelerometer, Pazarcik / Kahramanmaras (~22 km)
    ("KO", "KRTS", "HN?"),  # accelerometer, Karatas / Adana (~163 km)
    ("KO", "KMRS", "HH?"),  # broadband seismometer, Kahramanmaras city (~33 km)
]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    client = Client("KOERI")
    for net, sta, cha in STATIONS:
        out = RAW / f"{net}.{sta}.mainshock.mseed"
        st = client.get_waveforms(net, sta, "*", cha, ORIGIN - 30, ORIGIN + 150)
        st.merge(fill_value="interpolate")
        st.write(str(out), format="MSEED")
        print(f"saved {out.name}: {st}")
        inv = client.get_stations(network=net, station=sta, channel=cha,
                                  starttime=ORIGIN, endtime=ORIGIN + 1,
                                  level="response")
        inv.write(str(RAW / f"{net}.{sta}.xml"), format="STATIONXML")


if __name__ == "__main__":
    main()
