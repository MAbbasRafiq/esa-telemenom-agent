"""Run the live monitor without the API, for testing and calibration.

  conda activate esa-agent
  cd ~/ESA_ADB/esa-telemanom-agent
  python -m monitor.cli --start "2007-03-01" --days 2 --speed max --db data/monitor_try.sqlite --fresh
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "agent"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

import config  # noqa: E402,F401
from config import CHANNELS_CSV, DATA_DIR, EVENT_GAP_MINUTES, MODEL_DIR, MONITOR_DB, STREAM_CSV  # noqa: E402

from monitor.detector import OnlineTelemanom  # noqa: E402
from monitor.service import MonitorService, load_subsystems  # noqa: E402
from monitor.source import ReplaySource  # noqa: E402
from monitor.store import EventStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="mission time to start detecting from")
    ap.add_argument("--days", type=float, default=1.0, help="mission days to process")
    ap.add_argument("--speed", default="max", help="multiple of real time, or 'max'")
    ap.add_argument("--db", default=str(MONITOR_DB))
    ap.add_argument("--csv", default=str(STREAM_CSV))
    ap.add_argument("--fresh", action="store_true", help="empty the database first")
    args = ap.parse_args()

    detector = OnlineTelemanom(MODEL_DIR)
    store = EventStore(Path(args.db), subsystem_of=load_subsystems(CHANNELS_CSV))
    if args.fresh:
        store.clear()
    speed = None if args.speed == "max" else float(args.speed)
    svc = MonitorService(
        lambda progress: ReplaySource(Path(args.csv), detector.input_channels, DATA_DIR, progress=print),
        detector, store, speed=speed, start_ts=args.start, gap_minutes=EVENT_GAP_MINUTES,
    )
    stop_at = pd.Timestamp(args.start) + pd.Timedelta(days=args.days)
    t0 = time.monotonic()
    svc.start()
    last_print = 0.0
    while True:
        time.sleep(1.0)
        st = svc.status()
        if st["phase"] == "error":
            raise SystemExit(f"monitor error: {st['error']}")
        if time.monotonic() - last_print > 10:
            print(f"[{time.monotonic() - t0:6.0f}s] {st['phase']:<13} mission={st['mission_time']} "
                  f"speed≈{st['achieved_speed']}x events={st['events_total']}", flush=True)
            last_print = time.monotonic()
        if st["phase"] == "finished" or (svc.mission_ts is not None and svc.mission_ts >= stop_at):
            break
    svc.stop()
    wall = time.monotonic() - t0
    events = store.query(start=args.start, end=stop_at, newest_first=False, limit=1000)
    print(f"\nProcessed to {svc.mission_ts} in {wall:.0f}s wall. {len(events)} event(s):")
    for ev in events:
        print(f"  #{ev['id']:<4} {ev['start_ts']} → {ev['end_ts']}  {ev['status']:<7} "
              f"{ev['severity']:<6} peak={ev['peak_score']:.2f} ch={ev['n_channels']:<2} {ev['summary']}")


if __name__ == "__main__":
    main()
