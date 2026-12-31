"""Keep one full-resolution camera frame every --period-s from rooster_frame_dir_publisher's rolling directory.

  python3 frame_keeper.py --src /tmp/frames_R1 --dst /tmp/kept_R1 --prefix R1 [--period-s 2]

The publisher keeps only its last 30 frames; this copies the newest one as <prefix>_<unix time>.jpg, its
file time being the wall clock the fleet's logs use, so a frame lines up with drone_<id>.jsonl. Stdlib only:
it runs in robotican_dev beside the publisher. Stops on SIGINT or SIGTERM.
"""
import argparse
import os
import shutil
import signal
import time


def newest_frame(src: str):
    frames = [e for e in os.scandir(src) if e.name.endswith(".jpg")] if os.path.isdir(src) else []
    return max(frames, key=lambda e: e.stat().st_mtime, default=None)


def keep(src: str, dst: str, prefix: str, period_s: float, running) -> int:
    os.makedirs(dst, exist_ok=True)
    kept, last_name = 0, None
    while running():
        frame = newest_frame(src)
        if frame is not None and frame.name != last_name:
            try:
                shutil.copy2(frame.path, os.path.join(dst, "%s_%.2f.jpg" % (prefix, frame.stat().st_mtime)))
                last_name, kept = frame.name, kept + 1
            except FileNotFoundError:   # the publisher's rolling window deleted it first
                pass
        time.sleep(period_s)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--period-s", type=float, default=2.0)
    args = parser.parse_args()
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    kept = keep(args.src, args.dst, args.prefix, args.period_s, lambda: not stop)
    print("kept %d frames in %s" % (kept, args.dst), flush=True)


if __name__ == "__main__":
    main()
