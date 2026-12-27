#!/usr/bin/env python
"""Record a camera to a video file (ffmpeg is not installed on this Pi; cv2 is).

Usage:
    python record_camera.py --out OUT.mp4 [--device /dev/video0] [--seconds 300]
                            [--width 1280] [--height 720] [--fps 15]
"""

import argparse
import sys
import time

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        print(f"cannot open {args.device}", file=sys.stderr)
        return 1
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    print(f"recording {args.device} -> {args.out} for {args.seconds:.0f} s", flush=True)
    start = time.perf_counter()
    frames = 0
    while time.perf_counter() - start < args.seconds:
        ok, frame = cap.read()
        if not ok:
            print("frame grab failed", flush=True)
            break
        writer.write(frame)
        frames += 1
    cap.release()
    writer.release()
    print(f"wrote {frames} frames ({time.perf_counter() - start:.1f} s)", flush=True)
    return 0 if frames else 1


if __name__ == "__main__":
    sys.exit(main())
