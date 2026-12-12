#!/usr/bin/env python
"""Send MediaPipe hand landmarks from a camera or a video file to the Pi hand-teleop server.

Runs on a PC (Windows, Linux) or on the Pi itself. The video and MediaPipe stay on this machine;
only the 21 landmarks per frame go over WebSocket (format: ../wire.py).

Usage:
    python producer_py.py --pi ws://<pi-ip>:8790/ws --source 0                  # webcam
    python producer_py.py --pi ws://<pi-ip>:8790/ws --source clip.mp4 --speed 0.5
    python producer_py.py --pi ws://<pi-ip>:8790/ws --source clip.mp4 --dump landmarks.jsonl
    python producer_py.py --pi ws://<pi-ip>:8790/ws --play landmarks.jsonl

Keys (in the video window, or anywhere when pynput is installed):
    Space (hold) = ENGAGE, T = toggle ENGAGE, Esc or S = stop (ESTOP), Q = quit.
`--engage always` sends ENGAGE the whole time: replays and tests only.
"""

import argparse
import asyncio
import json
import os
import queue
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wire import hand_entry, lm_message  # noqa: E402

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEFAULT_MODEL = Path.home() / ".cache" / "hand_teleop" / "hand_landmarker.task"
# MediaPipe hand connections, in case the installed package does not expose them.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
WINDOW = "hand teleop"


def ensure_model(path: Path) -> Path:
    """Use the given model file, downloading the MediaPipe hand landmarker once if it is missing."""
    if path.is_file():
        return path
    if path.exists():
        raise SystemExit(f"{path} is not a file")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading the hand landmarker model to {path} ...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, path)  # noqa: S310
    return path


def build_landmarker(path: Path, delegate: str, num_hands: int):
    import mediapipe as mp

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(path),
            delegate=mp.tasks.BaseOptions.Delegate.GPU if delegate == "gpu" else mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def open_source(spec: str, width: int, height: int):
    """Camera index, device path, video file or stream URL -> (VideoCapture, is_live, nominal fps)."""
    if spec.isdigit():
        index = int(spec)
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        live = True
    else:
        cap = cv2.VideoCapture(spec)
        live = "://" in spec
    if not cap.isOpened():
        raise SystemExit(
            f"cannot open video source {spec!r}. Check the camera index (--list-cameras), the file path or the URL."
        )
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, live, fps if fps and fps > 0 else 30.0


def list_cameras(count: int = 6) -> None:
    for index in range(count):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if cap.isOpened():
            width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print(f"  camera {index}: {width:.0f}x{height:.0f}")
            cap.release()


class Keys:
    """ENGAGE switch and stop / quit requests from the keyboard."""

    def __init__(self, always: bool):
        self.always = always
        self._held = False
        self._toggle = False
        self._estop = False
        self._quit = False
        self._lock = threading.Lock()

    @property
    def engage(self) -> bool:
        with self._lock:
            return self.always or self._held or self._toggle

    @property
    def quit(self) -> bool:
        with self._lock:
            return self._quit

    def set_held(self, value: bool) -> None:
        with self._lock:
            self._held = value

    def toggle(self) -> None:
        with self._lock:
            self._toggle = not self._toggle

    def stop(self, quit_after: bool = False) -> None:
        with self._lock:
            self._held = self._toggle = False
            self._estop = True
            self._quit = quit_after

    def take_estop(self) -> bool:
        with self._lock:
            estop, self._estop = self._estop, False
        return estop


def start_key_listener(keys: Keys) -> bool:
    """Global key listener: holding Space works even when the video window is not focused."""
    try:
        from pynput import keyboard
    except ImportError:
        return False

    def on_press(event):
        letter = getattr(event, "char", "")
        if event == keyboard.Key.space:
            keys.set_held(True)
        elif letter in ("t", "T"):
            keys.toggle()
        elif letter in ("s", "S", "q", "Q") or event == keyboard.Key.esc:
            keys.stop(quit_after=letter in ("q", "Q"))

    def on_release(event):
        if event == keyboard.Key.space:
            keys.set_held(False)

    try:
        keyboard.Listener(on_press=on_press, on_release=on_release, daemon=True).start()
    except Exception as error:  # noqa: BLE001  (no display on this machine, missing X libraries, ...)
        print(f"no global key listener ({type(error).__name__}): keys work only in the video window.")
        return False
    return True


class Sender(threading.Thread):
    """Keeps one WebSocket to the Pi open in the background and sends whatever it is given."""

    def __init__(self, url: str):
        super().__init__(name="sender", daemon=True)
        self.url = url
        self.connected = False
        self.status: dict = {}
        self._frames: queue.Queue = queue.Queue(maxsize=4)  # only the newest frames matter
        self._control: dict | None = None  # switch / estop message, never dropped
        self._control_lock = threading.Lock()
        self._stopping = threading.Event()

    def stop(self) -> None:
        self._stopping.set()

    def send_frame(self, frame: dict) -> None:
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(frame)
            except queue.Full:
                pass

    def send_control(self, engage: bool) -> None:
        with self._control_lock:
            self._control = {"type": "control", "engage": bool(engage)}

    def send_estop(self) -> None:
        with self._control_lock:
            self._control = {"type": "estop"}

    def run(self) -> None:
        asyncio.run(self._run())

    async def _run(self) -> None:
        import websockets

        loop = asyncio.get_running_loop()
        pool = ThreadPoolExecutor(1)
        while not self._stopping.is_set():
            try:
                async with websockets.connect(self.url, max_size=4_000_000, ping_interval=5) as ws:
                    self.connected = True
                    print(f"connected to {self.url}", flush=True)
                    reader = asyncio.create_task(self._read(ws))
                    try:
                        while not self._stopping.is_set():
                            message = self._take_control()
                            if message is None:
                                try:
                                    message = await loop.run_in_executor(pool, self._frames.get, True, 0.1)
                                except queue.Empty:
                                    continue
                            await ws.send(json.dumps(message))
                    finally:
                        reader.cancel()
            except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as error:
                if self._stopping.is_set():
                    break
                print(f"connection to the Pi lost ({type(error).__name__}), retrying ...", flush=True)
            finally:
                self.connected = False
            if not self._stopping.is_set():
                await asyncio.sleep(1.0)

    def _take_control(self) -> dict | None:
        with self._control_lock:
            message, self._control = self._control, None
        return message

    async def _read(self, ws) -> None:
        try:
            async for text in ws:
                message = json.loads(text)
                if message.get("type") == "status":
                    self.status = message
        except Exception:  # noqa: BLE001
            return  # the connection is going away; _run() reconnects


def hands_of(result) -> list[dict]:
    """MediaPipe result -> the "hands" list of the wire format."""
    handedness, world = result.handedness, result.hand_world_landmarks
    hands = []
    for i, landmarks in enumerate(result.hand_landmarks):
        category = handedness[i][0] if i < len(handedness) and handedness[i] else None
        has_world = i < len(world) and len(world[i]) == 21
        hands.append(
            hand_entry(
                [[p.x, p.y, p.z] for p in landmarks],
                getattr(category, "category_name", None) or getattr(category, "display_name", "Unknown"),
                float(getattr(category, "score", 0.0)),
                [[p.x, p.y, p.z] for p in world[i]] if has_world else None,
            )
        )
    return hands


def draw(frame, result, lines: list[str]):
    """Skeleton of every hand plus a text panel (ASCII only: OpenCV cannot draw Japanese)."""
    height, width = frame.shape[:2]
    for landmarks in result.hand_landmarks:
        points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 3, (0, 0, 255), -1)
    y = 22
    for text in lines:
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    return frame


def read_replay(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"replay file not found: {path}")
    frames = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not frames:
        raise SystemExit(f"replay file is empty: {path}")
    return frames


class Producer:
    def __init__(self, args, global_keys: bool = True):
        self.args = args
        self.global_keys = global_keys
        self.keys = Keys(always=args.engage == "always")
        self.sender = Sender(args.pi)
        self.sender.start()
        self.t0 = time.perf_counter()  # the duration and the frame rate are measured from here
        self.pass_start = self.t0  # pacing origin of the current replay pass
        self.sent = 0
        self.last_engage = None
        self.last_report = 0.0
        self.dump = args.dump.open("w") if args.dump else None

    def expired(self) -> bool:
        return self.args.duration is not None and time.perf_counter() - self.t0 > self.args.duration

    def poll_keys(self) -> None:
        if self.keys.take_estop():
            self.sender.send_estop()
        engage = self.keys.engage
        if engage != self.last_engage:
            self.last_engage = engage
            self.sender.send_control(engage)

    def report(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self.last_report < 2.0:
            return
        self.last_report = now
        status = self.sender.status
        rate = self.sent / max(now - self.t0, 1e-6)
        print(
            f"sent {self.sent} frames ({rate:.1f}/s) | engage={'ON' if self.keys.engage else 'off'} | "
            f"Pi: {status.get('state', '-')} {status.get('lm_fps', 0)}fps",
            flush=True,
        )

    def hud(self) -> list[str]:
        status = self.sender.status
        return [
            f"ENGAGE {'ON ' if self.keys.engage else 'off'}  {self.key_help()}",
            f"Pi: {'connected' if self.sender.connected else 'DISCONNECTED'}  state: {status.get('state', '-')}",
            f"{status.get('lm_fps', 0)} fps on the Pi   arm: "
            + " ".join(f"{k.split('_')[0]}{v:+.0f}" for k, v in (status.get("arm_sent") or {}).items()),
        ]

    def window_key(self) -> bool:
        """Keys typed in the video window. Returns False to quit."""
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            return False
        if key in (27, ord("s"), ord("S")):
            self.keys.stop()
        elif key in (ord("t"), ord("T")) or (key == ord(" ") and not self.global_keys):
            self.keys.toggle()
        return True

    def run_camera(self) -> None:
        import mediapipe as mp

        args = self.args
        cap, live, source_fps = open_source(args.source, args.width, args.height)
        landmarker = build_landmarker(ensure_model(args.model), args.delegate, args.num_hands)
        period = 1.0 / args.fps if live else 1.0 / (source_fps * args.speed)
        mirror = args.mirror if args.mirror is not None else (live and args.source.isdigit())
        print(f"source {args.source!r} at {1.0 / period:.1f} fps, mirror={mirror}. " + self.key_help())
        while not self.keys.quit and not self.expired():
            tick = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if not live and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("the camera stopped giving frames" if live else "end of the video", flush=True)
                break
            self.poll_keys()
            if mirror:
                frame = cv2.flip(frame, 1)  # selfie view: what you see is what the landmarks say
            height, width = frame.shape[:2]
            rgb = np.ascontiguousarray(frame[:, :, ::-1])
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(tick * 1000))  # timestamps have to increase
            self.send(lm_message(hands_of(result), engage=self.keys.engage, src="py", size=(width, height), t=int(tick * 1000)))
            if not args.no_window:
                cv2.imshow(WINDOW, draw(frame, result, self.hud()))
                if not self.window_key():
                    break
            self.report()
            time.sleep(max(period - (time.perf_counter() - tick), 0.0))
        cap.release()

    def send(self, message: dict) -> None:
        if self.dump is not None:
            self.dump.write(json.dumps(message) + "\n")
        self.sender.send_frame(message)
        self.sent += 1

    def run_replay(self) -> None:
        frames = read_replay(self.args.play)
        base = frames[0].get("t", 0)
        print(f"replaying {len(frames)} frames from {self.args.play} at {self.args.speed}x. " + self.key_help())
        while not self.keys.quit and not self.expired():
            self.pass_start = time.perf_counter()
            for frame in frames:
                if self.keys.quit or self.expired():
                    break
                self.poll_keys()
                due = (frame.get("t", base) - base) / 1000.0 / self.args.speed
                time.sleep(max(self.pass_start + due - time.perf_counter(), 0.0))
                # Fresh timestamps: the Pi drops frames older than the previous one, and a loop
                # would replay the same clock.
                frame = {**frame, "type": "lm", "engage": self.keys.engage, "src": "replay"}
                frame["t"] = int(time.perf_counter() * 1000)
                self.send(frame)
                self.report()
            if not self.args.loop:
                break
        self.report(force=True)

    def key_help(self) -> str:
        if self.args.no_window and not self.global_keys:
            return "no keys in this mode: use --engage always, or Ctrl+C to quit."
        if self.global_keys:
            return "hold Space = ENGAGE, T = toggle, Esc/S = stop, Q = quit."
        return "Space (video window) = toggle ENGAGE, T = toggle, Esc/S = stop, Q = quit."

    def close(self) -> None:
        self.sender.send_control(False)
        time.sleep(0.2)  # let the release reach the Pi
        self.sender.stop()
        self.sender.join(2)
        if self.dump is not None:
            self.dump.close()
        if not self.args.no_window:
            cv2.destroyAllWindows()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pi", default="ws://127.0.0.1:8790/ws", help="WebSocket URL of run_server.py on the Pi (default: the ssh tunnel; ws://<pi-ip>:8790/ws for direct LAN access)")
    ap.add_argument("--source", default="0", help="camera index, video file, or stream URL")
    ap.add_argument("--play", type=Path, help="re-send a stream recorded with --dump (no camera, no MediaPipe)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=30.0, help="max frames per second for a camera (default 30)")
    ap.add_argument("--num-hands", type=int, default=1)
    ap.add_argument("--delegate", choices=["cpu", "gpu"], default="cpu", help="gpu works on Linux only")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="hand_landmarker.task (downloaded once)")
    ap.add_argument("--mirror", dest="mirror", action="store_true", default=None, help="webcam view like a mirror")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false", help="send the image as shot (recordings)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed of video files and replays")
    ap.add_argument("--loop", action="store_true", help="start over when a video file or replay ends")
    ap.add_argument("--dump", type=Path, help="write the landmark frames to this file (JSON lines)")
    ap.add_argument("--engage", choices=["key", "always"], default="key")
    ap.add_argument("--no-window", action="store_true", help="headless (no OpenCV window)")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--duration", type=float, default=None, help="exit after this many seconds")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.list_cameras:
        list_cameras()
        return 0
    if args.engage == "always":
        print("WARNING: --engage always sends ENGAGE the whole time. Replays and tests only.")
    producer = Producer(args, global_keys=False)
    try:
        producer.global_keys = start_key_listener(producer.keys)
        if args.play is not None:
            producer.run_replay()
        else:
            producer.run_camera()
    except KeyboardInterrupt:
        pass
    finally:
        producer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
