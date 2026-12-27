#!/usr/bin/env python
"""Drive the SO-102 + AmazingHand from hand landmarks received over WebSocket (see wire.py).

Dry run (no robot, nothing is opened; try this first):
    python run_server.py --robot none --control arm_hand
Real robot (torque comes on and the hand opens at connect; Enter at this console enables motion):
    python run_server.py --robot so102_amazing_hand --control hand \\
        --arm-port /dev/serial/by-id/<arm adapter> --hand-port /dev/serial/by-id/<hand adapter>

Then open http://<Pi>:8790/ in a browser (camera and MediaPipe run there), run
pc/producer_py.py on a PC, or open https://<Pi>:8790/xr in the browser of a Quest headset (WebXR hand
tracking, so it needs --tls-cert / --tls-key). The robot moves only while the producer's ENGAGE switch
is held: a button or key, or with the Quest a fist of the other hand.

Console keys: Enter = enable motion (once at start, and again after an ESTOP),
              x = hold, q = quit. Ctrl+C = stop and torque off (the arm goes limp: support it).
"""

import argparse
import csv
import logging
import math
import select
import signal
import socket
import ssl
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml
from landmark_server import LandmarkServer
from mapping import ARM_JOINTS, FINGERS, ArmConfig, ArmDeltaMapper, FingerSmoother
from robot_io import ROBOT_ID, make_sink
from teleop import CONTROLS, HandTeleop
from xr import XrConfig, XrConverter

from lerobot.utils.robot_utils import precise_sleep

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
DEFAULT_CONFIG = HERE / "config" / "default.yaml"
DEFAULT_LOG_DIR = HERE.parent / "logs"

FINGER_OPTIONS = {
    "curl_angle_min": 20.0,  # bend that counts as open, degrees
    "curl_angle_max": 160.0,  # bend that counts as closed, degrees
    "curl_source": "lm",  # lm = normalised landmarks (Seeed wiki), world = metric landmarks
    "smooth_tau_s": 0.08,  # time constant of the low-pass on the finger curls
    "max_step": 0.12,  # max change of a finger curl per control tick at 30 Hz
}
JOINT_SHORT = {
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "wflex",
    "wrist_roll": "wroll",
}
FINGER_SHORT = {"index": "I", "middle": "M", "ring": "R", "thumb": "T"}

logger = logging.getLogger("hand_teleop")


def load_config(path: Path) -> dict:
    """Mapping options: a `fingers`, an `arm` and a `quest` section. Options left out keep their defaults."""
    data = yaml.safe_load(path.read_text()) if path.is_file() else {}
    if data is None:
        data = {}
    if not isinstance(data, dict) or set(data) - {"fingers", "arm", "quest"}:
        raise SystemExit(f"{path}: expected only 'fingers', 'arm' and 'quest' sections")
    fingers = dict(data.get("fingers") or {})
    unknown = set(fingers) - set(FINGER_OPTIONS)
    if unknown:
        raise SystemExit(f"{path}: unknown fingers option(s): {sorted(unknown)}")
    try:
        quest = XrConfig.from_dict(data.get("quest") or {})
    except ValueError as e:
        raise SystemExit(f"{path}: {e}") from None
    return {"fingers": {**FINGER_OPTIONS, **fingers}, "arm": ArmConfig.from_dict(data.get("arm") or {}), "quest": quest}


def local_addresses() -> list[str]:
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET)
    except OSError:
        return []
    # LAN first, then the rest, without the docker bridge
    def sort_key(address):
        return (not address.startswith("192.168."), address)

    return sorted(
        {info[4][0] for info in infos if not info[4][0].startswith(("127.", "172.17."))},
        key=sort_key,
    )


def status_line(result, status: dict) -> str:
    parts = [f"[{result.state:<10}]", f"lm {status.get('lm_fps', 0):>2}fps", f"age {status.get('age_ms') or 0:>5}ms"]
    if result.curls is not None:
        parts.append(" ".join(f"{FINGER_SHORT[name]} {value:.2f}" for name, value in result.curls.items()))
    if result.arm_sent is not None:
        parts.append(" ".join(f"{JOINT_SHORT[joint]} {value:+6.1f}" for joint, value in result.arm_sent.items()))
    return " | ".join(parts)


class CsvLogger:
    """One row per control tick: what the hand did and what was sent to the robot."""

    COLUMNS = (
        ["t_s", "state", "src", "lm_age_ms", "palm_x", "palm_y", "scale", "roll", "pitch"]
        + [f"curl_{name}" for name in FINGERS]
        + [f"target_{joint}" for joint in ARM_JOINTS]
        + [f"sent_{joint}" for joint in ARM_JOINTS]
        + [f"finger_{name}" for name in FINGERS]
    )

    def __init__(self, path: Path):
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.COLUMNS)
        self._last_flush = time.perf_counter()
        self.path = path

    def log(self, t_s: float, result, source: str | None, age_s: float) -> None:
        def num(value, digits=3):
            return "" if value is None or not math.isfinite(value) else f"{value:.{digits}f}"

        palm = [result.palm.x, result.palm.y, result.palm.scale, result.palm.roll, result.palm.pitch] if result.palm else [None] * 5
        row = [f"{t_s:.3f}", result.state, source or "", num(age_s * 1000, 0)]
        row += [num(value) for value in palm]
        row += [num(result.curls[name]) if result.curls else "" for name in FINGERS]
        row += [num(result.arm_targets[joint]) if result.arm_targets else "" for joint in ARM_JOINTS]
        row += [num(result.arm_sent[joint]) if result.arm_sent else "" for joint in ARM_JOINTS]
        row += [num(result.fingers_sent[name]) if result.fingers_sent else "" for name in FINGERS]
        self._writer.writerow(row)
        if time.perf_counter() - self._last_flush > 1.0:
            self._file.flush()
            self._last_flush = time.perf_counter()

    def close(self) -> None:
        self._file.close()


class _ConsoleHandler(logging.StreamHandler):
    """Start every log line on a fresh line, clear of the one-line status display."""

    def emit(self, record):
        self.stream.write("\r\033[K" + self.format(record) + "\n")
        self.stream.flush()


class TeleopRunner:
    def __init__(self, args, config: dict):
        fingers = config["fingers"]
        self.args = args
        self.fps = args.fps
        self.duration = args.duration
        self.real_robot = args.robot != "none"
        self.sink = make_sink(
            args.robot, args.max_relative_target, args.arm_port, args.hand_port, args.robot_id, args.wrist_layout
        )
        self.teleop = HandTeleop(
            self.sink,
            ArmDeltaMapper(config["arm"]),
            FingerSmoother(fingers["smooth_tau_s"], fingers["max_step"]),
            control=args.control,
            hand=args.hand,
            stale_s=args.stale_s,
            curl_source=fingers["curl_source"],
            curl_angles=(fingers["curl_angle_min"], fingers["curl_angle_max"]),
        )
        self.server = LandmarkServer(
            args.host,
            args.port,
            WEB_DIR,
            xr=XrConverter(config["quest"]),
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
        )
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        if self.real_robot:
            self.teleop.disarm()  # motion stays off until Enter at the console
        log_dir = None if args.no_log else Path(args.log_dir)
        self.csv = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            self.csv = CsvLogger(log_dir / f"hand_teleop_{datetime.now():%Y%m%d_%H%M%S}.csv")

    def loop(self) -> None:
        """Control loop, one tick per period. Stops itself on a robot or bus error."""
        period = 1.0 / self.fps
        start = time.perf_counter()
        last_print = start
        interactive = sys.stdout.isatty()
        print_period = 1.0 / self.args.console_hz if interactive else 1.0
        while not self.stop_event.is_set():
            tick = time.perf_counter()
            try:
                if self.server.take_estop():
                    self.teleop.disarm()
                    logger.warning("ESTOP: 動作を保持しました。このコンソールで Enter を押すと再開します。")
                sample, engage, t_recv, source = self.server.snapshot()
                age_s = tick - t_recv if t_recv is not None else float("inf")
                result = self.teleop.tick(sample, engage, age_s, tick)
                status = self.status(result, age_s)
                self.server.set_status(status)
                if self.csv is not None:
                    self.csv.log(tick - start, result, source, age_s)
                if not self.args.quiet and tick - last_print >= print_period:
                    self.print_status(result, status, interactive)
                    last_print = tick
            except Exception as e:  # noqa: BLE001
                self.error = e
                logger.exception("control loop failed, stopping")
                self.stop_event.set()
                return
            if self.duration is not None and tick - start >= self.duration:
                self.stop_event.set()
                break
            precise_sleep(period - (time.perf_counter() - tick))

    def status(self, result, age_s: float) -> dict:
        palm = result.palm
        return {
            "state": result.state,
            "armed": self.teleop.armed,
            "control": self.args.control,
            "lm_fps": self.server.lm_fps(),
            "age_ms": round(age_s * 1000) if math.isfinite(age_s) else None,
            "palm": None if palm is None else {k: round(v, 4) for k, v in palm.__dict__.items()},
            "curls": None if result.curls is None else {k: round(v, 3) for k, v in result.curls.items()},
            "targets": None if result.arm_targets is None else {k: round(v, 2) for k, v in result.arm_targets.items()},
            "arm_sent": None if result.arm_sent is None else {k: round(v, 2) for k, v in result.arm_sent.items()},
            "fingers_sent": None if result.fingers_sent is None else {k: round(v, 3) for k, v in result.fingers_sent.items()},
        }

    def print_status(self, result, status: dict, interactive: bool) -> None:
        line = status_line(result, status)
        if interactive:
            sys.stdout.write("\r\033[K" + line)
        else:
            sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def console(self) -> bool:
        """Block until quit, Ctrl+C or a control-loop error. Returns False if the loop failed."""
        if self.real_robot:
            print(
                "\n接続しました（トルク ON、ハンドは開きます）。\n"
                "  - 腕の周囲に物を置かない。終了時はトルクが切れて腕が脱力するので支える。\n"
                "  - ブラウザ／producer の ENGAGE が押されている間だけ動きます（Quest はもう一方の手を握っている間）。\n"
                "  - 動かしたくなくなったら x（保持）、今すぐ止めたいときは Ctrl+C。"
            )
        if not sys.stdin.isatty():
            if self.real_robot:
                raise SystemExit("実機モードは対話ターミナルから実行してください（Enter で動作を有効化するため）。")
            self.teleop.arm()
            while not self.stop_event.wait(0.2):
                pass
            return self.error is None

        print("\nEnter = 動作を有効化 / x = 保持 / q = 終了")
        while not self.stop_event.is_set():
            ready, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not ready:
                continue
            line = sys.stdin.readline()
            if line == "":  # stdin closed: nothing can be typed any more
                if self.real_robot:
                    self.teleop.disarm()
                    logger.warning("stdin が閉じられたため動作を保持します。Ctrl+C で終了してください。")
                    while not self.stop_event.wait(0.2):
                        pass
                    break
                self.teleop.arm()
                while not self.stop_event.wait(0.2):
                    pass
                break
            command = line.strip().lower()
            if command in ("", "y", "yes"):
                if not self.teleop.armed:
                    self.teleop.arm()
                    print("動作を有効化しました。ENGAGE を長押しすると追従します。")
            elif command in ("x", "s", "stop"):
                if self.teleop.armed:
                    self.teleop.disarm()
                    print("動作を保持しました（再度 Enter で再開）。")
            elif command in ("q", "quit", "exit"):
                break
            else:
                print("Enter = 動作を有効化 / x = 保持 / q = 終了")
        return self.error is None

    def stop(self) -> None:
        self.stop_event.set()
        self.server.stop()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=["none", "so102_amazing_hand"], default="none", help="none = dry run (default)")
    ap.add_argument("--control", choices=CONTROLS, default="hand", help="what follows the hand (default: hand)")
    ap.add_argument("--arm-port", help="serial port of the SO-102 arm (by-id path)")
    ap.add_argument("--hand-port", help="serial port of the AmazingHand (by-id path)")
    ap.add_argument(
        "--wrist-layout",
        choices=["stock", "wrist_sts3250"],
        default="stock",
        help="servo models on the arm bus: wrist_sts3250 once servos 4 and 5 are STS3250 (default stock)",
    )
    ap.add_argument(
        "--robot-id",
        default=ROBOT_ID,
        help="robot id, i.e. the calibration file to use (a swapped arm has its own calibration)",
    )
    ap.add_argument(
        "--max-relative-target", type=float, default=2.0,
        help="max arm joint step per tick (dry run: units, real robot: lerobot max_relative_target; default 2)",
    )
    ap.add_argument("--hand", choices=["any", "right", "left"], default="any", help="which hand to follow")
    ap.add_argument("--stale-s", type=float, default=0.3, help="hold when the landmarks are older than this (default 0.3)")
    ap.add_argument("--fps", type=float, default=30.0, help="control loop rate (default 30)")
    ap.add_argument("--host", default="0.0.0.0", help="interface for the web page and WebSocket (default all)")
    ap.add_argument("--port", type=int, default=8790, help="TCP port (default 8790; 8765 is the Web Remote)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="mapping options (YAML)")
    ap.add_argument(
        "--tls-cert",
        type=Path,
        help="certificate (PEM) to serve HTTPS / WSS, as a Quest browser needs for WebXR; make one with tools/make_tls_cert.py",
    )
    ap.add_argument("--tls-key", type=Path, help="private key (PEM) of --tls-cert (default: the certificate file)")
    ap.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="where to write the CSV log (default ../logs)")
    ap.add_argument("--no-log", action="store_true", help="do not write a CSV log")
    ap.add_argument("--duration", type=float, default=None, help="exit after this many seconds")
    ap.add_argument("--console-hz", type=float, default=5.0, help="status line refresh rate (default 5)")
    ap.add_argument("--quiet", action="store_true", help="no status line")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.tls_key is not None and args.tls_cert is None:
        ap.error("--tls-key needs --tls-cert")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    for option, path in (("--tls-cert", args.tls_cert), ("--tls-key", args.tls_key)):
        if path is not None and not path.is_file():
            print(f"{option} のファイルがありません: {path}\ntools/make_tls_cert.py で証明書と秘密鍵を作れます。", file=sys.stderr)
            return 1
    handler = _ConsoleHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=[handler])

    runner = TeleopRunner(args, config)
    try:
        runner.server.start()
    except ssl.SSLError as e:
        print(
            f"TLS 証明書を読み込めませんでした: {e}\n"
            f"tools/make_tls_cert.py で証明書と秘密鍵を作り、--tls-cert と --tls-key に渡してください。",
            file=sys.stderr,
        )
        return 1
    except OSError as e:
        print(
            f"ポート {args.port} を開けませんでした: {e}\n"
            f"すでに起動している hand_teleop や Web Remote がないか確認してください: ss -ltnp | grep {args.port}",
            file=sys.stderr,
        )
        return 1

    port = runner.server.port_actual
    addresses = local_addresses() or ["<Pi の IP>"]
    scheme = runner.server.scheme
    print(f"Landmark server on port {port}  (robot={args.robot}, control={args.control}, {scheme})")
    for address in addresses:
        print(f"  ページ:   {scheme}://{address}:{port}/      WebSocket: {scheme}://{address}:{port}/ws")
    quest = f"  Quest 3:  {scheme}://{addresses[0]}:{port}/xr"
    if scheme == "https":
        print(f"{quest}      （ブラウザの証明書の警告は受理してください）")
    else:
        print(f"{quest}  ← Quest は HTTPS が必要です（--tls-cert と --tls-key）")
    if runner.csv is not None:
        print(f"  ログ:     {runner.csv.path}")

    exit_code = 0
    thread = None
    try:
        if runner.real_robot:
            print("lerobot を読み込んでロボットに接続しています（Pi 4 で 30 秒ほどかかります）...", flush=True)
        runner.sink.connect()  # real robot: torque comes on here
        thread = threading.Thread(target=runner.loop, name="control-loop", daemon=True)
        thread.start()
        if not runner.console():
            exit_code = 1
    except KeyboardInterrupt:
        print("\n停止します（トルク OFF）...")
    finally:
        runner.stop()
        if thread is not None:
            thread.join(3)
        try:
            runner.sink.disconnect()
        finally:
            if runner.csv is not None:
                runner.csv.close()
    return exit_code


def _sigterm(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _sigterm)
    sys.exit(main())
