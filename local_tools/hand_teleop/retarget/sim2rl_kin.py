"""The kinematics pieces of sim2rl (`qp_ik.py`, `fk_lookup.py`), read one file at a time, and the
robot description they go with (the integrated MJCF and its mount.json).

The Pi side runs in the fork's venv (Python 3.10) and sim2rl needs 3.12, so it cannot be imported
from there. The two files are written for this: no relative imports, numpy / mujoco / daqp only.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

DEFAULT_KIN_DIR = Path.home() / "robot" / "sim2rl" / "src" / "sim2rl" / "kin"
#: 統合 MJCF (so102 + AmazingHand) と mount.json。環境変数 SIM2RL_ROBOT_DIR で変えられる。
SIM2RL_ROBOT_DIR = Path.home() / "robot" / "sim2rl" / "assets" / "robots" / "so102_amazing_hand"
#: 実機のツール (コンソール・テレオペ・デモ収集) が使う模型は、**実機で検証済みの sim2rl `ba5b64b`
#: (2026-12-30 の定規合わせ) を `local_tools/robot_console/fk_model/` に展開してあるときはそれ**。
#: sim2rl の HEAD は RL 用に取付の向きや raw ↔ model の表を変えていくので、実機の FK と制御に
#: 無検証の変更が効かないようにする (2027-01-01: 変更の直後にコンソールが古いキャッシュとして
#: トルク ON を拒否した)。展開: `git -C ~/robot/sim2rl archive ba5b64b assets/robots/so102_amazing_hand
#: | tar -x -C local_tools/robot_console/fk_model --strip-components=3`
VALIDATED_ROBOT_DIR = Path(__file__).resolve().parents[2] / "robot_console" / "fk_model"
DEFAULT_ROBOT_DIR = VALIDATED_ROBOT_DIR if (VALIDATED_ROBOT_DIR / "mount.json").is_file() else SIM2RL_ROBOT_DIR


def kin_dir() -> Path:
    return Path(os.environ.get("SIM2RL_KIN_DIR", DEFAULT_KIN_DIR))


def load(name: str):
    """The module `name`.py of the sim2rl `kin` directory, loaded as it is."""
    path = kin_dir() / f"{name}.py"
    if not path.is_file():
        raise SystemExit(
            f"sim2rl の {path} が見つかりません。環境変数 SIM2RL_KIN_DIR で場所を指定してください。"
        )
    spec = importlib.util.spec_from_file_location(f"sim2rl_kin_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def robot_dir() -> Path:
    return Path(os.environ.get("SIM2RL_ROBOT_DIR", DEFAULT_ROBOT_DIR))


def load_mount(directory=None) -> dict:
    """mount.json of the integrated robot: joint units, poses, the hand's mounting."""
    path = robot_dir() if directory is None else Path(directory)
    with open(path / "mount.json", encoding="utf-8") as file:
        return json.load(file)
