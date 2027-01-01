"""pose_fk.PoseFk — the numpy kinematics of the console against MuJoCo (the model itself).

Needs the integrated model (~/robot/sim2rl) and MuJoCo; skipped where either is missing.
"""

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROBOT_CONSOLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND_TELEOP_DIR = os.path.join(os.path.dirname(ROBOT_CONSOLE_DIR), "hand_teleop")
sys.path.insert(0, ROBOT_CONSOLE_DIR)
sys.path.insert(0, HAND_TELEOP_DIR)

try:
    import mujoco

    HAVE_MUJOCO = True
except ImportError:
    HAVE_MUJOCO = False

from mapping import ARM_JOINTS  # noqa: E402
from pose_fk import DEFAULT_CACHE, PoseFk, rot_axis  # noqa: E402
from retarget import sim2rl_kin  # noqa: E402

#: the same directory the console and build_pose_fk_cache.py read (the validated sim2rl ba5b64b
#: copy in robot_console/fk_model/ when it exists, 2027-01-01; else sim2rl's HEAD)
MODEL_DIR = sim2rl_kin.robot_dir()
HAVE_MODEL = (MODEL_DIR / "mount.json").is_file() and DEFAULT_CACHE.is_file()

HOMING = {"shoulder_pan": 1277, "shoulder_lift": 1456, "elbow_flex": -711, "wrist_flex": 961, "wrist_roll": 971}
LIMITS = {
    "shoulder_pan": (36, 4058),
    "shoulder_lift": (797, 3297),
    "elbow_flex": (754, 3339),
    "wrist_flex": (894, 3200),
    "wrist_roll": (0, 4095),
}
HOME = [2037, 2408, 1614, 1932, 1079]
REST = [2061, 3266, 766, 892, 1378]
#: Measured with a ruler on 2026-12-30: {name: (raw counts, lowest fingertip [cm])}. mount.json's
#: table was fitted on these and the other poses of that day (sim2rl build.py RULER_FIT_20261230).
RULER = {
    "home19": ([1991, 2206, 1546, 1798, 81], 10.0),
    "touch": ([1990, 2205, 1546, 2079, 82], 0.0),
    "pose3": ([1991, 2219, 1341, 1384, 82], 14.0),
    "pose4": ([1991, 2499, 1556, 1373, 82], 40.0),
    "roll1671": ([1991, 2220, 1544, 1793, 1671], 9.0),
    "stall": ([2040, 2389, 1263, 1935, 1081], 0.5),
}


class RodriguesTest(unittest.TestCase):
    def test_rotation_about_z_by_a_quarter_turn(self):
        np.testing.assert_allclose(rot_axis([0, 0, 1], np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_full_turn_is_identity(self):
        np.testing.assert_allclose(rot_axis([0, 1, 0], 2 * np.pi), np.eye(3), atol=1e-12)


@unittest.skipUnless(HAVE_MODEL, "sim2rl の統合モデルと pose_fk_cache.json が必要")
class PoseFkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mount = json.loads((MODEL_DIR / "mount.json").read_text(encoding="utf-8"))
        cls.fk = PoseFk.load(DEFAULT_CACHE, cls.mount, HOMING, LIMITS, cache_dir=MODEL_DIR)

    def test_heights_of_the_2026_12_30_poses(self):
        """The numbers floor_limits.py prints for the same poses (rest: the limp arm folded up on
        the table, its hand in the air)."""
        home = self.fk.heights(HOME)
        self.assertAlmostEqual(home["tip_cm"], 22.72, delta=0.1)
        self.assertAlmostEqual(home["plate_cm"], 16.83, delta=0.1)
        self.assertAlmostEqual(home["hand_mount_cm"], 23.47, delta=0.1)
        rest = self.fk.heights(REST)
        self.assertAlmostEqual(rest["tip_cm"], 34.41, delta=0.1)
        self.assertAlmostEqual(rest["hand_mount_cm"], 25.61, delta=0.1)
        self.assertAlmostEqual(home["model_deg"]["shoulder_lift"], -32.24, delta=0.1)

    def test_the_table_matches_the_ruler_measurements(self):
        """The lowest fingertip the FK computes is within a centimetre or so of the ruler."""
        for name, (raw, measured) in RULER.items():
            with self.subTest(pose=name):
                self.assertAlmostEqual(self.fk.heights(raw)["tip_cm"], measured, delta=1.5)

    def test_clearance_matches_floor_limits(self):
        """PoseFk.clearance is the number floor_limits.py shrinks a box for — the same voxel-reduced
        point sets, moved with numpy: identical to FloorModel.min_clearance on the poses that matter
        (the limp pose, the home, the lowest corner of a box, a pose through the table) and on
        random ones. The console guards every goal with it (2026-12-31)."""
        if not HAVE_MUJOCO:
            self.skipTest("MuJoCo が必要")
        sys.path.insert(0, os.path.dirname(ROBOT_CONSOLE_DIR))
        from floor_limits import FloorModel

        self.assertTrue(self.fk.has_clearance(), "pose_fk_cache.json has no clearance point sets: rebuild it")
        floor = FloorModel(MODEL_DIR)  # the table moved by the caller's calibration is not needed for the points
        for name, raw in (
            ("limp", [1991, 3297, 767, 902, 80]),
            ("home", [1991, 2589, 1545, 1793, 82]),
            ("box corner", [1991, 2503, 1481, 1937, 2048]),
            ("through the table", [1991, 2589, 763, 1793, 2047]),
        ):
            with self.subTest(pose=name):
                self.assertAlmostEqual(self.fk.clearance(raw), floor.min_clearance(raw), places=6)
        rng = np.random.default_rng(3)
        for _ in range(20):
            raw = [rng.uniform(LIMITS[j][0], LIMITS[j][1]) for j in ARM_JOINTS]
            self.assertAlmostEqual(self.fk.clearance(raw), floor.min_clearance(raw), places=6)

    def test_clearance_parts_split_the_arm_from_the_hand(self):
        """min(arm, hand) is the clearance. The arm's number is the shoulder housing — much the same
        at the limp pose and at home — so the hand's own number is what tells the user how close the
        hand is: well up at home, low at the box corner."""
        limp = [1991, 3297, 767, 902, 80]
        home = [1991, 2589, 1545, 1793, 82]
        corner = [1991, 2503, 1481, 1937, 2048]
        for raw in (limp, home, corner):
            arm, hand = self.fk.clearance_parts(raw)
            self.assertAlmostEqual(min(arm, hand), self.fk.clearance(raw), places=9)
        arm_limp, _ = self.fk.clearance_parts(limp)
        arm_home, hand_home = self.fk.clearance_parts(home)
        _, hand_corner = self.fk.clearance_parts(corner)
        self.assertAlmostEqual(arm_home, arm_limp, delta=0.01)  # 8.3 vs 7.7 cm
        self.assertGreater(hand_home, 0.20)  # 22.8 cm
        self.assertLess(hand_corner, 0.07)  # 5.6 cm

    def test_a_changed_model_is_refused(self):
        """The cache carries the model files' digests: a model that changed since must not be used silently."""
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(MODEL_DIR / "mount.json", Path(tmp) / "mount.json")
            shutil.copy(MODEL_DIR / self.mount["model"], Path(tmp) / self.mount["model"])
            Path(tmp, "mount.json").write_text(Path(tmp, "mount.json").read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "changed since"):
                PoseFk.load(DEFAULT_CACHE, self.mount, HOMING, LIMITS, cache_dir=Path(tmp))

    @unittest.skipUnless(HAVE_MUJOCO, "MuJoCo が必要")
    def test_matches_mujoco_on_random_poses(self):
        """Tips (fingers straight), hand mount and the plate's lowest point, as MuJoCo computes them."""
        model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / self.mount["model"]))
        data = mujoco.MjData(model)
        tip_ids = [model.site(s).id for s in self.mount["tips"]["sites"]]
        mount_id = model.site("hand_mount").id
        arm_ids = {model.joint(j).id for j in ARM_JOINTS}
        hand = model.body(self.mount["mount"]["hand_body"]).id
        xmat_shape = (-1, 3, 3)
        rng = np.random.default_rng(7)
        for _ in range(40):
            raw = [rng.uniform(LIMITS[j][0], LIMITS[j][1]) for j in ARM_JOINTS]
            data.qpos[:] = model.qpos0
            for j, r in zip(ARM_JOINTS, self.fk.units.counts_to_model(np.asarray(raw))):
                data.qpos[model.jnt_qposadr[model.joint(j).id]] = r
            for j in range(model.njnt):
                if j not in arm_ids and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                    adr, lo_hi = model.jnt_qposadr[j], model.jnt_range[j]
                    data.qpos[adr] = min(max(0.0, lo_hi[0]), lo_hi[1])
            mujoco.mj_kinematics(model, data)
            plate = np.inf  # the hand's root body: every mesh vertex and box corner (as floor_limits does)
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) != hand:
                    continue
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = model.geom_dataid[g]
                    a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
                    pts = np.asarray(model.mesh_vert[a : a + n], dtype=float)
                elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    sx, sy, sz = model.geom_size[g]
                    pts = np.array([[x * sx, y * sy, z * sz] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
                else:
                    continue
                plate = min(plate, float((pts @ data.geom_xmat.reshape(xmat_shape)[g].T + data.geom_xpos[g])[:, 2].min()))
            got = self.fk.heights(raw)
            self.assertAlmostEqual(got["tip_cm"], float(data.site_xpos[tip_ids][:, 2].min()) * 100, places=4)
            self.assertAlmostEqual(got["hand_mount_cm"], float(data.site_xpos[mount_id][2]) * 100, places=4)
            self.assertAlmostEqual(got["plate_cm"], plate * 100, places=4)

    def test_a_missing_homing_frame_cannot_be_moved(self):
        mount = json.loads(json.dumps(self.mount))
        del mount["joint_map"]["homing_frame"]
        with self.assertRaises(ValueError):
            PoseFk.load(DEFAULT_CACHE, mount, HOMING, LIMITS, cache_dir=MODEL_DIR)


if __name__ == "__main__":
    unittest.main()
