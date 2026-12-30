#!/usr/bin/env python
"""Export the console's kinematics cache (pose_fk_cache.json) from the integrated MJCF.

Needs MuJoCo (the fork's venv); run it after the MJCF or mount.json changes:

    .venv/bin/python local_tools/robot_console/build_pose_fk_cache.py

The cache holds the five arm joints as the model defines them and, in the wrist-roll body's
frame, the fingertips with the fingers straight, the convex hull of the hand's mounting plate
(its meshes and palm boxes) and the hand mount point — everything `pose_fk.PoseFk` needs to
compute heights without loading MuJoCo. The model files' sha256 go in with them.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hand_teleop"))

import mujoco  # noqa: E402
from mapping import ARM_JOINTS  # noqa: E402
from retarget import sim2rl_kin  # noqa: E402

OUTPUT = HERE / "pose_fk_cache.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    robot_dir = sim2rl_kin.robot_dir()
    mount = json.loads((robot_dir / "mount.json").read_text(encoding="utf-8"))
    model_path = robot_dir / mount["model"]
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    joints = []
    for name in ARM_JOINTS:
        jid = model.joint(name).id
        body = int(model.jnt_bodyid[jid])
        joints.append(
            {
                "name": name,
                "body": model.body(body).name,
                "body_pos": [float(v) for v in model.body_pos[body]],
                "body_quat": [float(v) for v in model.body_quat[body]],
                "jnt_pos": [float(v) for v in model.jnt_pos[jid]],
                "jnt_axis": [float(v) for v in model.jnt_axis[jid]],
                # the joint's reference angle: MuJoCo rotates by qpos - qpos0
                "jnt_ref": float(model.qpos0[model.jnt_qposadr[jid]]),
            }
        )

    # fingers straight: every non-arm hinge to 0 (clipped to its range), arm at 0
    arm_ids = {model.joint(j).id for j in ARM_JOINTS}
    data.qpos[:] = model.qpos0
    for j in range(model.njnt):
        if j not in arm_ids and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            adr, rng = model.jnt_qposadr[j], model.jnt_range[j]
            data.qpos[adr] = min(max(0.0, rng[0]), rng[1])
    mujoco.mj_kinematics(model, data)
    # the wrist-roll body's frame (a *body* frame: xpos/xmat, not the geom arrays)
    gripper = model.body("gripper").id
    frame_body = model.body(gripper).name
    xw = data.xpos[gripper]
    rw = data.xmat.reshape(-1, 3, 3)[gripper]

    def to_local(points):
        return (np.asarray(points, dtype=float) - xw) @ rw

    tips = to_local(data.site_xpos[[model.site(s).id for s in mount["tips"]["sites"]]])
    hand_mount = to_local(data.site_xpos[model.site("hand_mount").id])

    # the hand's mounting plate: convex hull of every mesh vertex and box corner of its body,
    # placed in the world (the exact lowest point is always a hull vertex)
    from scipy.spatial import ConvexHull

    hand = model.body(mount["mount"]["hand_body"]).id  # the hand's root body
    xmat = data.geom_xmat.reshape(-1, 3, 3)
    world_pts = []
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) != hand:
            continue
        gtype = model.geom_type[g]
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            local = np.asarray(model.mesh_vert[a : a + n], dtype=float)
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            sx, sy, sz = model.geom_size[g]
            local = np.array([[x * sx, y * sy, z * sz] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        else:
            raise RuntimeError(f"geom {g} of the hand's root body is neither a mesh nor a box ({int(gtype)})")
        world_pts.append(local @ xmat[g].T + data.geom_xpos[g])
    hull = np.concatenate(world_pts)
    plate = to_local(hull[ConvexHull(hull).vertices])

    cache = {
        "schema": "robot_console/pose_fk/v1",
        "joints": joints,
        "points": {"frame_body": "gripper", "hand_body": frame_body, "tips": tips.tolist(), "plate": plate.tolist(), "hand_mount": hand_mount.tolist()},
        "source": {mount["model"]: sha256(model_path), "mount.json": sha256(robot_dir / "mount.json")},
        "note": "points are in the wrist-roll body (gripper) frame; fingers straight for the tips; the plate is the convex hull of the hand's mounting plate",
    }
    OUTPUT.write_text(json.dumps(cache, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}: {len(joints)} joints, {len(tips)} tips, {len(plate)} hull points, {len(hand_mount)} mount point")
    return 0


if __name__ == "__main__":
    sys.exit(main())
