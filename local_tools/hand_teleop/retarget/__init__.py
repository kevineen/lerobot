"""Stage 3: a metric HandPose3D -> joint targets for the SO-102 arm and the AmazingHand.

`frames` maps the human wrist to the robot's hand mount, relative to the pose captured when the
dead-man switch was pressed. `arm_ik` drives the arm there with the QP-IK of sim2rl, `hand_ik`
shapes the fingers, `units` converts between the model, the servo bus and lerobot, `retargeter`
chains them for teleop.py. The modules are imported as `retarget.<name>`: retargeter needs mujoco
and daqp (requirements-pi.txt), the others only numpy.
"""
