#!/usr/bin/env python3
"""Numeric IK helper used to pick a comfortable home pose for each arm.

Only a 6 DOF position + approach-direction problem: it is enough to find a
"hands in front of the chest" pose for smoke tests and screenshots. Real
grasp planning will use MoveIt2 later.
"""

import argparse
import math
import sys

import numpy as np

sys.path.insert(0, "tools")
from arm_fk import forward_kinematics, load_chain  # noqa: E402


def make_chain(urdf, side):
    return load_chain(urdf, "base_link", f"{side}_gripper_tcp")


def joint_dict(chain, side, q):
    names = [
        f"{side}_shoulder_pan_joint",
        f"{side}_shoulder_lift_joint",
        f"{side}_elbow_joint",
        f"{side}_wrist_1_joint",
        f"{side}_wrist_2_joint",
        f"{side}_wrist_3_joint",
    ]
    return dict(zip(names, q))


def pose_of(chain, side, q):
    return forward_kinematics(chain, joint_dict(chain, side, q))


def residual(chain, side, q, target, approach):
    pose = pose_of(chain, side, q)
    pos_err = pose[:3, 3] - target
    # grip approach axis is the tcp frame z axis.
    axis = pose[:3, 2]
    tip = pose[:3, 3] + 0.05 * axis
    arm_err = (tip - pose[:3, 3]) - 0.05 * approach
    return np.concatenate([pos_err, 2.0 * arm_err])


def solve(chain, side, target, approach, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(60):
        q = rng.uniform(-2.4, 2.4, 6)
        q[1] = rng.uniform(-2.0, 0.2)
        q[2] = rng.uniform(-0.2, 2.2)
        lam = 1e-2
        r = residual(chain, side, q, target, approach)
        cost = r @ r
        for _ in range(60):
            jac = np.zeros((6, 6))
            eps = 1e-6
            for i in range(6):
                dq = q.copy()
                dq[i] += eps
                jac[:, i] = (
                    residual(chain, side, dq, target, approach) - r
                ) / eps
            step = np.linalg.solve(jac.T @ jac + lam * np.eye(6), -jac.T @ r)
            q_new = q + step
            r_new = residual(chain, side, q_new, target, approach)
            cost_new = r_new @ r_new
            if cost_new < cost:
                q, r, cost = q_new, r_new, cost_new
                lam = max(lam * 0.5, 1e-6)
            else:
                lam = min(lam * 4.0, 1e6)
        if best is None or cost < best[0]:
            best = (cost, q)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--side", choices=["left", "right"], required=True)
    parser.add_argument("--target", nargs=3, type=float, required=True)
    parser.add_argument(
        "--approach", nargs=3, type=float, default=[0.0, 0.0, -1.0]
    )
    args = parser.parse_args()

    chain = make_chain(args.urdf, args.side)
    target = np.array(args.target)
    approach = np.array(args.approach, dtype=float)
    approach /= np.linalg.norm(approach)

    cost, q = solve(chain, args.side, target, approach)
    pose = pose_of(chain, args.side, q)
    print(f"cost={cost:.6f}")
    print("joints=" + ", ".join(f"{v: .4f}" for v in q))
    print(
        "tcp=[{:.4f}, {:.4f}, {:.4f}]".format(*pose[:3, 3])
    )
    print("approach=" + " ".join(f"{v: .3f}" for v in pose[:3, 2]))


if __name__ == "__main__":
    main()