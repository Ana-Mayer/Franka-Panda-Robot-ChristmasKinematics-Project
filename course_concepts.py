"""
Course concepts, implemented by us (not by the toolbox) and used by the task:

  03  Forward kinematics with DH parameters ............ fk_dh()
  04  Forward kinematics with the Product of Exponentials  fk_poe(), screw axes, matrix exponential
  05  Velocity kinematics: the Jacobian ................ jacobian(), manipulability(), gripper speed
  06  Inverse kinematics: damped least squares ......... ik_dls() (used by shelf_turn / ik_moves)
  08  Motion planning: collision checking ............. table clearance of every joint along a plan
  09  Robot control: tracking error ................... report_tracking() after every move

self_check() compares our FK, PoE and Jacobian with the toolbox's at our taught poses,
so we know they are right before the robot moves.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# --------------------------------------------------------------- Panda data ---
# Modified DH parameters (Craig's convention) from Franka's documentation.
# Joint i: T_{i-1,i} = Rot_x(alpha_{i-1}) Trans_x(a_{i-1}) Rot_z(theta_i) Trans_z(d_i)
DH_A = [0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088]
DH_D = [0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0]
DH_ALPHA = [0.0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]
FLANGE_D = 0.107         # joint 7 to the flange [m]
TCP_D = 0.1034           # flange to the point between the fingertips [m]
HAND_ROT = -np.pi / 4    # the hand is mounted turned -45 deg about the flange's z

Q_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

TABLE_CLEARANCE = 0.0    # every joint and the gripper must stay above the table (z = 0, the robot's base)


# ---------------------------------------------------------- small helpers ---
def skew(w):
    """[w]: the 3x3 matrix with [w] @ v = w x v."""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rot_z(t):
    c, s = np.cos(t), np.sin(t)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def trans_z(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


# ------------------------------------------------- 03: FK with DH parameters ---
def dh_link(a, alpha, d, theta):
    """One modified-DH link: Rot_x(alpha) Trans_x(a) Rot_z(theta) Trans_z(d)."""
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca],
                     [0, 0, 0, 1]])


def fk_dh(q, all_frames=False):
    """
    Gripper pose (4x4) for joint angles q: multiply the 7 link transforms, then the
    flange and the hand. With all_frames=True, also return every joint's frame.
    """
    T = np.eye(4)
    frames = []
    for i in range(7):
        T = T @ dh_link(DH_A[i], DH_ALPHA[i], DH_D[i], q[i])
        frames.append(T)
    T = T @ trans_z(FLANGE_D) @ trans_z(TCP_D) @ rot_z(HAND_ROT)
    frames.append(T)
    return (T, frames) if all_frames else T


# ------------------------------- 04: FK with the Product of Exponentials ---
def _screw_axes_and_home():
    """
    Space-frame screw axes S_i = (w_i, v_i) and the home pose M, read off the robot
    at q = 0: w_i is joint i's rotation axis, p_i a point on it, v_i = -w_i x p_i.
    """
    _, frames = fk_dh(np.zeros(7), all_frames=True)
    S = []
    for F in frames[:7]:
        w = F[:3, 2]          # in modified DH, joint i turns about its own frame's z axis
        p = F[:3, 3]
        S.append(np.r_[w, -np.cross(w, p)])
    return np.array(S), frames[7]


SCREW_AXES, M_HOME = _screw_axes_and_home()


def exp_twist(S, theta):
    """
    e^([S] theta) for a revolute screw axis S = (w, v) with |w| = 1 (Rodrigues):
      R = I + sin(t)[w] + (1 - cos(t))[w]^2
      p = (I t + (1 - cos(t))[w] + (t - sin(t))[w]^2) v
    """
    w, v = S[:3], S[3:]
    W = skew(w)
    R = np.eye(3) + np.sin(theta) * W + (1 - np.cos(theta)) * W @ W
    G = np.eye(3) * theta + (1 - np.cos(theta)) * W + (theta - np.sin(theta)) * W @ W
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, G @ v
    return T


def fk_poe(q):
    """T(q) = e^[S1]q1 e^[S2]q2 ... e^[S7]q7 M."""
    T = np.eye(4)
    for S, theta in zip(SCREW_AXES, q):
        T = T @ exp_twist(S, theta)
    return T @ M_HOME


# ------------------------------------------- 05: velocity kinematics ---
def adjoint(T):
    """Ad_T: moves a twist (w, v) from one frame into another."""
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, :3] = skew(p) @ R
    Ad[3:, 3:] = R
    return Ad


def fk_and_jacobian(q):
    """
    Gripper pose T and the Jacobian J (6x7) with [v; w] = J q_dot, where v is the
    velocity of the point between the fingertips and w the angular velocity, both
    in the base frame.

    Space Jacobian (PoE): column i = Ad_{e^[S1]q1 ... e^[S_{i-1}]q_{i-1}} S_i.
    Its linear part is the velocity of the point at the base origin; the gripper
    point p moves with v = v_s + w x p.
    """
    Js = np.zeros((6, 7))
    T = np.eye(4)
    for i, (S, theta) in enumerate(zip(SCREW_AXES, q)):
        Js[:, i] = adjoint(T) @ S
        T = T @ exp_twist(S, theta)
    T = T @ M_HOME
    p = T[:3, 3]
    J = np.vstack([Js[3:] - skew(p) @ Js[:3], Js[:3]])   # [v; w] at the gripper point
    return T, J


def jacobian(q):
    return fk_and_jacobian(q)[1]


def manipulability(q):
    """Yoshikawa's measure sqrt(det(J J^T)): 0 at a singularity, larger = more dexterous."""
    J = jacobian(q)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


# ------------------------------- 06: inverse kinematics (damped least squares) ---
def pose_error(T_goal, T):
    """6-vector [position error; rotation error (axis * angle)] from T to T_goal, base frame."""
    e_p = T_goal[:3, 3] - T[:3, 3]
    e_w = Rotation.from_matrix(T_goal[:3, :3] @ T[:3, :3].T).as_rotvec()
    return np.r_[e_p, e_w]


def ik_dls(T_goal, q_seed, damping=1e-3, max_iter=100, tol_p=1e-6, tol_w=1e-5):
    """
    Numerical IK: start at q_seed and repeat
        e  = pose error
        dq = J^T (J J^T + lambda^2 I)^-1 e      (damped least squares)
        q  = q + dq, kept inside the joint limits
    until the error is tiny. The damping keeps steps small near singularities.
    Returns (q, success).
    """
    T_goal = np.asarray(T_goal.A if hasattr(T_goal, "A") else T_goal)
    q = np.array(q_seed, dtype=float)
    lam2 = damping**2 * np.eye(6)
    for _ in range(max_iter):
        T, J = fk_and_jacobian(q)
        e = pose_error(T_goal, T)
        if np.linalg.norm(e[:3]) < tol_p and np.linalg.norm(e[3:]) < tol_w:
            return q, True
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam2, e), Q_LOWER, Q_UPPER)
    return q, False


# ----------------------------------- 08: collision check (motion planning) ---
def lowest_point(q):
    """Height [m] of the lowest joint origin or the gripper point (the table is at z = 0)."""
    _, frames = fk_dh(q, all_frames=True)
    return min(F[2, 3] for F in frames[1:])   # frame 0 is joint 1, fixed on the base


# -------------------------------------------- analysing a planned trajectory ---
def analyze_trajectory(q_traj, dt, name, step=2):
    """
    Before a move runs: the gripper's top speed (v = J q_dot, velocity kinematics),
    the lowest manipulability (how close to a singularity) and the lowest point of
    the arm (collision check with the table). Raises if the arm would hit the table.
    """
    q_traj = np.asarray(q_traj, dtype=float)
    top_speed, worst_w, lowest = 0.0, np.inf, np.inf
    for k in range(0, len(q_traj) - 1, step):
        q_dot = (q_traj[k + 1] - q_traj[k]) / dt
        _, J = fk_and_jacobian(q_traj[k])
        top_speed = max(top_speed, np.linalg.norm((J @ q_dot)[:3]))
        worst_w = min(worst_w, float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0))))
        lowest = min(lowest, lowest_point(q_traj[k]))
    lowest = min(lowest, lowest_point(q_traj[-1]))
    print(f"    {name}: gripper top speed {top_speed:.3f} m/s (J q_dot), "
          f"lowest manipulability {worst_w:.3f}, lowest point of the arm {lowest:.3f} m")
    if lowest < TABLE_CLEARANCE:
        raise RuntimeError(f"{name}: the arm would go {lowest:.3f} m below the table")
    return top_speed, worst_w, lowest


# ------------------------------------------------- 09: control (tracking) ---
def report_tracking(robot, q_planned_end, name):
    """After a move: how far each joint ended from where we commanded it (the controller's error)."""
    q_now = np.asarray(robot.get_current_joint_positions(), dtype=float)
    err = np.abs(q_now - np.asarray(q_planned_end, dtype=float))
    print(f"    {name}: tracking error at the end {np.degrees(err.max()):.2f} deg (joint {err.argmax() + 1})")
    return err.max()


# --------------------------------------------------------------- self check ---
def self_check(panda, q_list):
    """Compare our FK (DH and PoE), Jacobian and IK with the toolbox at the given poses."""
    fk_err = poe_err = j_err = ik_err = 0.0
    for q in q_list:
        q = np.asarray(q, dtype=float)
        T_rtb = panda.fkine(q).A
        fk_err = max(fk_err, np.abs(fk_dh(q) - T_rtb).max())
        poe_err = max(poe_err, np.abs(fk_poe(q) - T_rtb).max())
        j_err = max(j_err, np.abs(jacobian(q) - panda.jacob0(q)).max())
        q_ik, ok = ik_dls(T_rtb, q + 0.05)              # start 0.05 rad off in every joint
        ik_err = max(ik_err, np.abs(fk_poe(q_ik) - T_rtb).max() if ok else np.inf)
    limits_ok = np.allclose(panda.qlim, [Q_LOWER, Q_UPPER])
    print(f"Course concepts self-check at {len(q_list)} taught poses (largest difference from the toolbox):")
    print(f"  FK with DH parameters {fk_err:.1e} | FK with PoE {poe_err:.1e} | "
          f"Jacobian {j_err:.1e} | our IK reaches the pose to {ik_err:.1e} | joint limits match: {limits_ok}")
    if max(fk_err, poe_err, j_err, ik_err) > 1e-4 or not limits_ok:
        raise RuntimeError("Our kinematics disagree with the toolbox; check course_concepts.py")
