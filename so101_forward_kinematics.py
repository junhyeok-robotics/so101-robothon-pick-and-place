"""
SO-101 (Forward Kinematics)

TheRobotStudio/SO-ARM100 공식 URDF(so101_new_calib.urdf)의
각 조인트 <origin xyz=... rpy=.../> 값을 그대로 사용해 유도했습니다.
(ECE4560 과제의 FK-info.png 대신 공식 URDF를 기하학적 근거로 사용)

각도는 모두 degree 단위로 입력합니다 (LeRobot의 use_degrees=True 규약과 통일).
좌표계/단위는 URDF 원본과 동일하게 meter입니다.

주의: 6번째 조인트(gripper, 집게 개폐)는 무시합니다.
    gripper_frame_link는 wrist_roll(조인트5) 이후 고정 오프셋으로만 결정되고
    집게 개폐 각도와는 무관하기 때문입니다. (ECE4560 6번 과제와 동일한 처리)
"""

import numpy as np


def Rx(thetadeg):
    thetarad = np.deg2rad(thetadeg)
    c, s = np.cos(thetarad), np.sin(thetarad)
    return np.array([[1, 0, 0],
                      [0, c, -s],
                      [0, s, c]])


def Ry(thetadeg):
    thetarad = np.deg2rad(thetadeg)
    c, s = np.cos(thetarad), np.sin(thetarad)
    return np.array([[c, 0, s],
                      [0, 1, 0],
                      [-s, 0, c]])


def Rz(thetadeg):
    thetarad = np.deg2rad(thetadeg)
    c, s = np.cos(thetarad), np.sin(thetarad)
    return np.array([[c, -s, 0],
                      [s, c, 0],
                      [0, 0, 1]])


def _pose(displacement, rotation):
    pose = np.eye(4)
    pose[0:3, 0:3] = rotation
    pose[0:3, 3] = displacement
    return pose


def get_gw1(theta1_deg):
    """world -> joint1 (shoulder_pan)"""
    displacement = (0.0388353, 0.0, 0.0624)
    rotation = Rz(180) @ Rx(180) @ Rz(theta1_deg)
    return _pose(displacement, rotation)


def get_g12(theta2_deg):
    """joint1 -> joint2 (shoulder_lift)"""
    displacement = (-0.0303992, -0.0182778, -0.0542)
    rotation = Ry(-90) @ Rx(-90) @ Rz(theta2_deg)
    return _pose(displacement, rotation)


def get_g23(theta3_deg):
    """joint2 -> joint3 (elbow_flex)"""
    displacement = (-0.11257, -0.028, 0.0)
    rotation = Rz(90) @ Rz(theta3_deg)
    return _pose(displacement, rotation)


def get_g34(theta4_deg):
    """joint3 -> joint4 (wrist_flex)"""
    displacement = (-0.1349, 0.0052, 0.0)
    rotation = Rz(-90) @ Rz(theta4_deg)
    return _pose(displacement, rotation)


def get_g45(theta5_deg):
    """joint4 -> joint5 (wrist_roll)"""
    displacement = (0.0, -0.0611, 0.0181)
    # URDF의 pitch 성분(0.0486795 rad)은 실측 보정값이라 그대로 반영합니다.
    rotation = Rz(180) @ Ry(np.degrees(0.0486795)) @ Rx(90) @ Rz(theta5_deg)
    return _pose(displacement, rotation)


def get_g5t():
    """joint5 -> tool(gripper_frame_link), 고정 오프셋"""
    displacement = (-0.0079, -0.000218121, -0.0981274)
    rotation = Ry(180)
    return _pose(displacement, rotation)


def get_forward_kinematics(position_dict):
    """
    position_dict: {'shoulder_pan':.., 'shoulder_lift':.., 'elbow_flex':..,
                     'wrist_flex':.., 'wrist_roll':..}  (단위: degree)
    반환: (position [x,y,z] in meters, rotation 3x3 matrix)
    """
    gw1 = get_gw1(position_dict['shoulder_pan'])
    g12 = get_g12(position_dict['shoulder_lift'])
    g23 = get_g23(position_dict['elbow_flex'])
    g34 = get_g34(position_dict['wrist_flex'])
    g45 = get_g45(position_dict['wrist_roll'])
    g5t = get_g5t()
    gwt = gw1 @ g12 @ g23 @ g34 @ g45 @ g5t
    position = gwt[0:3, 3]
    rotation = gwt[0:3, 0:3]
    return position, rotation
