"""SO-101 팔 모델과 실물 입출력. 외부 좌표는 경기장 mm, 관절각은 deg."""
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import config as C
import so101_ik_geometric as geom
from so101_forward_kinematics import get_forward_kinematics

JOINTS = tuple(geom.JOINT_NAMES)
PAN_X = 1000 * geom.PAN_AXIS_X
SH_R, SH_Z = (v * 1000 for v in geom.SHOULDER)
L1, L2 = 1000 * geom.L1, 1000 * geom.L2
WRIST_R0 = SH_R + 1000 * (geom.UPPER_ARM[0] + geom.FOREARM[0])
WRIST_Z0 = SH_Z + 1000 * (geom.UPPER_ARM[1] + geom.FOREARM[1])


class Unreachable(ValueError):
    """명령을 보내기 전에 발견한 기구학/간섭 제한."""


def fk_board(q):
    p, rot = get_forward_kinematics(dict(zip(JOINTS, q)))
    x, y, z = p * 1000 + rot @ C.TCP_LOCAL_MM
    # Z_TRIM_MM: 실측 높이 보정 (코드가 생각하는 높이 + Z_TRIM = 실제 높이)
    return np.array([-y, x - PAN_X, z - C.BOARD_TOP_Z_MM + getattr(C, "Z_TRIM_MM", 0.0)])


@lru_cache(maxsize=2048)
def tool_offset(pitch, roll, tcp):
    # 기존 URDF 체인의 실제 roll 축 기울기와 편심을 포함한다.
    p, rot = get_forward_kinematics(dict(zip(JOINTS, (0, 0, 0, pitch, roll))))
    x, y, z = p * 1000 + rot @ tcp
    return x - PAN_X - WRIST_R0, y, z - WRIST_Z0


def calibration_limits(cal):
    spans = []
    for j in JOINTS:
        entry = cal[j]
        if isinstance(entry, dict):
            lo, hi = entry["range_min"], entry["range_max"]
        else:
            lo, hi = entry.range_min, entry.range_max
        if not 0 <= lo < hi <= 4095:
            raise ValueError(f"{j} 모터 캘리브레이션 범위 오류")
        spans.append((hi - lo) * 180.0 / 4095)
    return np.array(spans)


class Model:
    def __init__(self, mission, motor_spans=None):
        self.pitch = C.TOOL_PITCH_DEG[mission]
        if not 0 < self.pitch <= 90 or (mission == "B" and self.pitch != 90):
            raise ValueError("TOOL_PITCH_DEG 범위: A는 0도 초과 90도 이하, B는 수직 파지 90도")
        offsets = json.loads(Path(__file__).with_name("offsets.json").read_text(encoding="utf-8"))
        self.offsets = np.array([offsets[j] for j in JOINTS], float)
        self.lo, self.hi = np.array([geom.JOINT_LIMITS_DEG[j] for j in JOINTS]).T.copy()
        self.calibration_path = None
        if motor_spans is None:
            try:
                from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
            except ImportError:
                pass
            else:
                for family in ("so_follower", "so101_follower"):
                    p = Path(HF_LEROBOT_CALIBRATION) / "robots" / family / (C.ROBOT_ID + ".json")
                    if p.is_file():
                        motor_spans = calibration_limits(json.loads(p.read_text(encoding="utf-8")))
                        self.calibration_path = p
                        break
        if motor_spans is not None:
            self.lo = np.maximum(self.lo, -motor_spans - self.offsets)
            self.hi = np.minimum(self.hi, motor_spans - self.offsets)
        self.lo += C.ARM_MARGIN_DEG
        self.hi -= C.ARM_MARGIN_DEG

    def validate(self, q):
        bad = np.flatnonzero(~(np.isfinite(q) & (q >= self.lo) & (q <= self.hi)))
        if len(bad):
            i = bad[0]
            raise Unreachable(f"{JOINTS[i]} {q[i]:.1f}° (허용 {self.lo[i]:.1f}~{self.hi[i]:.1f}°)")

    def solve(self, x, y, z, roll):
        """회전축 기준 경기장 명령 좌표 → 팔꿈치 위 해. 공구 pitch와 roll을 모두 고정."""
        r = math.hypot(x, y)
        if not all(map(math.isfinite, (r, z, roll))) or r < C.MIN_RADIUS_MM or z < 5:
            raise Unreachable(f"반경/높이 제한 r={r:.1f}, z={z:.1f} mm")
        dx, lateral, dz = tool_offset(self.pitch, roll, tuple(C.TCP_LOCAL_MM))
        if abs(lateral) >= r:
            raise Unreachable("말단 편심보다 작은 반경")
        planar = math.sqrt(r*r - lateral*lateral)
        # 경기장(+오른쪽,+기둥) → 모델(+앞,+왼쪽). 모델 pan 양의 방향은 시계방향.
        pan = math.degrees(math.atan2(lateral, planar) - math.atan2(-x, y))
        dr, dh = planar - dx - SH_R, z + C.BOARD_TOP_Z_MM - getattr(C, "Z_TRIM_MM", 0.0) - dz - SH_Z
        d = math.hypot(dr, dh)
        if not abs(L1-L2) < d < L1+L2:
            raise Unreachable(f"팔 길이 밖 r={r:.1f}, z={z:.1f} mm")
        alpha = math.acos(max(-1., min(1., (L1*L1 + d*d - L2*L2)/(2*L1*d))))
        elev1 = math.atan2(dh, dr) + alpha
        elev2 = math.atan2(dh - L1*math.sin(elev1), dr - L1*math.cos(elev1))
        lift = geom.BETA1 - math.degrees(elev1)
        elbow = geom.BETA2 - math.degrees(elev2) - lift
        q = np.array([pan, lift, elbow, self.pitch-lift-elbow, roll])
        self.validate(q)
        return q


class Arm:
    """LeRobot 0.4.4. 실물 연결은 실전/로봇 보정에서만 수행한다."""
    def __init__(self, mission, abort):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        self.abort = abort
        self.robot = SO101Follower(SO101FollowerConfig(port=C.ROBOT_PORT, id=C.ROBOT_ID,
                                    use_degrees=True, disable_torque_on_disconnect=False))
        bus = self.robot.bus
        try:
            bus.connect()
            if not self.robot.is_calibrated:
                raise RuntimeError(f"모터와 {C.ROBOT_ID}의 LeRobot 캘리브레이션 불일치")
            self.model = Model(mission, calibration_limits(bus.calibration))
            # LeRobot의 토크 재활성화 전에 현재 엔코더 값을 목표로 고정한다.
            self.hold()
            self.robot.configure()
            for motor in bus.motors:
                bus.write("Goal_Velocity", motor, 1500, normalize=False, num_retry=3)
        except BaseException:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
            raise

    def hold(self):
        bus = self.robot.bus
        now = bus.sync_read("Present_Position", normalize=False)
        bus.sync_write("Goal_Position", now, normalize=False)

    def read(self):
        obs = self.robot.get_observation()
        return (np.array([obs[j+".pos"] for j in JOINTS]) - self.model.offsets,
                float(obs["gripper.pos"]))

    def send(self, q, grip):
        cmd = {j+".pos": float(v) for j, v in zip(JOINTS, q + self.model.offsets)}
        if grip is not None:
            cmd["gripper.pos"] = float(grip)
        self.robot.send_action(cmd)

    def segment(self, samples, grip, duration, vmax=None):
        q0, g0 = self.read()
        # 11/27: 손목 회전(wrist_roll)은 쥘 때 블록에 밀려 몇 도 어긋나도 위치에는 거의 영향 없음 → 따로 넉넉한 허용 오차
        tol = np.full(len(JOINTS), C.ARRIVAL_TOL_DEG)
        tol[JOINTS.index("wrist_roll")] = getattr(C, "ARRIVAL_TOL_ROLL_DEG", C.ARRIVAL_TOL_DEG)
        start_tol = np.maximum(tol, getattr(C, "ARRIVAL_SOFT_TOL_DEG", 0.0) or 0.0)   # 11/28 16:45: 앞 구간을 조금 못 미친 채 넘겼으면 다음 시작점도 그만큼 허용
        if np.any(np.abs(q0 - samples[0]) > start_tol + 0.5):
            err = q0 - samples[0]
            raise RuntimeError("실제 관절과 계획 시작점 불일치: " + ", ".join(
                f"{j} {e:+.1f}°" for j, e, t in zip(JOINTS, err, start_tol) if abs(e) > t + 0.5))
        if grip is not None and not 0 <= grip <= 100:
            raise ValueError("그리퍼 값 범위는 0~100")
        # 각 짧은 구간의 가장 큰 축 변위를 이용해 시간 분배. 매 tick에 중단 확인.
        distances = np.max(np.abs(np.diff(samples, axis=0)), axis=1)
        ticks = np.r_[0., np.cumsum(np.maximum(distances, 1e-6))]
        duration = max(duration, 1.5*ticks[-1]/(vmax or C.MAX_JOINT_DEG_S))   # 11/28 16:20: 빈손 구간은 vmax 로 더 빠르게
        end = time.monotonic() + duration
        while not self.abort.is_set():
            a = min(1., max(0., 1. - (end - time.monotonic()) / duration))
            s = a*a*(3-2*a)
            u = s*ticks[-1]
            i = min(len(ticks)-2, np.searchsorted(ticks, u, side="right")-1)
            f = (u-ticks[i])/(ticks[i+1]-ticks[i])
            self.send(samples[i]*(1-f) + samples[i+1]*f, None if grip is None else g0+(grip-g0)*s)
            if a == 1.:
                break
            self.abort.wait(1/C.CONTROL_HZ)
        last_cmd = getattr(self, "_last_grip_cmd", None)
        if (grip is not None and (last_cmd is None or grip < last_cmd - 1.0)
                and grip <= C.GRIP_CLOSE + 1.0):          # 11/27: 블록을 쥘 때만 기다림 (빈 손 닫고 이동할 때는 안 기다림)
            # 새로 닫는 명령: 턱이 블록에 막혀 멈출 때까지 기다린 뒤, 힘이 차오르도록 잠깐 더 유지 (11/27 추가)
            t_end = time.monotonic() + getattr(C, "GRIP_SETTLE_MAX_S", 0.8)
            prev, still = self.read()[1], 0
            while not self.abort.is_set() and time.monotonic() < t_end and still < 3:
                self.abort.wait(0.05)
                g = self.read()[1]
                still = still + 1 if abs(g - prev) < 0.5 else 0
                prev = g
            self.abort.wait(getattr(C, "GRIP_HOLD_S", 0.3))
        if grip is not None:
            self._last_grip_cmd = grip
        settle = time.monotonic() + C.SETTLE_TIMEOUT_S
        while not self.abort.is_set():
            q, actual_grip = self.read()
            opened = grip is None or grip <= g0 or actual_grip >= grip-4.
            if opened and np.all(np.abs(q-samples[-1]) <= tol):
                return
            if time.monotonic() >= settle:
                err = q - samples[-1]
                detail = ", ".join(f"{j} {e:+.1f}°" for j, e, t in zip(JOINTS, err, tol) if abs(e) > t)
                # 11/28 16:45: 관절 한계 근처에서 모터가 몇 도 못 미치는 일(elbow +3.1° > 3.0°)로 경기 전체가 멈췄음
                #   → 조금 넘은 것(ARRIVAL_SOFT_TOL_DEG 이하)은 경고만 하고 계속. 턱이 안 열린 경우는 그대로 오류.
                soft = getattr(C, "ARRIVAL_SOFT_TOL_DEG", None)
                if opened and soft and np.all(np.abs(err) <= np.maximum(tol, soft)):
                    print(f"[arm] 경고: 목표 자세에 조금 못 미침 ({detail}) — 계속 진행", flush=True)
                    return
                if not opened:
                    detail += f"{', ' if detail else ''}gripper {actual_grip:.0f} (목표 {grip:.0f})"
                raise RuntimeError(f"명령 자세에 도달하지 못함 (엔코더 오차: {detail or '작음'}, 허용 {C.ARRIVAL_TOL_DEG}°)")
            self.abort.wait(1/C.CONTROL_HZ)
        self.hold()
        raise InterruptedError("동작 중단")

    def close(self):
        # 종료 판정 중 자동 복귀/토크 해제로 탑을 쓰러뜨리지 않도록 제자리 유지.
        try:
            self.hold()
        finally:
            self.robot.bus.disconnect(disable_torque=False)
