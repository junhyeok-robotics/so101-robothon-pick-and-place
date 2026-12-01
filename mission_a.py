"""미션 A: 탑 쌓기

실행:  python mission_a.py RBG          (색 순서 R→B→G, 1~3층 순서를 3번 반복)
       python mission_a.py              (실행 후 터미널에서 순서 입력)
       python mission_a.py RBG --fake   (로봇 없이: 카메라만 진짜)
       python mission_a.py RBG --sim    (카메라·로봇 모두 가상 — 노트북만으로 흐름 시험)

조작:  Space 시작 / q 끝내기.  시작 전에 r, g, b 키 3번으로 순서를 고칠 수도 있다.
"""
import os
import sys

# 폴더 구조: real/ (미션·config) · real/common/ (내부 모듈) · real/tools/ (도구)
_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "common")]

import argparse
import math

import cv2

import config as C
import grasp
import vision
from motion import Unreachable
from app_common import App


def parse_order(s):
    s = (s or "").strip().upper()
    if len(s) == 3 and sorted(s) == ["B", "G", "R"]:
        return list(s)
    return None


class MissionA(App):
    mission = "A"

    def __init__(self, args, order):
        super().__init__(args)
        self.order3 = order
        self.key_buf = ""
        self.placed = []                 # 현재 탑에 쌓인 색
        self.tower_xy = C.TOWER_XY
        self.top_xy = C.TOWER_XY
        self.keep_out = []          # 남겨 둔 옛 탑 (x, y, 반경, 높이) — 건드리지 않음
        self.mode = "normal"             # normal / rebuild
        self.cap = 9                     # 목표 층수 (무너진 뒤엔 이전 성공 층수)
        self.tries = {}
        self.repose_cands = []           # 11/27: 각도 때문에 건너뛴 '필요한 색' 블록 (다시 놓기 후보)
        self.repose_count = {}           # 층 → 다시 놓기 횟수
        self.relocate_cands = []         # 11/27: 이 층 피치로는 경로가 없는 '필요한 색' 블록 (옮겨 놓기 후보)
        # 11/27: 피치별 '놓기 위치 오차' (탑 기준 바깥쪽 r, 반시계 접선 t, mm) — 명령보다 실제가 이만큼 어긋나 놓임 → 미리 빼서 명령
        self.place_bias = {float(k): tuple(v) for k, v in getattr(C, "PLACE_BIAS_BY_PITCH_A", {}).items()}
        self.tops = []                   # 층별 실측 꼭대기 (x, y) — 무너졌을 때 이어 쌓기용
        self.last_k_est = None
        self.empty_scans = 0             # 11/27: 집을 블록이 없어 연속으로 다시 찍은 횟수
        self.allow_collide = False

    # ------------------------------------------------------------------ 화면
    def target_color(self, layer_idx):
        return self.order3[layer_idx % 3]

    def draw_header(self, f):
        seq = " ".join(self.target_color(i) for i in range(9))
        n = len(self.placed)
        txt = f"order {seq} | layers {n}/{self.cap}" + (" | REBUILD" if self.mode == "rebuild" else "")
        cv2.putText(f, txt, (430, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for i in range(9):          # 층별 색 칸
            x = 430 + i * 26
            col = C.COLOR_BGR[self.target_color(i)]
            cv2.rectangle(f, (x, 48), (x + 20, 60), col, -1 if i < n else 1)
        if self.phase == "DONE":
            H, W = f.shape[:2]
            cv2.putText(f, "DONE - press q and request stop", (W // 2 - 300, H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)

    def on_key(self, k):
        if self.phase != "READY":
            return
        c = chr(k).upper() if 0 < k < 128 else ""
        if c in "RGB":
            self.key_buf = (self.key_buf + c)[-3:]
            o = parse_order(self.key_buf)
            if o:
                self.order3 = o
                self.log(f"색 순서 변경: {''.join(o)}")
                self.key_buf = ""

    # ------------------------------------------------------------------ 보조
    @staticmethod
    def _same_block(a, b):
        """11/28 18:55: 같은 블록인지 (위치·색). 구역 밖까지 다시 찾을 때 같은 블록이 새 객체로 또 후보에 들어가
        '각도 맞춰도 안 닿음' 판정 뒤 같은 블록을 또 다시 놓기 했음 (경기장 18:40 3층)."""
        return a is b or (a.color == b.color and math.hypot(a.x - b.x, a.y - b.y) < 10.0)

    def key_of(self, b):
        return (round(b.x / 10), round(b.y / 10), b.color)

    def tower_roll(self, xy=None):
        """탑에 놓을 때 손목 각도: 블록 면을 TOWER_YAW에 맞춤 (손목 회전 지원 시)."""
        if not C.WRIST_ROLL_SUPPORTED or C.TOOL_PITCH_DEG["A"] != 90:
            return 0.0
        base = grasp.default_axis(*(xy or self.top_xy))
        best = None
        for ax in (C.TOWER_YAW, C.TOWER_YAW + 90):
            r = (ax - base + 90) % 180 - 90
            if best is None or abs(r) < abs(best):
                best = r
        return best

    def place_target(self):
        tx, ty = self.top_xy
        # 렌즈 중심을 못 맞춘 캘리브레이션(기둥 점 없음)이면 높은 층 꼭대기 측정이 한쪽으로 치우칠 수 있다
        # → 측정값을 그대로 따라가지 말고 원래 중심에서 최대 TOWER_FOLLOW_MAX_MM 까지만 따라감
        info = getattr(self.model, "info", {}) or {}
        if not info.get("center_fitted", False) and info.get("from_intrinsics") is not True:
            ddx, ddy = tx - self.tower_xy[0], ty - self.tower_xy[1]
            dd = math.hypot(ddx, ddy)
            if dd > C.TOWER_FOLLOW_MAX_MM:
                tx = self.tower_xy[0] + ddx / dd * C.TOWER_FOLLOW_MAX_MM
                ty = self.tower_xy[1] + ddy / dd * C.TOWER_FOLLOW_MAX_MM
        dx, dy = self.tower_xy[0] - tx, self.tower_xy[1] - ty
        d = math.hypot(dx, dy)
        if d > C.TOWER_PULL_MM:
            dx, dy = dx / d * C.TOWER_PULL_MM, dy / d * C.TOWER_PULL_MM
        return tx + dx, ty + dy

    @staticmethod
    def _route_note(plan):
        """11/27: 가운데 사진 자세에서 바로 못 가고 대기 자세를 거친 경우만 표시."""
        d = getattr(plan, "direct", None)
        if not d:
            return ""
        parts = []
        if d[0] is not True:
            parts.append("갈 때 대기 자세 거침")
        if d[1] is False:
            parts.append("올 때 대기 자세 거침")
        elif d[1] is not True:
            parts.append(f"올 때 옆으로 비켜 접음({d[1]})")
        return f" · {' / '.join(parts)}" if parts else ""

    @staticmethod
    def place_clear(pitch):
        """11/27 23:50: 아래 블록 윗면에서 몇 mm 위에서 놓을지 — 기울인 그리퍼로 누르면 옆으로 밀림 (필라멘트 판은 미끄러움).
        표에 없는 피치는 가장 가까운 값."""
        table = getattr(C, "PLACE_CLEARANCE_BY_PITCH", None)
        if not table:
            return C.PLACE_CLEARANCE
        return float(table[min(table, key=lambda p: abs(p - float(pitch)))])

    def layer_pitches(self, layer):
        """11/27 21:45: 이 층에서 시도할 피치들 (기본 + 대체). 7층 40°는 탑이 안쪽(r<150)으로 밀리면 안 닿음 → 35°."""
        alts = getattr(C, "PITCH_ALTS_BY_LAYER_A", {}).get(layer, ())
        return [self.layer_pitch(layer)] + [float(a) for a in alts]

    def _tell_towers(self, layers):
        """11/27: 사이클 밖 관절 이동(사진 자세↔대기 자세)도 탑을 피하도록 지금 탑을 로봇에 알려 줌."""
        tw = [(self.top_xy[0], self.top_xy[1], C.BLOCK/math.sqrt(2), layers*C.BLOCK)] if layers else []
        self.robot.known_towers = tw + list(self.keep_out)

    def layer_pitch(self, layer):
        """11/27: 층별 공구 피치 (config PITCH_BY_LAYER_A). 표에 없는 층은 가장 높은 층의 값."""
        table = getattr(C, "PITCH_BY_LAYER_A", None)
        if not table:
            return C.TOOL_PITCH_DEG["A"]
        return float(table.get(layer, table[max(table)]))

    def _rt_axes(self):
        a = math.atan2(self.tower_xy[1], self.tower_xy[0])
        return (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))

    @staticmethod
    def bias_key(pitch, n=0):
        """11/28 15:45: 피치 90°는 1층(판 위)과 2층 이상(블록 위)의 놓기 오차가 다름 (판 위 실측: 1층 ±1.6, 2층 +2.7~+5.7 mm 바깥)
        → 2층 이상은 키 91 로 따로 학습."""
        return 91.0 if abs(float(pitch) - 90.0) < 0.5 and n >= 1 else float(pitch)

    def bias_for(self, pitch, n=0):
        """이 피치에서 예상되는 놓기 오차 (r, t). 표에 없으면 가장 가까운 피치 값."""
        k = self.bias_key(pitch, n)
        if k in self.place_bias:
            return self.place_bias[k]
        if not self.place_bias:
            return 0.0, 0.0
        key = min(self.place_bias, key=lambda p: abs(p - pitch))
        return self.place_bias[key]

    def learn_bias(self, pitch, cmd, landed):
        """놓은 뒤 실측 위치로 피치별 오차를 갱신 (절반씩 반영)."""
        (rx, ry), (tx, ty) = self._rt_axes()
        ex, ey = landed[0] - cmd[0], landed[1] - cmd[1]
        er, et = ex*rx + ey*ry, ex*tx + ey*ty
        if math.hypot(er, et) > 20:        # 너무 크면 측정 이상으로 보고 무시
            return
        a = getattr(C, "PLACE_BIAS_LEARN", 0.3)
        lim = getattr(C, "PLACE_BIAS_MAX_MM", 10.0)
        br, bt = self.place_bias.get(pitch, self.bias_for(pitch))
        nr, nt = br + a*(er - br), bt + a*(et - bt)
        m = math.hypot(nr, nt)
        if m > lim:
            nr, nt = nr*lim/m, nt*lim/m
        self.place_bias[pitch] = (nr, nt)
        self.log(f"  놓기 오차 학습 (피치 {'90° 2층↑' if pitch == 91.0 else f'{pitch:.0f}°'}): 이번 바깥 {er:+.1f} 옆 {et:+.1f} mm → 보정값 {self.place_bias[pitch][0]:+.1f}/{self.place_bias[pitch][1]:+.1f}")

    def repose(self, b, blocks):
        """11/27: 다시 놓기 — 수직으로 집어(손목을 블록 면에 맞춰 돌림) 같은 자리에 손목 0°로 내려놓는다.
        그러면 블록 면이 그 자리의 '손목 0° 손가락 방향'과 나란해져 경사 파지로 집을 수 있다."""
        R = self.robot
        n = len(self.placed)
        self.repose_count[n] = self.repose_count.get(n, 0) + 1   # 실패(경로 없음)도 횟수에 넣어 무한 재시도 방지
        R.set_pitch(90.0)
        g = grasp.choose_grasp(b, blocks, "A")
        if g is None:
            self.log(f"  다시 놓기 불가: {b.color} ({b.x:.0f},{b.y:.0f}) 손가락 자리 없음")
            return False
        obstacles = list(self.keep_out)
        if n:
            obstacles.append((*self.top_xy, C.BLOCK/math.sqrt(2), n*C.BLOCK))
        try:
            plan = R.make_cycle(b.x, b.y, g.roll, b.x, b.y, C.PICK_Z + 1.0, 0.0, obstacles, None, mis=g.mis, grip_v=g.grip_v, jaw_c=g.jaw_c)
        except Unreachable as exc:
            self.log(f"  다시 놓기 경로 불가: {b.color} ({b.x:.0f},{b.y:.0f}) — {exc}")
            return False
        self.log(f"  다시 놓기: {b.color} ({b.x:.0f},{b.y:.0f}) 각도 {b.yaw:.0f}° → 수직으로 집어 손목 {g.roll:+.0f}° 돌린 뒤 제자리에 면 맞춰 놓기")
        self.set_status(f"layer {n + 1}: re-pose {b.color}")
        chain = bool(getattr(C, "CHAIN_AFTER_ADJUST", False))
        ok, why = R.execute_cycle(plan, stay=chain)
        if ok and chain:
            self._chain = (b, b.x, b.y)
        if not ok:
            self.log(f"  다시 놓기 실패: {why}")
        return ok

    def _pitch_probe(self, pitch, fn):
        """팔을 움직이지 않고 계산 기준 피치만 잠깐 바꿔 fn() 실행 (경로 시험용)."""
        R = self.robot
        m = R.planner.model
        old = m.pitch, C.TOOL_PITCH_DEG["A"]
        m.pitch, C.TOOL_PITCH_DEG["A"] = float(pitch), float(pitch)
        try:
            return fn()
        finally:
            m.pitch, C.TOOL_PITCH_DEG["A"] = old

    def relocate_spots(self, b, blocks, pitch, scale=1.0):
        """b를 옮겨 놓을 자리: 구역 1 안, 다른 블록·탑과 떨어지고, 이 층 피치로 탑까지 경로가 있는 곳.
        같은 방위각에서 바깥쪽부터 → 좌우로 조금씩."""
        import arena
        r0 = math.hypot(b.x, b.y)
        th0 = math.degrees(math.atan2(b.y, b.x))
        others = [o for o in blocks if o is not b]
        gap = getattr(C, "RELOCATE_CLEAR_MM", 45.0)
        # 11/28 17:10: 10 mm 간격·최대 220 → 8층(피치 30°)은 닿는 띠가 205~225 mm 뿐이라 못 찾았음 → 5 mm 간격, 판 경계(R_OUT-블록)까지
        radii = sorted((r for r in range(int(C.R_IN + 20), int(C.R_OUT - C.BLOCK) + 1, 5) if abs(r - r0) >= 15),
                       key=lambda r: abs(r - r0))
        # 11/29 16:55: 피치별로 탑까지 닿는 반지름 띠가 정해져 있음 (8층 피치 30°: 195~225 mm) → 그 띠 안만, 방향은 넓게(±90°).
        #   예전엔 띠 밖 반지름부터 하나하나 경로 계산하다 41 s 걸리거나 시간 초과로 못 찾음
        band = None
        for pk, bd in sorted(getattr(C, "RELOCATE_BAND_BY_PITCH", {}).items()):
            if pitch <= pk + 0.5:
                band = bd
                break
        if band:
            mr = getattr(C, "RELOCATE_MARGIN_R_MM", 8.0) * scale
            radii = [r for r in radii if band[0] + mr <= r <= band[1] - mr] or [r for r in radii if band[0] <= r <= band[1]]
        spots = sorted(((r, dth) for r in radii for dth in range(-90, 91, 8)),
                       key=lambda rd: abs(rd[0] - r0) + 1.5*abs(rd[1]))   # 가까운 자리부터
        import time as _t
        for r, dth in spots:
            if _t.monotonic() > getattr(self, "_reloc_deadline", float("inf")):
                return                          # 11/29 16:38: 계산 시간 제한 (빈자리 못 찾을 때 45 s 동안 멈춰 있었음)
            a = math.radians(th0 + dth)
            sx, sy = r*math.cos(a), r*math.sin(a)
            if not bool(arena.zone_a_pick(sx, sy, margin=C.BLOCK)):
                continue
            if any(math.hypot(o.x - sx, o.y - sy) < gap for o in others):
                continue
            if any(math.hypot(k[0] - sx, k[1] - sy) < gap + 20 for k in [self.top_xy] + [k[:2] for k in self.keep_out]):
                continue
            if self.spot_reachable(b, blocks, pitch, sx, sy, getattr(C, "RELOCATE_MARGIN_MM", 8.0) * scale,
                                   margin_r=getattr(C, "RELOCATE_MARGIN_R_MM", 8.0) * scale):
                yield sx, sy

    def spot_reachable(self, b, blocks, pitch, sx, sy, margin=0.0, margin_r=None):
        """b가 (sx,sy)에 면 맞춰(손목 0°) 놓여 있다면 이 피치로 집어 탑에 놓는 경로가 있는가.
        margin>0 이면 그 주변(반지름·옆 방향 ±margin)에서도 모두 경로가 있어야 True."""
        import copy
        R = self.robot
        n = len(self.placed)
        others = [o for o in blocks if o is not b]
        obstacles = list(self.keep_out)
        if n:
            obstacles.append((*self.top_xy, C.BLOCK/math.sqrt(2), n*C.BLOCK))
        dx0, dy0 = self.place_target()
        br, bt = self.bias_for(pitch, n)               # choose_block 과 같은 (놓기 오차를 뺀) 명령 위치로 시험
        (rx, ry), (tx_, ty_) = self._rt_axes()
        dx_, dy_ = dx0 - (br*rx + bt*tx_), dy0 - (br*ry + bt*ty_)
        z = C.BLOCK*(n+0.5) + self.place_clear(pitch) + C.SAG_Z_MM.get(n+1, 0.)

        def test(px_, py_):
            fb = copy.copy(b)
            fb.x, fb.y, fb.yaw = px_, py_, grasp.default_axis(px_, py_)
            g = grasp.choose_grasp(fb, others, "A")
            if g is None or g.risky:
                return None
            return R.make_cycle(px_, py_, g.roll, dx_, dy_, z, self.tower_roll((dx_, dy_)),
                                obstacles, (n+1)*C.BLOCK, mis=g.mis, grip_v=g.grip_v, jaw_c=g.jaw_c)
        r = max(math.hypot(sx, sy), 1.0)
        ux, uy = sx / r, sy / r
        probes = [(sx, sy)]
        if margin > 0:
            # 11/27 22:05: 반지름 방향 오차가 더 큼 (7층 옮겨 놓기: 목표 220 → 실제 209, 11 mm) → 반지름 ±margin_r, 옆 ±margin
            mr = max(margin, getattr(C, "RELOCATE_MARGIN_R_MM", margin)) if margin_r is None else margin_r
            probes += [(sx + du*ux - dv*uy, sy + du*uy + dv*ux)
                       for du, dv in ((mr, 0), (-mr, 0), (0, margin), (0, -margin))]
        try:
            return all(self._pitch_probe(pitch, lambda p=p: test(*p)) is not None for p in probes)
        except Unreachable:
            return False

    def relocate(self, b, blocks, allow_collide=False):
        """11/27: 옮겨 놓기 — 이 층 피치로 닿지 않는 블록을 수직으로 집어, 닿는 자리에 손목 0°로 내려놓는다.
        11/28: allow_collide — 같은 색 두 개가 붙어 손가락 자리가 없을 때 옆 블록을 살짝 건드려도 되는 방향으로 집어 떼어 놓음."""
        R = self.robot
        n = len(self.placed)
        # 11/28 17:10: 같은 블록·같은 층에서 이미 '빈자리 없음'이면 다시 계산하지 않음 (같은 실패를 4번 반복해 25 s 낭비)
        fk = (self.key_of(b), n)
        if fk in getattr(self, "_reloc_failed", set()):
            return False
        pitches = self.layer_pitches(n + 1)
        pitch = pitches[0]
        R.set_pitch(90.0)
        g = grasp.choose_grasp(b, blocks, "A", allow_collide=allow_collide)
        if g is None:
            self.log(f"  옮겨 놓기 불가: {b.color} ({b.x:.0f},{b.y:.0f}) 손가락 자리 없음")
            return False
        if getattr(g, "collide", False):
            self.log(f"  {b.color} ({b.x:.0f},{b.y:.0f}): 옆 블록에 붙어 있음 → 살짝 건드리는 방향으로 집어 떼어 놓기")
        obstacles = list(self.keep_out)
        if n:
            obstacles.append((*self.top_xy, C.BLOCK/math.sqrt(2), n*C.BLOCK))
        plan, spot, last, tried = None, None, None, 0
        import time as _t
        # 11/29 16:38: 8층에서 빈자리를 못 찾는 동안 계산만 45 s (팔 정지, 3분 끝남) → 계산 시간 상한
        self._reloc_deadline = _t.monotonic() + min(getattr(C, "RELOCATE_SEARCH_MAX_S", 4.0),
                                                    max(0.5, self.remaining() - getattr(C, "REPOSE_SEC", 10.5) - C.CYCLE_SEC))
        # 11/29 12:00: 오차 여유(±6 mm)로 빈자리가 없으면 여유를 줄여 한 번 더 (8층은 닿는 띠가 ~20 mm 라 ±6 이면 못 찾음 — 46 s 남기고 멈춤)
        for scale in getattr(C, "RELOCATE_MARGIN_SCALES", (1.0,)):
            for pitch in pitches:                               # 11/27: 기본 피치로 닿는 자리가 없으면 대체 피치로 닿는 자리
                for sp in self.relocate_spots(b, blocks, pitch, scale):   # 가까운 자리부터, 옮기는 경로까지 나오는 첫 자리
                    tried += 1
                    try:
                        plan = R.make_cycle(b.x, b.y, g.roll, sp[0], sp[1], C.PICK_Z + 1.0, 0.0, obstacles, None, mis=g.mis, grip_v=g.grip_v, jaw_c=g.jaw_c)
                        spot = sp
                        break
                    except Unreachable as exc:
                        last = exc
                    if tried >= getattr(C, "RELOCATE_MAX_SPOTS", 12):
                        break
                if plan is not None or tried >= getattr(C, "RELOCATE_MAX_SPOTS", 12):
                    break
            if plan is not None or tried:
                if plan is not None and scale < 1.0:
                    self.log(f"  (오차 여유를 {scale:.0%}로 줄여 찾은 자리)")
                break
        timed_out = _t.monotonic() > self._reloc_deadline
        self._reloc_deadline = float("inf")
        if plan is None:
            why = f"옮기는 경로 없음 ({last})" if tried else f"피치 {pitch:.0f}°로 닿는 빈자리 없음" + (" (계산 시간 초과)" if timed_out else "")
            self.log(f"  옮겨 놓기 불가: {b.color} ({b.x:.0f},{b.y:.0f}) — {why}")
            if not tried:
                if not hasattr(self, "_reloc_failed"):
                    self._reloc_failed = set()
                self._reloc_failed.add(fk)
            return False
        self.log(f"  옮겨 놓기: {b.color} ({b.x:.0f},{b.y:.0f}) 은 그 자리에선 피치 {pitch:.0f}°로 못 집음 → 수직으로 집어 ({spot[0]:.0f},{spot[1]:.0f})에 면 맞춰 놓기")
        self.set_status(f"layer {n + 1}: relocate {b.color}")
        self.repose_count[n] = self.repose_count.get(n, 0) + 1     # 11/28: 실제로 옮길 때만 횟수 셈 (후보 여러 개 시도)
        chain = bool(getattr(C, "CHAIN_AFTER_ADJUST", False))
        if chain and math.hypot(*spot) > getattr(C, "CHAIN_MAX_R_MM", 1e9):
            # 11/29 17:00: 먼 자리(r 220)에 옮겨 놓으면 놓인 위치 오차가 커서, 사진 없이 바로 경사 파지하다 블록을 쳐서 밀어냄
            #   (16:53 빨강: (-218,31) → (-220,0) 으로 밀리고 36° 돌아감) → 먼 자리는 사진 찍고 다시 확인
            chain = False
        ok, why = R.execute_cycle(plan, stay=chain)
        if ok and chain:
            self._chain = (b, spot[0], spot[1])
        if not ok:
            self.log(f"  옮겨 놓기 실패: {why}")
        return ok

    def choose_block(self, blocks, need):
        """다음 층에 쓸 블록. 1순위: 필요한 색, 위험 아님, 탑과 가까운 순."""
        others = blocks
        cands = []
        for b in blocks:
            if not b.pickable or b.color not in C.COLORS:
                continue
            if self.tries.get(self.key_of(b), 0) >= C.MAX_TRIES_PER_BLOCK:
                continue
            g = grasp.choose_grasp(b, others, "A", allow_collide=self.allow_collide,
                                   max_misalign=None if C.TOOL_PITCH_DEG["A"] == 90 else getattr(C, "GRIP_MAX_MISALIGN_TILT_A", None))
            if g is None or (C.TOOL_PITCH_DEG["A"] != 90 and g.risky):
                # 11/29 16:55: 필요한 색이 판에 하나도 없으면 대신 쓸 다른 색도 다시 놓기·옮겨 놓기 후보로 (8층: R 없음 → 그냥 멈췄음)
                if b.color == need or not any(o.color == need and o.pickable for o in blocks):
                    why = "손가락 자리가 옆 블록/기둥과 겹침" if g is None else f"경사 파지인데 블록 각도 어긋남 ({g.note})"
                    self.log(f"  [건너뜀] {b.color} ({b.x:.0f},{b.y:.0f}) 각도 {b.yaw:.0f}°: {why}")
                    if g is not None and all(not self._same_block(b, o) for o in self.repose_cands):
                        self.repose_cands.append(b)
                    if g is None and all(not self._same_block(b, o) for o in self.relocate_cands):
                        self.relocate_cands.append(b)   # 11/27: 제자리에선 손가락이 옆 블록과 겹침 → 빈자리로 옮겨야 함
                continue
            d = math.hypot(b.x - self.top_xy[0], b.y - self.top_xy[1])
            # 우선순위: 필요한 색 > (대신 쓸 때) 바로 아래 층과 다른 색 > 옆 블록 안 건드림 > 각도 안 어긋남 > 탑과 가까움
            # 11/27: 같은 색이 연달아 쌓이면 위에서 덩어리가 합쳐져 확인이 틀림 → 대신 쓰는 색은 아래 층과 다르게
            same_as_below = bool(self.placed) and b.color != need and b.color == self.placed[-1]
            # 11/28 17:38: 높은 층(낮은 피치)은 로봇에서 185~225 mm 자리 블록만 바로 집힘 → 아래층(피치 55° 이상)에서는
            #   같은 색 중 그 자리 블록을 아껴 두고 다른 블록부터 씀 (높은 층에서 옮겨 놓기 10 s 를 줄임)
            keep, hard = False, 0.0
            band = getattr(C, "KEEP_FOR_HIGH_R", None)
            if band and float(self.robot.planner.model.pitch) >= getattr(C, "KEEP_FOR_HIGH_MIN_PITCH", 55.0):
                n_ = len(self.placed)
                later = any(self.target_color(i) == b.color for i in range(n_ + 1, min(self.cap, 9)))
                rb = math.hypot(b.x, b.y)
                keep = later and band[0] <= rb <= band[1]
                if later:
                    # 11/29 12:05: 아낀 블록 밖에서도 '높은 층에서 쓰기 어려운' 블록부터 (8층 띠에서 먼 것 = 로봇에 가까운 것,
                    #   옆 블록에 붙어 손가락 자리가 좁은 것). 11:52 실행: 2층이 반경 153 을 쓰고 129(붙어 있음)를 남겨 8층에서 막힘
                    hard = -abs(rb - 0.5 * (band[0] + band[1])) - (30.0 if (g.grip_v is not None or g.jaw_c is not None) else 0.0)
            cands.append(((b.color != need), same_as_below, g.collide, g.risky, keep, hard, d, b, g))
        n = len(self.placed)
        dx_, dy_ = self.place_target()                 # 놓고 싶은 실제 위치
        pitch = float(self.robot.planner.model.pitch)
        br, bt = self.bias_for(pitch, n)
        (rx, ry), (tx_, ty_) = self._rt_axes()
        px, py = dx_ - (br*rx + bt*tx_), dy_ - (br*ry + bt*ty_)   # 11/27: 피치별 놓기 오차를 미리 빼서 명령
        z = C.BLOCK*(n+0.5) + self.place_clear(pitch) + C.SAG_Z_MM.get(n+1, 0.)
        obstacles = list(self.keep_out)
        if n:
            obstacles.append((*self.top_xy, C.BLOCK/math.sqrt(2), n*C.BLOCK))
        for *_, b, g in sorted(cands, key=lambda item: item[:7]):
            try:
                # 11/27: 두 번 쥐기는 수직 파지에서, 90° 돌린 손가락 자리가 옆 블록과 안 겹칠 때만
                rg = (pitch == 90 and getattr(C, "REGRASP_CENTER", False)
                      and not grasp.collides(grasp.finger_polys(b.x, b.y, g.axis + 90),
                                             grasp.static_obstacles("A") + [grasp.block_poly(o, 1.0) for o in blocks if o is not b]))
                cycle = self.robot.make_cycle(b.x,b.y,g.roll,px,py,z,self.tower_roll((px,py)),
                                              obstacles, (n+1)*C.BLOCK, regrasp=rg, mis=g.mis, grip_v=g.grip_v, jaw_c=g.jaw_c)
                cycle.desired = (dx_, dy_)
                cycle.cmd = (px, py)
                cycle.pitch = pitch
                cycle.bias_key = self.bias_key(pitch, n)
                cycle.roll = g.roll        # 11/27: 로그용 (손목 회전 방향별 집기 실패 비교)
                return b, cycle
            except Unreachable as exc:
                self.path_reason = str(exc)
                if b.color == need:
                    self.log(f"  [건너뜀] {b.color} ({b.x:.0f},{b.y:.0f}): 경로 불가 — {exc}")
                    if pitch != 90 and all(not self._same_block(b, o) for o in self.relocate_cands):
                        self.relocate_cands.append(b)   # 11/27: 이 피치로 닿지 않는 자리 → 옮겨 놓기 후보
        return None, None

    def choose_new_site(self, blocks):
        """무너진 뒤 새 탑 자리: 구역 2 안에서 블록들과 가장 멀리 떨어진 후보."""
        import arena
        best, best_d = None, -1
        for (x, y) in C.TOWER_ALT_CANDIDATES:
            if not bool(arena.zone_a_tower(x, y, margin=20.0)):
                continue
            if any(math.hypot(x - k[0], y - k[1]) < C.KEEP_OLD_TOWER_DIST for k in self.keep_out):
                continue
            d = min([math.hypot(b.x - x, b.y - y) for b in blocks] + [999.0])
            if (x, y) == tuple(self.tower_xy):
                d -= 40          # 무너진 자리는 가급적 피함
            if d > best_d:
                best, best_d = (x, y), d
        return best

    # ------------------------------------------------------------------ 미션
    def worker(self):
        R, V = self.robot, self.V
        while not self.abort.is_set() and self.phase == "RUN":
            n = len(self.placed)
            if n >= self.cap:
                self.finish(f"{n}층 완료")
                return
            if self.mode == "normal" and n > 0 and self.remaining() < C.CYCLE_SEC:
                self.finish(f"남은 시간 {self.remaining():.0f}s < 블록 1개 시간 → {n}층에서 멈춤")
                return
            need = self.target_color(n)
            # 1) 대기 자세에서 찍기
            self._tell_towers(n)
            chain, self._chain, vb = getattr(self, "_chain", None), None, None
            excl = ((self.tower_xy[0], self.tower_xy[1], C.TOWER_CLEAR_RADIUS, max(C.BLOCK * n, C.BLOCK)),) \
                + tuple(self.keep_out)
            if chain is not None and R.hovering() and getattr(self, "blocks", None):
                # 11/28 17:00: 위치 조정 직후 — 사진 자세로 안 돌아가고, 방금 놓은 예상 위치(면 맞춤)로 바로 집기
                import copy
                b0, sx, sy = chain
                vb = copy.copy(b0)
                vb.x, vb.y, vb.yaw = sx, sy, grasp.default_axis(sx, sy)
                blocks = [vb if o is b0 else o for o in self.blocks]
                if vb not in blocks:
                    blocks = blocks + [vb]
                frame = self.pick_frame
                self.log(f"  사진 생략 → 방금 놓은 {vb.color} 예상 위치 ({sx:.0f},{sy:.0f})로 바로 집기")
            else:
                R.go_scan(C.GRIP_OPEN)
                frame = self.cam.snapshot()
                self.pick_frame = frame          # 무너졌을 때 '떨어진 블록 개수' 비교용
                blocks = V.detect(frame, self.mode, excl)
            if self.keep_out:
                blocks = [x for x in blocks if all(math.hypot(x.x - k[0], x.y - k[1]) >= C.TOWER_WIDE_MIN_DIST
                                                   for k in self.keep_out)]
            with self.lock:
                self.blocks = blocks
                self.marks = [(self.top_xy[0], self.top_xy[1], C.BLOCK * n, f"tower {n}", (0, 255, 255))]
            self.path_reason = ""
            R.set_pitch(self.layer_pitch(n + 1))      # 11/27: 층별 피치 (접힌 자세에서 기준만 바꿈)
            self.repose_cands = []
            self.relocate_cands = []
            b, plan = self.choose_block(blocks, need)
            if b is None or b.color != need:
                for alt in self.layer_pitches(n + 1)[1:]:
                    R.set_pitch(alt)
                    b2, plan2 = self.choose_block(blocks, need)
                    if b2 is not None and b2.color == need:
                        self.log(f"  기본 피치 {self.layer_pitch(n + 1):.0f}°로 안 됨 → 피치 {alt:.0f}° 사용")
                        b, plan = b2, plan2
                        break
                    if b is None and b2 is not None:
                        b, plan = b2, plan2
                R.set_pitch(getattr(plan, "pitch", None) or self.layer_pitch(n + 1))
            if R.hovering():
                # 11/28 17:00: 바로 집는 경로가 없으면 → 사진 자세로 접고 다시 찍음
                # 11/28 17:45: 옮긴 블록이 아닌 다른 블록이 골라져도(옮겨서 옆 블록 자리가 생긴 경우 등) 바로 집음.
                #   단 옮긴 블록의 원래 자리·새 자리에서 RECHAIN_CLEAR_MM 안쪽 블록은 건드렸을 수 있어 다시 찍음
                why_fold = None
                if b is None or getattr(plan, "direct", (False,))[0] is not True:
                    why_fold = "바로 가는 경로 없음"
                elif b is not vb and chain is not None:
                    b0_, sx_, sy_ = chain
                    rc = getattr(C, "RECHAIN_CLEAR_MM", 45.0)
                    if min(math.hypot(b.x - b0_.x, b.y - b0_.y), math.hypot(b.x - sx_, b.y - sy_)) < rc:
                        why_fold = f"{b.color} ({b.x:.0f},{b.y:.0f}) 이 옮긴 블록 바로 옆이라 다시 확인"
                if why_fold:
                    self.log(f"  예상 위치로 바로 집기 불가 ({why_fold}) → 사진 자세로 돌아가 다시 찍음")
                    R.go_scan(C.GRIP_OPEN)
                    continue
                if b is not vb:
                    self.log(f"  사진 생략 → 이전 사진의 {b.color} ({b.x:.0f},{b.y:.0f}) 를 바로 집기")
            if (b is None or b.color != need) and self.mode == "normal":
                # 구역 1에 (필요한 색) 블록이 없으면: 집다가 밀려 구역 밖으로 간 블록도 찾아 씀
                # (탑에서 TOWER_WIDE_MIN_DIST 이상 떨어진 것만)
                wide = [x for x in V.detect(frame, "rebuild", excl)
                        if all(math.hypot(x.x - tx_, x.y - ty_) >= C.TOWER_WIDE_MIN_DIST
                               for tx_, ty_ in [self.tower_xy] + [k[:2] for k in self.keep_out])]
                bw, wide_plan = self.choose_block(wide, need)
                if bw is not None and (b is None or bw.color == need):
                    b, plan = bw, wide_plan
                    blocks = wide
                    with self.lock:
                        self.blocks = blocks
                    self.log(f"구역 1엔 집을 블록 없음 → 구역 밖 블록 사용 ({b.x:.0f},{b.y:.0f})")
            if ((b is None or b.color != need) and self.repose_cands and getattr(C, "REPOSE_ENABLED", False)
                    and self.repose_count.get(n, 0) < getattr(C, "REPOSE_MAX_PER_LAYER", 2)
                    and self.remaining() > getattr(C, "REPOSE_SEC", 10.5) + C.CYCLE_SEC):
                # 11/27: 필요한 색이 각도 때문에 못 집히면, 다른 색으로 대신하기 전에 다시 놓기 → 다음 스캔에서 집음
                tx_, ty_ = self.top_xy
                # 11/28 15:45: 가장 가까운 후보 하나만 보고 막히면 다른 색으로 대신했음 (빨강 3개 중 1개만 시도)
                #   → 가까운 순서로 모두 시도. 제자리에서 안 닿는 것은 옮겨 놓기 후보로.
                reposed = False
                for target in sorted(self.repose_cands, key=lambda o: math.hypot(o.x - tx_, o.y - ty_)):
                    if not any(self.spot_reachable(target, blocks, p_, target.x, target.y, margin=0.0)
                               for p_ in self.layer_pitches(n + 1)):
                        # 11/27: 제자리에서 각도만 맞춰도 이 층 피치로 안 닿음(베이스에 가까움 등) → 옮겨 놓기 후보
                        self.log(f"  {target.color} ({target.x:.0f},{target.y:.0f}): 각도 맞춰도 피치 {self.layer_pitch(n + 1):.0f}°로 안 닿는 자리 → 옮겨 놓기")
                        self.relocate_cands = [target] + [o for o in self.relocate_cands if o is not target]
                    elif self.repose(target, blocks):
                        reposed = True
                        break
                    else:
                        self.relocate_cands = [target] + [o for o in self.relocate_cands if o is not target]   # 11/27: 제자리 다시 놓기가 막히면 이 블록을 다른 자리로
                if reposed:
                    continue
            if ((b is None or b.color != need) and self.relocate_cands and getattr(C, "RELOCATE_ENABLED", False)
                    and self.repose_count.get(n, 0) < getattr(C, "REPOSE_MAX_PER_LAYER", 2)
                    and self.remaining() > getattr(C, "REPOSE_SEC", 10.5) + C.CYCLE_SEC):
                # 11/27: 필요한 색이 베이스에 너무 가까워 이 층 피치로 못 집으면 → 수직으로 집어 닿는 자리로 옮겨 놓음
                # 11/28 14:11: 초록 두 개가 붙어 첫 후보만 시도 → '손가락 자리 없음'으로 포기하고 다른 색(B)으로 대신함
                #   → 후보를 모두 시도, 그래도 안 되면 옆 블록을 살짝 건드리는 방향으로 (다른 색을 쌓는 것보다 나음)
                moved = False
                for allow in (False, True):
                    for target in list(self.relocate_cands)[:3]:
                        if self.relocate(target, blocks, allow_collide=allow):
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    self.path_reason = ""
                    continue
            if ((b is None or b.color != need) and (self.repose_cands or self.relocate_cands)
                    and self.remaining() <= getattr(C, "REPOSE_SEC", 10.5) + C.CYCLE_SEC):
                # 11/28 16:25: 시간 때문에 다시 놓기·옮겨 놓기를 안 한 경우를 로그에 남김 (전엔 엉뚱한 경로 메시지로 끝남)
                self.log(f"  다시 놓기/옮겨 놓기 생략: 남은 {self.remaining():.0f}s ≤ 다시 놓기 {getattr(C, 'REPOSE_SEC', 10.5):.0f}s + 쌓기 {C.CYCLE_SEC:.0f}s")
                if b is None:
                    self.path_reason = "남은 시간에 다시 놓기 + 쌓기 못 끝냄"
            if b is None and blocks and not self.allow_collide and self.empty_scans >= getattr(C, "EMPTY_SCANS_BEFORE_COLLIDE", 2):
                # 11/27: 블록은 보이는데 손가락 자리가 옆 블록과 겹친다고만 나옴 → 옆 블록을 살짝 건드려도 되는 방향까지 허용
                self.allow_collide = True
                self.log("  집을 블록 없음이 반복됨 → 옆 블록을 살짝 건드리는 방향도 허용")
                continue
            if b is None and self.allow_collide and self.empty_scans >= getattr(C, "EMPTY_SCANS_BEFORE_COLLIDE", 2) + 2:
                self.finish(f"{n}층에서 정지 · 집을 수 있는 블록 없음 (보이는 덩어리 {len(blocks)}개)")
                return
            if b is not None:
                self.empty_scans, self.allow_collide = 0, False
            if b is None:
                self.empty_scans += 1
                if self.path_reason or any(self.tries.get(self.key_of(item), 0) >= C.MAX_TRIES_PER_BLOCK for item in blocks):
                    self.finish(f"{n}층에서 정지 · 남은 블록의 실행 가능한 경로 없음 ({self.path_reason or '재시도 소진'})")
                    return
                msg = "NO BLOCK FOUND - retrying" if not blocks else "NO PICKABLE BLOCK - retrying"
                self.set_status(msg + "  (q to stop)")
                self.log(f"블록 없음 (보이는 덩어리 {len(blocks)}개) — {C.NO_BLOCK_RETRY_SEC}s 뒤 다시 찍음")
                self.save_scan(frame, blocks, "noblock")
                if self.abort.wait(C.NO_BLOCK_RETRY_SEC):
                    return
                continue
            self.save_scan(frame, blocks, f"L{n + 1}_pick")
            note = "" if b.color == need else f" (필요한 {need} 없음 → {b.color}로 대신)"
            self.set_status(f"layer {n + 1}: pick {b.color} at ({b.x:.0f},{b.y:.0f})")
            self.log(f"{n + 1}층: {b.color} 집기 ({b.x:.1f},{b.y:.1f}) 블록 각도 {b.yaw:.0f}° · 피치 {getattr(plan, 'pitch', 0):.0f}° 손목 {getattr(plan, 'roll', 0):+.0f}°{note}{self._route_note(plan)}")
            if getattr(plan, "regrasped", False):
                self.log("  두 번 쥐기 (손 안 블록 위치 맞춤)")

            # 2) 미리 계산한 집기·적층·후퇴 경로를 실행한다.
            px, py = getattr(plan, "desired", (plan.target.x, plan.target.y))
            if getattr(plan, "pitch", None) is not None:
                R.set_pitch(plan.pitch)          # 11/27: 다시 놓기·옮겨 놓기가 실패하면 피치가 90°로 남아 있음 → 계획한 피치로 되돌림
            ok, why = R.execute_cycle(plan)
            if not ok:
                self.tries[self.key_of(b)] = self.tries.get(self.key_of(b), 0) + 1
                self.log(f"  집기 실패: {why} (시도 {self.tries[self.key_of(b)]}/{C.MAX_TRIES_PER_BLOCK})")
                continue

            # 3) 대기 위치에서 손가락을 열고 다음 영상을 얻는다.
            self._tell_towers(n + 1)
            R.go_scan(C.GRIP_OPEN)
            if self.abort.is_set():
                return

            # 4) 확인
            frame = self.cam.snapshot()
            top = V.measure_top(frame, n + 1, b.color, (px, py))
            if (not top.ok and n >= 1 and self.placed[-1] == b.color and top.color_ok
                    and top.offset <= C.TOP_MAX_OFFSET and C.TOP_AREA_TOL[0] <= top.area_ratio <= C.SAME_COLOR_RATIO_MAX):
                # 11/27: 같은 색이 연달아 쌓이면 아래 층 옆면까지 한 덩어리로 보여 넓이비가 커짐 → 허용 범위를 넓혀 봄
                #        (옆에 떨어진 경우는 아래 '판 위 블록 개수' 확인에서 걸러짐)
                top = vision.TopResult(True, top.x, top.y, top.area_ratio, True, top.offset, "같은 색 연속 — 넓이비 완화")
            self.save_scan(frame, [], f"L{n + 1}_check")
            if top.ok and getattr(self, "pick_frame", None) is not None:
                # 판 위 블록 개수 확인: 놓기 성공이면 집은 1개만 줄어야 함. 그대로거나 늘었으면 뭔가 떨어진 것
                before, after = self.count_free(self.pick_frame, n), self.count_free(frame, n)
                if after >= before:
                    top = vision.TopResult(False, note=f"판 위 블록 {before}→{after}개 (줄지 않음) → 탑에서 떨어진 블록 있음")
            if top.ok and n >= 1 and self.placed[-1] == b.color and top.area_ratio > C.SAME_COLOR_RATIO_MAX:
                # 같은 색이 연달아 놓이면 아래 층과 덩어리가 합쳐져 구분이 어려움 → 너무 크면 옆에 떨어진 것으로 봄
                top = vision.TopResult(False, note=f"같은 색 연속, 넓이비 {top.area_ratio:.2f} 큼 → 탑 옆에 떨어졌을 수 있음")
            if top.ok and n >= 1 and self.placed[-1] != b.color:
                # 새 블록이 탑 위가 아니라 옆 바닥에 떨어져도 위에서 보면 비슷해 보임
                # → 바로 아래 층 윗면이 그대로 다 보이면 위에 안 올라간 것
                under = V.measure_top(frame, n, self.placed[-1], self.top_xy)
                if under.color_ok and under.area_ratio >= C.UNDER_VISIBLE_MAX:
                    top = vision.TopResult(False, note=f"아래 {n}층 윗면이 다 보임(넓이비 {under.area_ratio:.2f}) → 탑 옆에 떨어짐")
            if top.ok:
                prev_top = self.top_xy            # 11/28 15:55: 바로잡기 기준 (바로 아래 층 꼭대기)
                self.placed.append(b.color)
                self.top_xy = (top.x, top.y)
                self.tops = self.tops[:n] + [(top.x, top.y)]
                if hasattr(plan, "cmd"):
                    self.learn_bias(getattr(plan, "bias_key", plan.pitch), plan.cmd, (top.x, top.y))
                hit = "색 맞음" if b.color == need else "색 다름"
                self.log(f"  {n + 1}층 성공 ({hit}) 꼭대기 ({top.x:.1f},{top.y:.1f}) 넓이비 {top.area_ratio:.2f}")
                if (n + 1) in getattr(C, "NUDGE_LAYERS", ()) and n >= 1:
                    res = self.nudge(n + 1, b, top, prev_top, getattr(plan, "pitch", None))
                    if res is False:
                        if self.phase != "RUN":
                            return
                continue
            self.log(f"  {n + 1}층 확인 실패: {top.note}")
            self.handle_fail(frame, n, b)
            if self.phase != "RUN":
                return

    def nudge(self, k, b, top, under_xy, pitch=None):
        """11/28 15:55: 바로잡기 — 방금 놓은 k층이 아래 층 중심에서 NUDGE_MM 넘게 어긋나면,
        탑 위에서 같은 손목 각도로 다시 쥐어 아래 층 중심에 다시 놓는다.
        같은 자리·같은 손목으로 쥐고 놓으므로 손 안 블록 위치 오차와 팔 위치 오차가 서로 상쇄된다.
        반환: None(필요 없음/못 함, 그대로 진행) · True(바로잡음) · False(떨어뜨림 → handle_fail 함)"""
        R, V = self.robot, self.V
        ex, ey = top.x - under_xy[0], top.y - under_xy[1]
        off = math.hypot(ex, ey)
        # 11/28 17:22: 층마다는 작아도 같은 방향으로 쌓이면 기울어짐 (17:16 실행: 1→5층 바깥 11 mm, 6층에서 전부 무너짐)
        #   → 탑 중심축(1층 꼭대기)에서 NUDGE_AXIS_MM 넘게 벗어나도 바로잡고, 그때는 중심축 쪽으로 당겨 놓음
        base = self.tops[0] if self.tops else self.tower_xy
        ax_off = math.hypot(top.x - base[0], top.y - base[1])
        axis_lim = getattr(C, "NUDGE_AXIS_MM", None)
        by_axis = axis_lim is not None and ax_off > axis_lim and k >= 2
        lim = getattr(C, "NUDGE_MM_BY_LAYER", {}).get(k, getattr(C, "NUDGE_MM", 3.0))   # 11/28 17:28: 2층은 더 엄격 (받침)
        if off <= lim and not by_axis:
            return None
        if by_axis:
            # 아래 층 중심에서 중심축 쪽으로 최대 TOWER_PULL_MM 만큼 당긴 자리에 놓음 (아래 층 위를 크게 벗어나지 않게)
            dx, dy = base[0] - under_xy[0], base[1] - under_xy[1]
            d = math.hypot(dx, dy)
            pull = min(d, getattr(C, "NUDGE_AXIS_PULL_MM", C.TOWER_PULL_MM))
            if d > 1e-6:
                under_xy = (under_xy[0] + dx/d*pull, under_xy[1] + dy/d*pull)
        if self.remaining() < 2 * C.CYCLE_SEC:
            self.log(f"  바로잡기 생략 (어긋남 {off:.1f} mm, 남은 시간 부족)")
            return None
        n = k - 1                                    # 아래에 있는 층 수
        # 11/28 16:05: 경사 파지 층도 — 놓을 때와 같은 피치로 다시 쥐고 놓음 (수직이면 손목은 탑 면 각도, 경사면 0)
        pitch = float(pitch if pitch is not None else self.layer_pitch(k))
        R.set_pitch(pitch)
        roll = self.tower_roll(under_xy) if abs(pitch - 90.0) < 0.5 else 0.0
        z = C.BLOCK*(n + 0.5) + self.place_clear(pitch) + C.SAG_Z_MM.get(k, 0.)
        pz = C.PICK_Z + C.BLOCK*n + getattr(C, "NUDGE_PICK_UP_MM", 2.0)
        # 아래 층은 장애물에서 뺌: 탑 바로 위에서 수직으로만 내려가 쥐고(손끝이 아래 층 윗면보다 ~6 mm 위) 수직으로 들어 올림.
        # 옆 이동은 모두 다시 쥘 블록 윗면보다 높은 곳(motion.cycle 의 up)에서만 한다.
        obstacles = list(self.keep_out)
        (rx, ry), (tx_, ty_) = self._rt_axes()
        er, et = ex*rx + ey*ry, ex*tx_ + ey*ty_
        try:
            # 11/28 17:33: 탑 위에서 다시 쥘 때 고정 턱 여유를 줄임 — 닫히며 블록을 8 mm 밀면 아래 층까지 끌려 흔들림 (17:27 3층)
            cyc = R.make_cycle(top.x, top.y, roll, under_xy[0], under_xy[1], z, roll, obstacles, k*C.BLOCK, pick_z=pz,
                               jaw_c=getattr(C, "NUDGE_JAW_CLEAR_MM", None))
        except Unreachable as exc:
            self.log(f"  바로잡기 못 함 (어긋남 {off:.1f} mm: 바깥 {er:+.1f} 옆 {et:+.1f}) — 경로 없음: {exc}")
            return None
        why_ = f"탑 중심축에서 {ax_off:.1f} mm 벗어남 → 중심 쪽으로 당겨" if by_axis else f"아래 층 중심에서 {off:.1f} mm 어긋남"
        self.log(f"  바로잡기: {k}층이 {why_} (아래 층 대비 바깥 {er:+.1f} 옆 {et:+.1f}) → 피치 {pitch:.0f}°로 탑 위에서 다시 쥐어 놓기")
        ok, why = R.execute_cycle(cyc)
        if not ok:
            self.log(f"  바로잡기 실행 실패: {why}")
        self._tell_towers(k)
        R.go_scan(C.GRIP_OPEN)
        if self.abort.is_set():
            return None
        frame = self.cam.snapshot()
        t2 = V.measure_top(frame, k, b.color, under_xy)
        self.save_scan(frame, [], f"L{k}_nudge")
        if t2.ok:
            self.top_xy = (t2.x, t2.y)
            self.tops = self.tops[:n] + [(t2.x, t2.y)]
            self.log(f"  바로잡기 후 꼭대기 ({t2.x:.1f},{t2.y:.1f}) · 아래 층 중심에서 {math.hypot(t2.x-under_xy[0], t2.y-under_xy[1]):.1f} mm")
            return True
        self.log(f"  바로잡기 후 확인 실패: {t2.note}")
        self.placed.pop()
        self.tops = self.tops[:n]
        self.top_xy = under_xy
        self.handle_fail(frame, n, b)
        return False

    def count_free(self, frame, n):
        """탑 자리를 뺀 판 전체에 보이는 블록 개수."""
        excl = ((self.tower_xy[0], self.tower_xy[1], C.TOWER_CLEAR_RADIUS, C.BLOCK * max(n + 1, 1)),) \
            + tuple(self.keep_out)
        return len(self.V.detect(frame, "rebuild", excl))

    def find_standing(self, frame, n, b):
        """놓기 확인이 실패했을 때 지금 서 있는 층수 k를 찾는다.
        ① 떨어진 블록 개수로 추정: k_est = n + (놓기 전 판 위 개수 - 지금 개수)  (판 밖으로 나간 블록이 있으면 크게 나옴)
        ② 각 층 높이에서 그 층 색의 꼭대기가 보이고 윗면 크기가 그 높이에 맞는지 확인 → 가장 잘 맞는 층
        ③ ②가 ①보다 크면(개수로는 그만큼 서 있을 수 없음) 확실하지 않은 것으로 보고 멈춤
        반환: (k, 측정결과) — k = n+1 이면 사실 놓기 성공, 없으면 (None, None)"""
        V = self.V
        seq = self.placed + [b.color]
        k_est = None
        self.last_k_est = None
        pf = getattr(self, "pick_frame", None)
        if pf is not None:
            before, after = self.count_free(pf, n), self.count_free(frame, n)
            k_est = max(0, min(n + 1, n + before - after))
            self.last_k_est = k_est
            self.log(f"  판 위 블록 {before}→{after}개 → 서 있는 층 추정 {k_est}")
        cands = []
        lo, hi = C.TOP_RATIO_STANDING
        for k in range(1, n + 2):
            r = V.measure_top(frame, k, seq[k - 1], self.top_xy)
            # 같은 색은 3층마다 반복 → 높이(윗면 크기)로 구분: 진짜 높이면 넓이비 ≈ 1, 3층 틀리면 0.74 이하·1.36 이상
            if r.ok and lo <= r.area_ratio <= hi:
                if k >= 2 and seq[k - 2] != seq[k - 1]:
                    under = V.measure_top(frame, k - 1, seq[k - 2], self.top_xy)
                    if under.color_ok and under.area_ratio >= C.UNDER_VISIBLE_MAX:
                        continue     # 아래 층 윗면이 다 보임 → k층은 탑 위가 아님
                cands.append((k, r))
        if not cands:
            return None, None
        k, r = min(cands, key=lambda t: (abs(t[1].area_ratio - 1.0), -t[0]))
        # 개수 추정은 '최대' 층수 (판 밖으로 나가거나 가려진 블록이 있으면 크게 나옴)
        if k_est is not None and k > k_est + 1:
            self.log(f"  [주의] 높이 확인 {k}층 > 개수 추정 {k_est}층 — 확실하지 않음")
            return None, None
        return k, r

    def find_standing_relaxed(self, frame, n):
        """11/27: 위에서부터 k = n..1 층 높이에서 그 층 색의 윗면을 느슨한 기준으로 찾는다. (k, 측정결과) 또는 (0, None)"""
        lo, hi = getattr(C, "RELAXED_TOP_RATIO", (0.6, 1.7))
        hi_cnt = getattr(C, "RELAXED_TOP_RATIO_MAX_WITH_COUNT", 2.0)
        k_est = self.last_k_est
        for k in range(n, 0, -1):
            r = self.V.measure_top(frame, k, self.placed[k - 1], self.tops[k - 1] if len(self.tops) >= k else self.tower_xy)
            if not (r.color_ok and r.offset <= getattr(C, "RELAXED_TOP_OFFSET", 15.0)):
                continue
            # 넓이비가 조금 크더라도(옆면이 같이 보임) 판 위 블록 개수 추정과 맞으면 인정
            if lo <= r.area_ratio <= hi or (r.area_ratio <= hi_cnt and k_est is not None and k_est >= k):
                return k, r
        return 0, None

    def handle_fail(self, frame, n, b):
        V = self.V
        if n == 0:
            if not V.site_occupied(frame, self.tower_xy):
                self.log("  1층 놓기 실패 → 다시 시도")
                return
            k, r = self.find_standing(frame, n, b)
            if k == 1:
                self.placed.append(b.color)
                self.top_xy = (r.x, r.y)
                self.tops = [(r.x, r.y)]
                self.log("  다시 보니 1층은 놓여 있음 → 계속")
                return
        else:
            k, r = self.find_standing(frame, n, b)
            if k == n + 1:
                # 확인만 실패했고 사실 놓여 있음
                self.placed.append(b.color)
                self.top_xy = (r.x, r.y)
                self.tops = self.tops[:n] + [(r.x, r.y)]
                self.log(f"  다시 보니 {n + 1}층 놓여 있음 → 계속")
                return
            if k == n:
                # (a) 탑은 그대로, 블록만 안 놓임
                self.tries[self.key_of(b)] = self.tries.get(self.key_of(b), 0) + 1
                self.log(f"  탑 {n}층 그대로 → 블록만 다시 시도")
                return
            if k is not None and k >= 1:
                # (b) 위쪽만 떨어지고 아래는 서 있음 → 남은 층부터 이어 쌓기
                self.placed = self.placed[:k]
                self.top_xy = (r.x, r.y)
                self.tops = self.tops[:k-1] + [(r.x, r.y)]
                self.log(f"  탑 위쪽 {n - k}층 떨어짐, {k}층까지 서 있음 → {k + 1}층부터 이어 쌓기")
                return
            if k is None:
                # 11/27: 엄격한 확인이 애매하면 느슨한 기준으로 각 높이의 윗면을 다시 찾아 '확실히 보이는 가장 높은 층'부터 이어 쌓기
                kk, rr = self.find_standing_relaxed(frame, n)
                if kk >= 1:
                    self.placed = self.placed[:kk]
                    self.tops = self.tops[:kk-1] + [(rr.x, rr.y)]
                    self.top_xy = (rr.x, rr.y)
                    self.mode = "rebuild"        # 떨어진 블록이 구역 밖에 있어도 집어 쓸 수 있게
                    self.log(f"  느슨한 확인: {kk}층 윗면이 보임 → {kk + 1}층부터 이어 쌓기")
                    return
            if k is None and not V.site_occupied(frame, self.tower_xy):
                # 11/27: 전부 무너졌고 탑 자리는 비어 있음 → 같은 자리에서 1층부터 다시
                self.placed, self.tops, self.top_xy = [], [], self.tower_xy
                self.cap, self.mode, self.tries = 9, "rebuild", {}
                self.log("  탑 전부 무너짐, 자리는 비어 있음 → 같은 자리에서 1층부터 다시")
                return
        # (b') 뭔가 남아 있는데 몇 층인지 확실하지 않음 → 그 자리는 건드리지 않고 남겨 둔 채 새 자리에 다시
        #      (판정은 가장 높은 탑 하나 → 남겨 둔 탑이 더 높으면 그대로 그 점수, 새 탑이 더 높아지면 이득)
        if V.site_occupied(frame, self.tower_xy):
            self.keep_out.append((self.tower_xy[0], self.tower_xy[1], C.TOWER_CLEAR_RADIUS + 10, C.BLOCK * n))
            self.log(f"  탑 자리에 뭔가 남음 (몇 층인지 확실하지 않음) → 그대로 두고 새 자리에 다시")
        # (c) 다 무너짐 → 새 자리에 다시 (시간 끝까지)
        k = n
        if C.REBUILD_CAP_ENABLED and k > 0:
            self.cap = min(k, 9)
        elif not C.REBUILD_CAP_ENABLED:
            self.cap = 9          # (k = 0: 새 자리 1층부터 실패 → 목표층은 그대로)
        self.mode = "rebuild"
        blocks = V.detect(frame, "rebuild")
        site = self.choose_new_site(blocks)
        if site is None and not V.site_occupied(frame, self.tower_xy):
            site = tuple(self.tower_xy)          # 11/27: 새 자리가 없으면 비어 있는 원래 자리에서 다시
        if site is None:
            self.finish("구역 2에 기존 탑을 피할 자리가 없음")
            return
        self.tower_xy = site
        self.top_xy = self.tower_xy
        self.placed = []
        self.tops = []
        self.tries = {}
        self.log(f"  탑 전부 무너짐 → 새 자리 {self.tower_xy}에서 다시 쌓기 (목표 {self.cap}층, 시간 끝까지)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("order", nargs="?", default=None, help="색 순서 3글자 (예: RBG)")
    ap.add_argument("--fake", action="store_true", help="가짜 로봇 (카메라는 진짜)")
    ap.add_argument("--sim", action="store_true", help="카메라·로봇 모두 가상")
    ap.add_argument("--cam", type=int, default=None)
    args = ap.parse_args()
    order = parse_order(args.order)
    while order is None:
        order = parse_order(input("색 순서 입력 (예: RBG): "))
        if order is None:
            print("R, G, B를 한 번씩 써서 3글자로 입력하세요.")
    print(f"색 순서: {' '.join(order * 3)}")
    MissionA(args, order).run()


if __name__ == "__main__":
    main()
