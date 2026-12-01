"""미션 B: 바구니

실행:  python mission_b.py            (진짜 카메라·로봇)
       python mission_b.py --fake     (로봇 없이: 카메라만 진짜)
       python mission_b.py --sim      (카메라·로봇 모두 가상 — 노트북만으로 흐름 시험)

조작:  Space 시작 / q 끝내기

동작
- 점수 큰 순서 B(20) → G(15) → R(10). 같은 색은 로봇과 가까운 블록부터
- 나무는 절대 안 집음 (건드리는 건 감점 아님 → 충돌 검사에서 장애물로만 봄)
- 색이 애매한 블록은 건너뛰고, 마지막에 다시 찍어서 확실해지면 넣음
- 바구니마다 3칸(r = 130, 170, 210mm)을 안쪽부터 차례로 → 블록끼리 겹쳐 쌓이지 않게
- 이동 높이는 하나(B_TRAVEL_Z). 칸 위에 오면 내려가지 않고 바로 열어서 떨굼
- 손가락은 바구니 길이(반지름) 방향으로 (좁은 B 바구니 벽에 안 닿게)
- 색 블록을 다 넣었거나 집을 게 없으면 "DONE - press q" (끝내는 건 사람)
"""
import os
import sys

# 폴더 구조: real/ (미션·config) · real/common/ (내부 모듈) · real/tools/ (도구)
_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "common")]

import argparse
import math

import cv2
import numpy as np

import arena
import config as C
import grasp
from app_common import App
from motion import Unreachable

SCORE = {c: arena.BASKETS[c][2] for c in arena.BASKETS}


class MissionB(App):
    mission = "B"

    def __init__(self, args):
        super().__init__(args)
        self.slot_used = {"R": 0, "G": 0, "B": 0}
        self.done_count = {"R": 0, "G": 0, "B": 0}
        self.tries = {}
        self.unsure_rescans = 0

    # ------------------------------------------------------------------ 화면
    def draw_header(self, f):
        est = 225 + sum(SCORE[c] * n for c, n in self.done_count.items())
        txt = "baskets  " + "  ".join(f"{c}:{self.done_count[c]}/3" for c in C.B_ORDER) + f"   est {est}"
        cv2.putText(f, txt, (430, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for c in C.B_ORDER:            # 다음에 떨굴 칸 표시
            i = min(self.slot_used[c], 2)
            x, y = arena.basket_slot(c, i)
            u, v = self.model.mm_to_px([x, y, C.BASKET_WALL_TOP_Z])[0].astype(int)
            cv2.circle(f, (u, v), 7, C.COLOR_BGR[c], 2)
        if self.phase == "DONE":
            H, W = f.shape[:2]
            cv2.putText(f, "DONE - press q and request stop", (W // 2 - 300, H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)

    # ------------------------------------------------------------------ 보조
    def key_of(self, b):
        return (round(b.x / 10), round(b.y / 10), b.color)

    def slot_roll(self, sx, sy, near=0.0):
        """떨굴 때 손가락 축을 칸의 반지름 방향으로.
        11/28: 축은 180° 대칭 → 집을 때 손목 각도(near)에 가까운 쪽 (11:51 −91°까지 140° 돌리다 wrist_roll 10° 못 따라감)."""
        if not C.WRIST_ROLL_SUPPORTED:
            return 0.0
        radial = math.degrees(math.atan2(sy, sx))
        base = (radial - grasp.default_axis(sx, sy) + 90) % 180 - 90
        r_ = grasp.fit_roll(base, 180.0, near=near)      # 손목 범위(WRIST_ROLL_MIN/MAX_DEG) 안에서
        return base if r_ is None else r_

    def choose_block(self, blocks, allow_collide=False):
        rank = {c: i for i, c in enumerate(C.B_ORDER)}
        cands = []
        for b in blocks:
            if b.color not in rank or not b.pickable or self.slot_used[b.color] >= 3:
                continue
            if self.tries.get(self.key_of(b), 0) >= C.MAX_TRIES_PER_BLOCK:
                continue
            g = grasp.choose_grasp(b, blocks, "B", allow_collide=allow_collide)
            if g is None:
                continue
            cands.append((rank[b.color], g.collide, g.risky, math.hypot(b.x, b.y), b, g))
        for *_, b, g in sorted(cands, key=lambda item: item[:4]):
            sx,sy = arena.basket_slot(b.color, self.slot_used[b.color])
            # 11/29 13:40: 고른 손목 각도로 경로가 안 나오면(먼 블록: 고정 턱 여유만큼 바깥으로 밀려 팔 길이 밖)
            #   그 각도를 빼고 다른 방향(90° 돌린 면·비스듬히)으로 다시. (-189,118) G 를 끝까지 못 집었음
            tried, last = [], None
            self.robot.planner.careful_pick = (b.color == "B")      # 11/29 15:15: 파랑은 조심히 집기
            while g is not None and len(tried) < 6:
                try:
                    # 11/29 12:42: 파란 칸(가장 좁고 20점)은 칸 위에서 내려가 정밀하게 놓음. 나머지는 이동 높이에서 바로 떨굼
                    plan = self.robot.make_cycle(b.x,b.y,g.roll,sx,sy,C.B_TRAVEL_Z,self.slot_roll(sx,sy,g.roll),
                                                 mis=getattr(g, "mis", 0.0), grip_v=getattr(g, "grip_v", None),
                                                 jaw_c=getattr(g, "jaw_c", None),
                                                 drop_z=self.drop_z_for(b.color))
                    self.last_grasp = g
                    if tried:
                        self.log(f"  {b.color} ({b.x:.0f},{b.y:.0f}) 손목 {tried[0]:+.0f}° 경로 불가 → {g.roll:+.0f}° 로 집음")
                    return b, plan
                except Unreachable as exc:
                    last = exc
                    tried.append(g.roll)
                    g = grasp.choose_grasp(b, blocks, "B", allow_collide=allow_collide, exclude=tried)
            self.log(f"  {b.color} ({b.x:.0f},{b.y:.0f}) 경로 제외 · {last} (손목 {', '.join(f'{t:+.0f}' for t in tried)}°)")
        return None, None

    def drop_z_for(self, color):
        """11/29 15:20: 놓는 높이. B_DROP_Z 값이 목록이면 칸 번호별 (파랑: 첫 칸은 바닥 가까이, 다음 칸은 손끝이 옆 블록 윗면 위)."""
        v = (getattr(C, "B_DROP_Z", {}) or {}).get(color)
        if isinstance(v, (list, tuple)):
            return float(v[min(self.slot_used[color], len(v) - 1)])
        return v

    def slot_changed(self, frame, sx, sy):
        """(참고용) 칸 자리가 빈 바구니 사진과 달라졌는지. 바닥 색종이와 블록 색이 같아서 확실하진 않음."""
        if self.V.bg_lab is None:
            return None
        lab = cv2.cvtColor(cv2.GaussianBlur(frame, (C.BLUR_K, C.BLUR_K), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        X, Y = self.model.grid_mm(4.0 + C.BLOCK)
        roi = np.hypot(X - sx, Y - sy) <= 10.0
        if not roi.any():
            return None
        d = np.linalg.norm(lab[roi] - self.V.bg_lab[roi], axis=1)
        return float(np.median(d)) > C.B_SLOT_CHECK_TH

    # ------------------------------------------------------------------ 미션
    def worker(self):
        R, V = self.robot, self.V
        while not self.abort.is_set() and self.phase == "RUN":
            if sum(self.done_count.values()) >= 9:
                self.finish("색 블록 9개 모두 넣음")
                return
            R.go_scan(C.GRIP_OPEN)
            frame = self.cam.snapshot()
            blocks = V.detect(frame, "normal")
            with self.lock:
                self.blocks = blocks
            b, plan = self.choose_block(blocks)
            if b is None and any(x.color in C.COLORS for x in blocks):
                # 11/28 12:47: 나무 블록 옆이라 손가락 자리가 없어 2개를 남김 → 옆 블록(나무 등)에 닿아도 되는 방향으로 다시
                #   (나무는 건드려도 감점 아님. 기둥·바구니 벽은 여전히 금지)
                b, plan = self.choose_block(blocks, allow_collide=True)
                if b is not None:
                    self.log(f"  {b.color} ({b.x:.0f},{b.y:.0f}) 옆 블록에 닿을 수 있는 방향으로 집음")
            if b is None:
                colored = [x for x in blocks if x.color in C.COLORS]
                unsure = [x for x in blocks if x.color == "?"]
                if not blocks:
                    self.set_status("NO BLOCK FOUND - retrying  (q to stop)")
                    self.log(f"블록이 하나도 안 보임 — {C.NO_BLOCK_RETRY_SEC}s 뒤 다시 찍음")
                    self.save_scan(frame, blocks, "noblock")
                    if self.abort.wait(C.NO_BLOCK_RETRY_SEC):
                        return
                    continue
                if (unsure or colored) and self.unsure_rescans < C.B_UNSURE_RESCANS:
                    self.unsure_rescans += 1
                    self.log(f"집을 블록 없음 (애매 {len(unsure)}, 색 {len(colored)}) — 다시 찍어 봄 "
                             f"{self.unsure_rescans}/{C.B_UNSURE_RESCANS}")
                    self.save_scan(frame, blocks, "unsure")
                    if self.abort.wait(0.8):
                        return
                    continue
                left = len(colored) + len(unsure)
                self.save_scan(frame, blocks, "end")
                self.finish("남은 건 나무뿐" if left == 0 else f"집을 수 있는 색 블록 없음 (남은 {left}개는 애매하거나 못 집음)")
                return
            self.unsure_rescans = 0
            self.save_scan(frame, blocks, f"{b.color}_pick")
            idx = self.slot_used[b.color]
            sx, sy = arena.basket_slot(b.color, min(idx, 2))
            self.set_status(f"{b.color} ({b.x:.0f},{b.y:.0f}) -> basket {b.color} slot {min(idx, 2) + 1}")
            g_ = getattr(self, "last_grasp", None)
            self.log(f"{b.color} 집기 ({b.x:.1f},{b.y:.1f}) 각도 {b.yaw:.0f}°"
                     + (f" 손목 {g_.roll:+.0f}°" if g_ is not None else "") + f" → {b.color} 바구니 {idx + 1}번 칸")

            # 11/29 13:40: 파랑은 정밀하게(원래 속도), 빨강·초록은 쥔 이동을 빠르게
            # 11/29 14:35: 사용자 요청 — 파랑도 쥔 이동은 빠르게 (놓기 직전 정지·내려가기는 motion.cycle 에서 원래 속도)
            R.fast_hold_scale = getattr(C, "B_FAST_HOLD_SCALE", None)
            R.careful = (b.color == "B")
            ok, why = R.execute_cycle(plan)
            R.fast_hold_scale = None
            R.careful = False
            if not ok:
                self.tries[self.key_of(b)] = self.tries.get(self.key_of(b), 0) + 1
                self.log(f"  집기 실패: {why} (시도 {self.tries[self.key_of(b)]}/{C.MAX_TRIES_PER_BLOCK})")
                continue
            self.slot_used[b.color] += 1          # 확인이 애매해도 같은 칸에 또 떨구지 않음
            R.go_scan(C.GRIP_OPEN)
            if self.abort.is_set():
                return
            frame = self.cam.snapshot()
            after = V.detect(frame, "normal")
            # 11/29 15:37: 성공 판단은 바구니 안(색종이와 같은 색이라 불확실)이 아니라 판 위에 남은 블록으로.
            #   집기 전보다 이 색 블록 수가 줄지 않았으면 → 못 집었거나 떨어뜨림 (밀려서 자리만 바뀐 경우도 실패로 봄)
            n_before = sum(1 for x in blocks if x.color == b.color)
            n_after = sum(1 for x in after if x.color == b.color)
            still = [x for x in after if x.color == b.color and math.hypot(x.x - b.x, x.y - b.y) < 12]
            if still or n_after >= n_before:
                self.slot_used[b.color] -= 1
                self.tries[self.key_of(b)] = self.tries.get(self.key_of(b), 0) + 1
                self.log(f"  판 위 {b.color} 블록 {n_before}개 → {n_after}개 (줄지 않음) → 집기 실패로 보고 다시 시도")
                self.save_scan(frame, after, f"{b.color}_fail")
                continue
            self.done_count[b.color] += 1
            self.log(f"  넣음 ({b.color} {self.done_count[b.color]}/3) — 판 위 {b.color} {n_before}개 → {n_after}개")
            self.save_scan(frame, after, f"{b.color}_after")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="가짜 로봇 (카메라는 진짜)")
    ap.add_argument("--sim", action="store_true", help="카메라·로봇 모두 가상")
    ap.add_argument("--cam", type=int, default=None)
    args = ap.parse_args()
    MissionB(args).run()


if __name__ == "__main__":
    main()
