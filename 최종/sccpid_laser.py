"""2축(yaw/pitch) 서보 컨트롤러 — move-wait-settle 방식.

측정 → 필요한 만큼 한 번에 이동 → 정착할 때까지 대기 → 재측정.
매 프레임 보정을 누적하지 않으므로 오버슈트 없이 조준하는 것이 목표이다.
"""

import math
import time

import pigpio

# ── 핀 / PWM 설정 ───────────────────────────────────────────
YAW_PIN = 23
PITCH_PIN = 15

PW_MIN, PW_MID, PW_MAX = 500, 1500, 2500  # 펄스폭 [us]

YAW_MIN, YAW_MAX = 0, 180
PITCH_MIN, PITCH_MAX = 0, 180


class PIDController:
    """단일 축 컨트롤러 (현재는 kp만 쓰는 P 전용).

    move-wait-settle에서는 D항(속도 기반 감쇠)이 필요 없어 kd=0, use_d=False로 쓴다.
    kd/velocity/use_d는 나중에 다시 켤 수 있도록 남겨둔 인자이다.
    """

    def __init__(
        self,
        kp: float,
        kd: float = 0.0,
        output_limit: float = 2.0,
        deadband: float = 1.0,
    ):
        self.kp = kp
        self.kd = kd
        self.output_limit = output_limit
        self.deadband = deadband

    def compute(
        self, error: float, velocity: float = 0.0, use_d: bool = False
    ) -> float:
        if abs(error) < self.deadband:
            return 0.0

        p = self.kp * error
        d = -self.kd * velocity if use_d else 0.0
        return max(-self.output_limit, min(self.output_limit, p + d))


class ServoController:
    """yaw/pitch 공통 설정을 쓰는 2축 서보 컨트롤러.

    서보의 현재 각도(yaw_angle, pitch_angle)는 이동 대기 시간이 끝나면
    명령 각도와 같다고 보고 동기화한다.
    """

    def __init__(
        self,
        yaw_pin: int = YAW_PIN,
        pitch_pin: int = PITCH_PIN,
        kp: float = 1.0,
        kd: float = 0.0,
        output_limit: float = 4.0,
        deadband: float = 0.5,
        max_speed: float = 90.0,
        home_step_deg: float = 5.0,
        home_step_delay: float = 0.06,
        settle_margin: float = 1.5,
        settle_min_delay: float = 0.05,
        dwell_frames: int = 8,
        settle_time: float | None = None,
    ):
        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError(
                "pigpiod가 실행 중이 아닙니다. 'sudo pigpiod'를 먼저 실행하세요."
            )

        self.yaw_pin = yaw_pin
        self.pitch_pin = pitch_pin
        self.max_speed = max(1e-6, max_speed)
        self.home_step_deg = home_step_deg
        self.home_step_delay = home_step_delay

        # 현재 각도 추정값과 마지막 명령 각도
        self.yaw_angle = self.yaw_cmd_angle = 90.0
        self.pitch_angle = self.pitch_cmd_angle = 30.0

        # move-wait-settle 설정
        #   settle_margin   : 최대 각속도 기준 예상 정지시간에 곱하는 안전계수
        #   settle_min_delay: 서보 관성/기구 유격을 흡수하는 최소 대기시간 [s]
        #   settle_time     : 지정하면 이동각과 무관하게 항상 이 시간[s]만 대기 (None이면 자동 계산)
        #   dwell_frames    : 데드밴드 안에 이 프레임 수만큼 연속으로 머물면 "조준 완료"
        self.settle_margin = settle_margin
        self.settle_min_delay = settle_min_delay
        self.settle_time = settle_time
        self.dwell_frames = dwell_frames

        # 비동기 settle 상태: sleep으로 루프를 막지 않고 "다음 명령 가능 시각"만 기록한다.
        self._busy_until = 0.0
        self._pending_settle = False

        # 게인은 공통이지만 축별로 인스턴스를 따로 둔다.
        self.yaw_pid = PIDController(kp, kd, output_limit, deadband)
        self.pitch_pid = PIDController(kp, kd, output_limit, deadband)

        self._write_yaw_cmd(90.0)
        self._write_pitch_cmd(30.0)
        time.sleep(0.5)

    # ── PWM 출력 ─────────────────────────────────────────────
    @staticmethod
    def _clamp(value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    @staticmethod
    def _angle_to_pw(angle_deg: float) -> int:
        pw = PW_MID + (angle_deg - 90) / 180.0 * (PW_MAX - PW_MIN)
        return int(max(PW_MIN, min(PW_MAX, pw)))

    def _write_yaw_cmd(self, angle_deg: float):
        self.yaw_cmd_angle = self._clamp(angle_deg, YAW_MIN, YAW_MAX)
        self.pi.set_servo_pulsewidth(
            self.yaw_pin, self._angle_to_pw(self.yaw_cmd_angle)
        )

    def _write_pitch_cmd(self, angle_deg: float):
        self.pitch_cmd_angle = self._clamp(angle_deg, PITCH_MIN, PITCH_MAX)
        self.pi.set_servo_pulsewidth(
            self.pitch_pin, self._angle_to_pw(self.pitch_cmd_angle)
        )

    # ── settle (비동기 대기) ─────────────────────────────────
    def _start_settle(self, yaw_delta: float, pitch_delta: float):
        """이동 완료 예정 시각만 기록한다 (sleep 없음).

        sleep하지 않으므로 카메라 캡처/웹 스트림은 계속 갱신되고,
        busy 동안 aim_step()은 새 명령을 보내지 않는다.
        """
        if self.settle_time is not None:
            wait = float(self.settle_time)
        else:
            max_delta = max(abs(yaw_delta), abs(pitch_delta))
            wait = max_delta / self.max_speed * self.settle_margin + self.settle_min_delay

        self._busy_until = time.monotonic() + max(0.0, wait)
        self._pending_settle = True

    def _finish_settle_if_ready(self):
        """대기가 끝났으면 현재 각도를 명령 각도와 동기화한다."""
        if not self._pending_settle or time.monotonic() < self._busy_until:
            return

        self.yaw_angle = self.yaw_cmd_angle
        self.pitch_angle = self.pitch_cmd_angle
        self._pending_settle = False

    def is_busy(self) -> bool:
        """모터가 settle 대기 중이면 True."""
        self._finish_settle_if_ready()
        return self._pending_settle

    # ── 조준 ─────────────────────────────────────────────────
    def aim_step(
        self,
        yaw_err: float,
        pitch_err: float,
        vx_kalman: float = 0.0,
        vy_kalman: float = 0.0,
        use_d: bool = False,
    ) -> bool | None:
        """한 번 측정 → 필요하면 한 번 이동 명령.

        반환값:
          None  : 이전 이동의 settle이 아직 끝나지 않음 (새 명령 없음)
          True  : 두 축 모두 데드밴드 안 (명령 없음)
          False : 이번 호출에서 새 이동 명령을 보냄

        dwell(연속 정렬) 카운트는 호출하는 쪽에서 한다.
        """
        if self.is_busy():
            return None

        yaw_delta = self.yaw_pid.compute(yaw_err, vx_kalman, use_d)
        pitch_delta = self.pitch_pid.compute(pitch_err, vy_kalman, use_d)

        if yaw_delta == 0.0 and pitch_delta == 0.0:
            return True

        self._write_yaw_cmd(self.yaw_angle - yaw_delta)
        self._write_pitch_cmd(self.pitch_angle + pitch_delta)
        self._start_settle(yaw_delta, pitch_delta)
        return False

    # ── 복귀 / 종료 ──────────────────────────────────────────
    def _ramp_to(self, target_yaw: float, target_pitch: float,
                 step_deg: float, step_delay: float):
        """현재 명령각에서 목표각까지 선형으로 천천히 이동."""
        start_yaw = self.yaw_cmd_angle
        start_pitch = self.pitch_cmd_angle

        dist = max(abs(target_yaw - start_yaw), abs(target_pitch - start_pitch))
        if dist < 1e-6:
            return

        steps = max(1, math.ceil(dist / step_deg))
        for i in range(1, steps + 1):
            frac = i / steps
            self._write_yaw_cmd(start_yaw + (target_yaw - start_yaw) * frac)
            self._write_pitch_cmd(start_pitch + (target_pitch - start_pitch) * frac)
            time.sleep(step_delay)

    def center(self):
        self._write_yaw_cmd(90.0)
        self._write_pitch_cmd(90.0)
        self.yaw_angle = self.pitch_angle = 90.0

    def stop(self):
        """중앙으로 복귀한 뒤 PWM을 끄고 pigpio를 종료한다."""
        self._ramp_to(90.0, 90.0, self.home_step_deg, self.home_step_delay)
        self.center()
        time.sleep(1)

        self.pi.set_servo_pulsewidth(self.yaw_pin, 0)  # 0 = 출력 정지
        self.pi.set_servo_pulsewidth(self.pitch_pin, 0)
        self.pi.stop()
