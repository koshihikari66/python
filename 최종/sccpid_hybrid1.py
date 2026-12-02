"""2축(yaw/pitch) 서보 컨트롤러 — 축별 독립 PD 제어 + 서보 각도 추정 모델."""

import math
import time

import pigpio

# ── 핀 / PWM 설정 ───────────────────────────────────────────
YAW_PIN = 23
PITCH_PIN = 15

PW_MIN, PW_MID, PW_MAX = 500, 1500, 2500  # 펄스폭 [us]

YAW_MIN, YAW_MAX = 0, 180
PITCH_MIN, PITCH_MAX = 90, 180


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _angle_to_pw(angle_deg: float) -> int:
    pw = PW_MID + (angle_deg - 90) / 180.0 * (PW_MAX - PW_MIN)
    return int(_clamp(pw, PW_MIN, PW_MAX))


def _step_toward(current: float, target: float, max_speed: float, dt: float) -> float:
    """최대 각속도로 제한해 target 쪽으로 한 스텝 이동."""
    max_step = max_speed * dt
    diff = target - current
    if abs(diff) <= max_step:
        return target
    return current + math.copysign(max_step, diff)


def _step_toward_tau(
    current: float, target: float, tau: float, max_speed: float, dt: float
) -> float:
    """1차 지연(τ) + 슬루율 제한. τ <= 0이면 선형 속도제한 모델로 대체."""
    if tau <= 1e-6:
        return _step_toward(current, target, max_speed, dt)
    step = (target - current) * (1.0 - math.exp(-dt / tau))
    max_step = max_speed * dt
    return current + _clamp(step, -max_step, max_step)


class PIDController:
    """단일 축 PD 컨트롤러 (I 게인 없음). D항 상태가 축마다 달라 축별로 생성한다."""

    def __init__(
        self,
        kp: float,
        kd: float,
        dt: float = 1 / 30,
        output_limit: float = 2.0,
        deadband: float = 1.0,
    ):
        self.kp = kp
        self.kd = kd
        self.dt = dt
        self.output_limit = output_limit
        self.deadband = deadband
        self._prev_error = 0.0

    def compute(
        self, error: float, velocity: float = 0.0, use_d: bool = True
    ) -> float:
        if abs(error) < self.deadband:
            error = 0.0

        p = self.kp * error
        if not use_d:
            d = 0.0
        elif abs(velocity) > 1e-6:
            d = -self.kd * velocity  # 칼만 속도 추정값이 있으면 이것을 사용
        else:
            d = self.kd * (error - self._prev_error) / self.dt

        self._prev_error = error
        return _clamp(p + d, -self.output_limit, self.output_limit)

    def reset(self):
        self._prev_error = 0.0


class ServoController:
    """yaw/pitch가 각각 독립된 PD 게인을 갖는 2축 서보 컨트롤러.

    서보 각도 추정 모델:
      - yaw  : 최대 각속도 제한 선형 모델
      - pitch: pitch_use_tau=False -> yaw와 같은 선형 모델
               pitch_use_tau=True  -> 1차 지연(τ) + 슬루율 제한 모델
    """

    def __init__(
        self,
        yaw_pin: int = YAW_PIN,
        pitch_pin: int = PITCH_PIN,
        yaw_kp: float = 1.1,
        yaw_kd: float = 0.011,
        yaw_output_limit: float = 4.0,
        yaw_deadband: float = 2.0,
        pitch_kp: float = 1.1,
        pitch_kd: float = 0.011,
        pitch_output_limit: float = 4.0,
        pitch_deadband: float = 2.0,
        dt: float = 1 / 30,
        yaw_max_speed: float = 180.0,
        pitch_max_speed: float = 90.0,
        pitch_use_tau: bool = False,
        pitch_tau: float = 0.07,
        home_step_deg: float = 5.0,
        home_step_delay: float = 0.06,
    ):
        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError(
                "pigpiod가 실행 중이 아닙니다. 'sudo pigpiod'를 먼저 실행하세요."
            )

        self.yaw_pin = yaw_pin
        self.pitch_pin = pitch_pin
        self.dt = dt
        self.yaw_max_speed = max(1e-6, yaw_max_speed)
        self.pitch_max_speed = max(1e-6, pitch_max_speed)
        self.pitch_use_tau = pitch_use_tau
        self.pitch_tau = pitch_tau
        self.home_step_deg = home_step_deg
        self.home_step_delay = home_step_delay

        # 추정 각도(yaw_angle, pitch_angle)와 마지막 명령 각도
        self.yaw_angle = self.pitch_angle = 90.0
        self.yaw_cmd_angle = self.pitch_cmd_angle = 90.0

        self.yaw_pid = PIDController(
            yaw_kp, yaw_kd, dt, yaw_output_limit, yaw_deadband
        )
        self.pitch_pid = PIDController(
            pitch_kp, pitch_kd, dt, pitch_output_limit, pitch_deadband
        )

        self._write_yaw_cmd(90.0)
        self._write_pitch_cmd(90.0)
        time.sleep(0.5)

    # ── 서보 출력 ────────────────────────────────────────────
    def _write_yaw_cmd(self, angle_deg: float):
        self.yaw_cmd_angle = _clamp(angle_deg, YAW_MIN, YAW_MAX)
        self.pi.set_servo_pulsewidth(
            self.yaw_pin, _angle_to_pw(self.yaw_cmd_angle)
        )

    def _write_pitch_cmd(self, angle_deg: float):
        self.pitch_cmd_angle = _clamp(angle_deg, PITCH_MIN, PITCH_MAX)
        self.pi.set_servo_pulsewidth(
            self.pitch_pin, _angle_to_pw(self.pitch_cmd_angle)
        )

    def _update_servo_position(self):
        """명령각을 따라가는 서보의 실제 각도를 모델로 추정한다."""
        self.yaw_angle = _step_toward(
            self.yaw_angle, self.yaw_cmd_angle, self.yaw_max_speed, self.dt
        )
        if self.pitch_use_tau:
            self.pitch_angle = _step_toward_tau(
                self.pitch_angle, self.pitch_cmd_angle,
                self.pitch_tau, self.pitch_max_speed, self.dt,
            )
        else:
            self.pitch_angle = _step_toward(
                self.pitch_angle, self.pitch_cmd_angle,
                self.pitch_max_speed, self.dt,
            )

    # ── 제어 ─────────────────────────────────────────────────
    def move(
        self,
        yaw_err: float,
        pitch_err: float,
        vx_kalman: float = 0.0,
        vy_kalman: float = 0.0,
        use_d: bool = True,
    ):
        """각도 오차를 받아 PD 출력만큼 명령각을 갱신한다."""
        yaw_delta = self.yaw_pid.compute(yaw_err, vx_kalman, use_d)
        pitch_delta = self.pitch_pid.compute(pitch_err, vy_kalman, use_d)

        self._write_yaw_cmd(self.yaw_angle - yaw_delta)
        self._write_pitch_cmd(self.pitch_angle + pitch_delta)
        self._update_servo_position()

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
        self.yaw_pid.reset()
        self.pitch_pid.reset()

        self._write_yaw_cmd(90.0)
        self._write_pitch_cmd(90.0)
        self.yaw_angle = self.pitch_angle = 90.0

    def stop(self):
        """중앙으로 복귀한 뒤 PWM을 끄고 pigpio를 종료한다."""
        self._ramp_to(90.0, 90.0, self.home_step_deg, self.home_step_delay)
        self.center()
        time.sleep(1)

        self.pi.set_servo_pulsewidth(self.yaw_pin, 0)
        self.pi.set_servo_pulsewidth(self.pitch_pin, 0)
        self.pi.stop()
