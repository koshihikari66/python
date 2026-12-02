"""
lasermotor_blue.py — 파란색 레이저/LED 추적 → 2축 서보 조준 (move-wait-settle)

  검출      : 파란색 HSV 마스크
  폴백      : HSV 실패 시 Lucas-Kanade 광학흐름 (2B-G-R 채널)
  추정      : 월드 각도 공간의 등가속 칼만 필터
  제어      : 측정 → 1회 이동 명령 → 서보 정착까지 대기 → 재측정
              (대기 중에는 모터 명령을 보내지 않고 영상만 계속 갱신)
  LOCK      : 두 축이 데드밴드 안에 DWELL_FRAMES 연속 들어오면 조준 완료
  스트리밍  : http://<라즈베리파이IP>:5000 (카메라 + HSV 마스크 좌우 표시)
  시작      : 콘솔에서 'start' 입력 (그 전에는 미리보기만 동작)

카메라가 점유돼 있으면: sudo fuser -k /dev/video2
"""

import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify

import xy2angle1
from angle_logger import AngleLogger
from sccpid_laser import ServoController

# ── 서보 파라미터 (yaw/pitch 공통) ───────────────────────────
PID_KP = 0.4
PID_KD = 0.0
PID_OUTPUT_LIMIT = 4.0
PID_DEADBAND = 0.5
SERVO_MAX_SPEED = 180.0

HOME_STEP_DEG = 6.0
HOME_STEP_DELAY = 0.1

# 이동 후 대기 설정
SETTLE_MARGIN = 1.5
SETTLE_MIN_DELAY = 0.05
SETTLE_TIME = 0.3     # [s] None이면 이동각/속도로 자동 계산

DWELL_FRAMES = 8      # 두 축이 데드밴드 안에 연속으로 이 프레임 수 들어오면 LOCK

servo = ServoController(
    kp=PID_KP,
    kd=PID_KD,
    output_limit=PID_OUTPUT_LIMIT,
    deadband=PID_DEADBAND,
    max_speed=SERVO_MAX_SPEED,
    home_step_deg=HOME_STEP_DEG,
    home_step_delay=HOME_STEP_DELAY,
    settle_margin=SETTLE_MARGIN,
    settle_min_delay=SETTLE_MIN_DELAY,
    dwell_frames=DWELL_FRAMES,
    settle_time=SETTLE_TIME,
)

# ── 카메라 / 검출 파라미터 ───────────────────────────────────
CAM_ID = 0
WIDTH = 640
HEIGHT = 480
CAM_FPS = 30

# 파란색 HSV 범위 (OpenCV H: 0~180)
HSV_BLUE = ((110, 80, 80), (125, 255, 255))

MIN_AREA = 1
MAX_AREA = 500

_DILATE_KERNEL = np.ones((3, 3), np.uint8)
# 2B-G-R 채널 변환 행렬 (OpenCV 채널 순서가 BGR이므로 [2, -1, -1])
_BLUE_TRANSFORM = np.array([[2.0, -1.0, -1.0]], dtype=np.float32)

# ── 칼만 필터 / 예측 파라미터 ────────────────────────────────
KF_DT = 1 / 30
KF_POS_NOISE = 5e-4
KF_VEL_NOISE = 0.8
KF_ACC_NOISE = 0.1
KF_MEAS_NOISE = 0.3
KF_MAX_MISSING = 5            # 검출 실패 허용 프레임 수

# 0.0=현재 프레임 보정값만, 1.0=N_PREDICT 프레임 앞 예측값만 (0~1)
BLEND_ALPHA = 0
N_PREDICT = 0
# 재검출 직후 서보 명령이 튀지 않도록 서서히 키우는 프레임 수 (권장 2~4)
REDETECT_RAMP_FRAMES = 2

# ── 광학흐름 파라미터 ────────────────────────────────────────
LK_PARAMS = dict(
    winSize=(11, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)
OF_MEAS_NOISE_SCALE = 3.0  # OF 측정을 칼만에 넘길 때 노이즈 배율 (1.0=HSV와 동일 신뢰)
OF_MIN_BLUE = 14           # 추적 위치의 2B-G-R 평균이 이보다 작으면 드리프트로 판단
FB_MAX_ERR = 4.0           # Forward-Backward 허용 오차 [px]

# ── 영상 스트리밍 파라미터 ───────────────────────────────────
STREAM_WIDTH = 960         # 카메라(480) + HSV 마스크(480) 좌우 배치
STREAM_HEIGHT = 360
STREAM_FPS = 25.0          # 표시 전용 FPS (추적/제어와 독립)
STREAM_JPEG_QUALITY = 55   # 낮을수록 CPU/네트워크 부하 감소


# ════════════════════════════════════════════════════════════
# 웹 스트리밍
#   메인 루프는 최신 프레임 1장만 넘기고, resize + JPEG 인코딩은 별도 스레드가 한다.
#   큐를 쌓지 않고 최신 1장만 유지하므로 네트워크가 느려도 화면이 뒤처지지 않는다.
# ════════════════════════════════════════════════════════════
app = Flask(__name__)

_raw_frame_cond = threading.Condition()
_latest_raw_frame = None
_raw_frame_seq = -1

_jpeg_cond = threading.Condition()
_latest_jpeg = None
_jpeg_seq = -1

_stream_stop = threading.Event()
_stream_enabled = threading.Event()
_stream_enabled.set()  # 기본 ON (start 전에도 미리보기 표시)


def _submit_stream_frame(frame: np.ndarray):
    """스트리밍이 ON일 때만 최신 프레임을 인코더 스레드에 넘긴다."""
    global _latest_raw_frame, _raw_frame_seq

    if not _stream_enabled.is_set():
        return
    with _raw_frame_cond:
        _latest_raw_frame = frame
        _raw_frame_seq += 1
        _raw_frame_cond.notify()


def _stream_encoder_loop():
    """resize + JPEG 인코딩 전용 스레드. 항상 가장 최신 프레임만 처리한다."""
    global _latest_jpeg, _jpeg_seq

    last_seq = -1
    min_interval = 1.0 / max(STREAM_FPS, 1.0)
    next_encode_t = 0.0

    while not _stream_stop.is_set():
        with _raw_frame_cond:
            _raw_frame_cond.wait_for(
                lambda: _stream_stop.is_set()
                or (_stream_enabled.is_set() and _raw_frame_seq != last_seq),
                timeout=0.5,
            )
            if _stream_stop.is_set():
                break
            if not _stream_enabled.is_set():
                continue
            frame, seq = _latest_raw_frame, _raw_frame_seq

        if frame is None:
            continue

        # 표시 FPS 제한. 기다리는 동안 더 최신 프레임이 들어오면 교체한다.
        wait = next_encode_t - time.monotonic()
        if wait > 0:
            if _stream_stop.wait(wait):
                break
            with _raw_frame_cond:
                if _raw_frame_seq != seq:
                    frame, seq = _latest_raw_frame, _raw_frame_seq

        if frame is None or not _stream_enabled.is_set():
            last_seq = seq
            continue

        resized = cv2.resize(
            frame, (STREAM_WIDTH, STREAM_HEIGHT), interpolation=cv2.INTER_AREA
        )
        ok, buf = cv2.imencode(
            ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY]
        )
        if ok:
            with _jpeg_cond:
                _latest_jpeg = buf.tobytes()
                _jpeg_seq += 1
                _jpeg_cond.notify_all()

        last_seq = seq
        next_encode_t = time.monotonic() + min_interval


def _mjpeg_generator():
    """새 JPEG가 생길 때만 최신 1장을 전송한다."""
    last_seq = _jpeg_seq

    while _stream_enabled.is_set():
        with _jpeg_cond:
            _jpeg_cond.wait_for(
                lambda: _stream_stop.is_set()
                or not _stream_enabled.is_set()
                or _jpeg_seq != last_seq,
                timeout=1.0,
            )
            if _stream_stop.is_set() or not _stream_enabled.is_set():
                return
            jpeg, seq = _latest_jpeg, _jpeg_seq

        if jpeg is None:
            continue

        last_seq = seq
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n'
            b'Cache-Control: no-cache\r\n\r\n' + jpeg + b'\r\n'
        )


@app.route('/video')
def video_feed():
    if not _stream_enabled.is_set():
        return ('stream off', 503)
    return Response(
        _mjpeg_generator(),
        mimetype='multipart/x-mixed-replace; boundary=frame',
        headers={
            'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
            'Pragma': 'no-cache',
        },
    )


@app.post('/stream/on')
def stream_on():
    _stream_enabled.set()
    with _raw_frame_cond:
        _raw_frame_cond.notify_all()
    return jsonify(enabled=True)


@app.post('/stream/off')
def stream_off():
    global _latest_raw_frame, _latest_jpeg

    _stream_enabled.clear()
    with _raw_frame_cond:
        _latest_raw_frame = None
        _raw_frame_cond.notify_all()
    with _jpeg_cond:
        _latest_jpeg = None
        _jpeg_cond.notify_all()
    return jsonify(enabled=False)


@app.route('/')
def index():
    return r'''
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Camera Preview</title>
  <style>
    body { font-family: sans-serif; margin: 18px; background: #111; color: #eee; }
    button { font-size: 16px; padding: 9px 16px; margin-right: 8px; }
    #state { margin-left: 8px; font-weight: 700; }
    img { display: block; max-width: 100%; margin-top: 16px; border: 1px solid #444; }
  </style>
</head>
<body>
  <button onclick="setStream(true)">카메라 ON</button>
  <button onclick="setStream(false)">카메라 OFF</button>
  <span id="state">ON</span>
  <img id="cam" src="/video">
<script>
async function setStream(on) {
  await fetch(on ? '/stream/on' : '/stream/off', {method: 'POST'});
  const img = document.getElementById('cam');
  document.getElementById('state').textContent = on ? 'ON' : 'OFF';
  if (on) {
    img.style.display = 'block';
    img.src = '/video?t=' + Date.now();
  } else {
    img.src = '';
    img.style.display = 'none';
  }
}
</script>
</body>
</html>
'''


# ════════════════════════════════════════════════════════════
# 등가속 칼만 필터 (월드 각도 공간)
# ════════════════════════════════════════════════════════════
class LEDTrackerCA:
    """
    상태 벡터: [yaw_w, pitch_w, ω_yaw, ω_pitch, α_yaw, α_pitch]
    측정 벡터: [yaw_w, pitch_w]

    월드 각도 = 현재 서보 각도 + 픽셀→상대각도(xy2angle1).
    픽셀이 아닌 월드 각도 공간에서 추적하므로 카메라(서보)가 움직여도
    정지한 타겟의 상태값이 변하지 않는다.

    update()와 predict_only()는 모두 correction과 n_predict 프레임 앞 예측을
    blend_alpha로 섞어 반환한다 (둘 사이를 오갈 때 타겟 위치가 튀지 않게 함).
    반환값: (yaw_w, pitch_w, ω_yaw, ω_pitch) [deg, deg, deg/s, deg/s]
    """

    def __init__(self, dt, pos_noise, vel_noise, acc_noise, meas_noise,
                 max_missing, blend_alpha, n_predict):
        self.kf = cv2.KalmanFilter(6, 2)
        self.initialized = False
        self.max_missing = max_missing
        self.miss_count = 0
        self.blend_alpha = blend_alpha
        self.n_predict = n_predict
        self._was_missing = False  # 복귀 첫 프레임의 이중 predict 방지

        dt2 = 0.5 * dt ** 2
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0, dt2, 0],
            [0, 1, 0, dt, 0, dt2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)

        self.kf.measurementMatrix = np.zeros((2, 6), dtype=np.float32)
        self.kf.measurementMatrix[0, 0] = 1.0
        self.kf.measurementMatrix[1, 1] = 1.0

        self.kf.processNoiseCov = np.diag([
            pos_noise, pos_noise,
            vel_noise, vel_noise,
            acc_noise, acc_noise,
        ]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * meas_noise
        self.kf.errorCovPost = np.eye(6, dtype=np.float32)

    def update(self, yaw_world: float, pitch_world: float, noise_scale: float = 1.0):
        """월드 각도 측정값으로 predict → correct. noise_scale>1이면 측정을 덜 신뢰."""
        measurement = np.array([[yaw_world], [pitch_world]], dtype=np.float32)

        if not self.initialized:
            self.kf.statePost = np.array(
                [[yaw_world], [pitch_world], [0.], [0.], [0.], [0.]],
                dtype=np.float32,
            )
            self.initialized = True
            self._was_missing = False

        self.miss_count = 0

        # 복귀 첫 프레임은 predict_only()에서 이미 상태를 예측해 뒀으므로 predict 생략
        if not self._was_missing:
            self.kf.predict()
        self._was_missing = False

        base_noise = self.kf.measurementNoiseCov.copy()
        self.kf.measurementNoiseCov = base_noise * noise_scale
        corrected = self.kf.correct(measurement)
        self.kf.measurementNoiseCov = base_noise

        # n_predict 프레임 앞을 예측한 뒤 필터 상태를 원래대로 되돌린다
        next_pred = None
        if self.blend_alpha > 0:
            snapshot = (
                self.kf.statePost.copy(), self.kf.errorCovPost.copy(),
                self.kf.statePre.copy(), self.kf.errorCovPre.copy(),
            )
            next_pred = corrected
            for _ in range(self.n_predict):
                next_pred = self.kf.predict()
            (self.kf.statePost, self.kf.errorCovPost,
             self.kf.statePre, self.kf.errorCovPre) = snapshot

        # 주의: corrected는 위 predict/복원 이후에 읽는다 (읽는 시점을 바꾸면 결과가 달라진다)
        yaw, pitch = corrected[0, 0], corrected[1, 0]
        if next_pred is not None:
            a = self.blend_alpha
            yaw = (1 - a) * yaw + a * next_pred[0, 0]
            pitch = (1 - a) * pitch + a * next_pred[1, 0]

        return yaw, pitch, corrected[2, 0], corrected[3, 0]

    def predict_only(self):
        """검출 실패 시 예측만 수행. max_missing 초과 시 초기화하고 None 반환."""
        self.miss_count += 1
        if self.miss_count > self.max_missing:
            self.reset()
            return None

        predicted = self.kf.predict()
        # 연속 miss 시 예측이 이어지도록 post 상태를 pre로 덮어쓴다
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self._was_missing = True

        # 이미 1회 predict 했으므로 n_predict-1 스텝만 더 예측
        next_pred = None
        if self.blend_alpha > 0 and self.n_predict > 1:
            state_snap = self.kf.statePost.copy()
            cov_snap = self.kf.errorCovPost.copy()

            next_pred = predicted
            for _ in range(self.n_predict - 1):
                next_pred = self.kf.predict()

            self.kf.statePost = state_snap
            self.kf.errorCovPost = cov_snap

        # 주의: predicted도 위 predict/복원 이후에 읽는다 (update()와 동일한 이유)
        yaw, pitch = predicted[0, 0], predicted[1, 0]
        if next_pred is not None:
            a = self.blend_alpha
            yaw = (1 - a) * yaw + a * next_pred[0, 0]
            pitch = (1 - a) * pitch + a * next_pred[1, 0]

        return yaw, pitch, predicted[2, 0], predicted[3, 0]

    def reset(self):
        self.initialized = False
        self.miss_count = 0
        self._was_missing = False


# ════════════════════════════════════════════════════════════
# 검출 / 추적 / 표시
# ════════════════════════════════════════════════════════════
def make_blue_mask(frame: np.ndarray) -> np.ndarray:
    """파란색 HSV binary mask (dilate 적용)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, *HSV_BLUE)
    return cv2.dilate(mask, _DILATE_KERNEL, iterations=1)


def detect_blue_led(mask: np.ndarray):
    """
    마스크에서 파란색 타겟 중심 (u, v)를 반환한다. 없으면 None.
    MIN_AREA~MAX_AREA 안에서 면적이 가장 큰 컨투어를 선택한다.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best, best_area = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if MIN_AREA <= area <= MAX_AREA and area > best_area:
            best, best_area = c, area

    if best is None:
        return None

    m = cv2.moments(best)
    if m["m00"] == 0:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def _optical_flow_track(prev_ch: np.ndarray, cur_ch: np.ndarray, point: np.ndarray):
    """
    LK 광학흐름으로 point(1,1,2)를 추적한다 (2B-G-R 채널).
    forward-backward 오차와 추적 위치 밝기 검사를 통과하면 새 위치(1,1,2), 아니면 None.
    """
    new_pt, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_ch, cur_ch, point, None, **LK_PARAMS
    )
    if status is None or status[0, 0] != 1:
        return None

    back_pt, status_b, _ = cv2.calcOpticalFlowPyrLK(
        cur_ch, prev_ch, new_pt, None, **LK_PARAMS
    )
    if status_b is None or status_b[0, 0] != 1:
        return None
    if np.linalg.norm(point[0, 0] - back_pt[0, 0]) > FB_MAX_ERR:
        return None

    x = int(round(new_pt[0, 0, 0]))
    y = int(round(new_pt[0, 0, 1]))
    patch = cur_ch[max(0, y - 8):min(HEIGHT, y + 8), max(0, x - 8):min(WIDTH, x + 8)]
    if patch.size == 0 or float(patch.mean()) < OF_MIN_BLUE:
        return None
    return new_pt


def draw_results(frame: np.ndarray, prediction, of_active: bool = False):
    """
    주점에 조준 마커와 ±5° 정사각형을 그린다.
    HSV 검출: 흰 마커 + 'HSV' / OF 추적: 노란 마커 + 'OF' / 추적 없음: 회색 마커 + 'LOST'
    """
    vis = frame.copy()
    pcx = int(xy2angle1.getcx())
    pcy = int(xy2angle1.getcy())

    half = int(round(xy2angle1.getfx() * np.tan(np.radians(5.0))))
    cv2.rectangle(vis, (pcx - half, pcy - half), (pcx + half, pcy + half),
                  (0, 220, 220), 1, cv2.LINE_AA)

    if prediction is None:
        marker_color, label, label_color = (120, 120, 120), "LOST", (120, 120, 120)
    elif of_active:
        marker_color, label, label_color = (0, 220, 255), "OF", (0, 220, 255)
    else:
        marker_color, label, label_color = (255, 255, 255), "HSV", (100, 255, 100)

    cv2.drawMarker(vis, (pcx, pcy), marker_color, cv2.MARKER_CROSS,
                   markerSize=15, thickness=1, line_type=cv2.LINE_AA)
    cv2.putText(vis, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                label_color, 2, cv2.LINE_AA)
    return vis


def _draw_servo_status(vis: np.ndarray, busy: bool, locked: bool, dwell_count: int):
    """서보 상태(이동 중 / LOCK / 정렬 진행도)를 화면에 표시한다."""
    if busy:
        text, scale, color = "MOTOR MOVING / WAIT", 0.65, (0, 165, 255)
    elif locked:
        text, scale, color = "LOCK", 0.75, (0, 255, 0)
    else:
        text, scale, color = f"ALIGN {dwell_count}/{DWELL_FRAMES}", 0.65, (255, 255, 255)
    cv2.putText(vis, text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 2, cv2.LINE_AA)


def _compose_preview(vis: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """카메라 화면과 HSV 마스크를 좌우로 붙여 STREAM_WIDTH x STREAM_HEIGHT 이미지를 만든다."""
    size = (STREAM_WIDTH // 2, STREAM_HEIGHT)

    camera_panel = cv2.resize(vis, size, interpolation=cv2.INTER_AREA)
    mask_panel = cv2.resize(
        cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), size,
        interpolation=cv2.INTER_NEAREST,
    )

    cv2.putText(camera_panel, "CAMERA", (350, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(mask_panel, "HSV MASK", (330, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return np.hstack((camera_panel, mask_panel))


def _start_command_loop(start_event: threading.Event, stop_event: threading.Event):
    """input()이 카메라 루프를 막지 않도록 'start' 명령을 별도 스레드에서 받는다."""
    while not start_event.is_set() and not stop_event.is_set():
        try:
            cmd = input("트래킹을 시작하려면 'start' 입력 후 Enter: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return

        if cmd == 'start':
            start_event.set()
            return
        print("  'start'를 입력해야 트래킹이 시작됩니다.")


# ════════════════════════════════════════════════════════════
# 메인 루프
# ════════════════════════════════════════════════════════════
def main():
    cap = cv2.VideoCapture(CAM_ID, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.set(cv2.CAP_PROP_EXPOSURE, 255)
    cap.set(cv2.CAP_PROP_GAIN, 0)

    if not cap.isOpened():
        print('카메라를 열 수 없습니다.')
        return

    tracking_start = threading.Event()
    input_stop = threading.Event()
    threading.Thread(
        target=_start_command_loop,
        args=(tracking_start, input_stop),
        name='start-command',
        daemon=True,
    ).start()

    print('서보 초기화 완료 (yaw=90°, pitch=30°).')
    print('start 전에도 웹 카메라 미리보기는 동작합니다.')
    print('웹의 카메라 OFF 버튼을 누르면 draw/resize/JPEG/전송 작업을 중단합니다.')

    tracker = None
    logger = None
    tracking_active = False

    next_stream_t = 0.0
    stream_period = 1.0 / max(STREAM_FPS, 1.0)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('프레임 읽기 실패')
                break

            # 카메라가 180° 회전 설치돼 있으므로 이후 모든 처리 전에 정방향으로 복원
            frame = cv2.rotate(frame, cv2.ROTATE_180)

            # ── start 전: 미리보기만 (추적/PID/로거 없음) ─────────
            if not tracking_active:
                if _stream_enabled.is_set():
                    now = time.monotonic()
                    if now >= next_stream_t:
                        _submit_stream_frame(frame)
                        next_stream_t = now + stream_period

                if not tracking_start.is_set():
                    continue

                tracker = LEDTrackerCA(
                    dt=KF_DT,
                    pos_noise=KF_POS_NOISE,
                    vel_noise=KF_VEL_NOISE,
                    acc_noise=KF_ACC_NOISE,
                    meas_noise=KF_MEAS_NOISE,
                    max_missing=KF_MAX_MISSING,
                    blend_alpha=BLEND_ALPHA,
                    n_predict=N_PREDICT,
                )
                logger = AngleLogger('/home/pi/angle_log.csv')  # start 이후에만 생성
                tracking_active = True

                prediction = None
                in_predict_only = False
                redetect_count = 0
                prev_blue = None
                of_point = None
                dwell_count = 0
                aim_locked = False

                print('트래킹 및 angle logger를 시작합니다.')
                print(f'  blend_alpha={BLEND_ALPHA}')
                print(f'  redetect_ramp={REDETECT_RAMP_FRAMES}프레임')
                print(
                    '  optical flow: 2B-G-R 채널  '
                    f'noise_scale={OF_MEAS_NOISE_SCALE}  '
                    f'min_blue={OF_MIN_BLUE}  fb_max={FB_MAX_ERR}px'
                )
                print(f'  검출 실패 허용: {tracker.max_missing}프레임')

            # ── 1) 검출: HSV 마스크 → 실패 시 광학흐름 ────────────
            # 마스크는 매 프레임 만들어 웹 화면에도 함께 표시한다.
            blue_mask = make_blue_mask(frame)
            centroid = detect_blue_led(blue_mask)
            blue_ch = cv2.transform(frame, _BLUE_TRANSFORM)

            servo_yaw = servo.yaw_angle
            servo_pitch = servo.pitch_angle

            px = py = None
            of_active = False

            if centroid is not None:
                px, py = centroid
                of_point = np.array([[px, py]], dtype=np.float32).reshape(1, 1, 2)
            elif prev_blue is not None and of_point is not None and tracker.initialized:
                new_pt = _optical_flow_track(prev_blue, blue_ch, of_point)
                if new_pt is not None:
                    px, py = float(new_pt[0, 0, 0]), float(new_pt[0, 0, 1])
                    of_point = new_pt
                    of_active = True

            prev_blue = blue_ch

            # ── 2) 칼만 필터 (월드 각도 공간) ─────────────────────
            if px is not None:
                logger.log_pixel(px, py)

                yaw_rel, pitch_rel = xy2angle1.pixel_to_angles(px, py)
                prediction = tracker.update(
                    -servo_yaw + yaw_rel,
                    servo_pitch + pitch_rel,
                    noise_scale=OF_MEAS_NOISE_SCALE if of_active else 1.0,
                )

                if in_predict_only:
                    redetect_count = 0
                redetect_count = min(redetect_count + 1, REDETECT_RAMP_FRAMES)
                in_predict_only = False
            else:
                of_point = None
                if tracker.initialized:
                    prediction = tracker.predict_only()
                    in_predict_only = True
                else:
                    prediction = None
                    in_predict_only = False
                redetect_count = 0

            # ── 3) 서보 제어: 측정 → 1회 이동 → 정착 대기 → 재측정 ──
            # OF/칼만 예측만 남은 프레임에서는 모터 명령을 보내지 않고,
            # 실제 타겟이 다시 검출된 프레임에서만 움직인다.
            if prediction is not None and not in_predict_only:
                pred_yaw_w, pred_pitch_w, _, _ = prediction
                yaw_err = pred_yaw_w + servo_yaw
                pitch_err = pred_pitch_w - servo_pitch
                ramp = redetect_count / REDETECT_RAMP_FRAMES

                # aim_step 내부: 명령 1회 → time.sleep(SETTLE_TIME) → 내부각 동기화
                # (sleep 동안 새 모터 명령은 없다)
                in_deadband = servo.aim_step(
                    yaw_err * ramp, pitch_err * ramp, use_d=False
                )

                # None = 이전 이동이 아직 진행 중 → LOCK 카운트도 건드리지 않는다
                if in_deadband is not None:
                    if in_deadband:
                        dwell_count += 1
                        if dwell_count >= servo.dwell_frames and not aim_locked:
                            aim_locked = True
                            print(f"[조준] LOCK 완료 ({dwell_count}프레임 연속 정렬)")
                    else:
                        dwell_count = 0
                        if aim_locked:
                            print("[조준] LOCK 해제 - 재정렬")
                        aim_locked = False

            elif in_predict_only:
                dwell_count = 0  # 실측이 사라지면 정렬 연속 카운트를 끊는다

            # ── 4) 스트리밍 (모터 settle 중에도 영상은 계속 갱신) ──
            if _stream_enabled.is_set():
                now = time.monotonic()
                if now >= next_stream_t:
                    vis = draw_results(frame, prediction, of_active)
                    _draw_servo_status(vis, servo.is_busy(), aim_locked, dwell_count)
                    _submit_stream_frame(_compose_preview(vis, blue_mask))
                    next_stream_t = now + stream_period

    except KeyboardInterrupt:
        print('\n종료')
    finally:
        input_stop.set()
        if logger is not None:
            logger.close()
        servo.stop()
        cap.release()


if __name__ == "__main__":
    threading.Thread(
        target=_stream_encoder_loop, name="stream-encoder", daemon=True
    ).start()
    threading.Thread(
        target=lambda: app.run(
            host='0.0.0.0', port=5000, threaded=True, use_reloader=False
        ),
        daemon=True,
    ).start()

    print("  스트리밍 주소: http://<라즈베리파이IP>:5000")
    print("  웹에서 카메라 ON/OFF 가능")
    print("  종료하려면 Ctrl+C")

    try:
        main()
    finally:
        _stream_stop.set()
        with _raw_frame_cond:
            _raw_frame_cond.notify_all()
        with _jpeg_cond:
            _jpeg_cond.notify_all()
