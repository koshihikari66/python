"""
angle_logger.py
검출된 픽셀 좌표 (u, v)를 광축 기준 편각 / yaw / pitch로 변환해
시간과 함께 CSV에 기록한다.

CSV 컬럼: time_s, angle_deg, yaw_deg, pitch_deg
부호    : yaw > 0 오른쪽, pitch > 0 아래쪽 (영상 중심 기준)

사용 예:
    logger = AngleLogger("angle_log.csv")
    logger.log_pixel(px, py)
    ...
    logger.close()
"""

import math
import queue
import threading
import time

import xy2angle


def all_angles(u: float, v: float):
    """픽셀 (u, v)의 (angle_deg, yaw_deg, pitch_deg)를 반환한다."""
    xn = (u - xy2angle.getcx()) / xy2angle.getfx()
    yn = (v - xy2angle.getcy()) / xy2angle.getfx()  # fy == fx

    angle_deg = math.degrees(math.atan(math.hypot(xn, yn)))
    yaw_deg = math.degrees(math.atan(xn))
    pitch_deg = math.degrees(math.atan(yn))
    return angle_deg, yaw_deg, pitch_deg


class AngleLogger:
    """측정값을 큐에 쌓고, 별도 스레드가 묶어서 CSV에 쓰는 저부하 로거."""

    def __init__(
        self,
        filepath: str = "angle_log.csv",
        flush_interval: float = 2.0,
        flush_count: int = 60,
    ):
        self.filepath = filepath
        self.flush_interval = flush_interval
        self.flush_count = flush_count

        self._t0 = None  # 첫 기록 시각을 time_s=0으로 사용
        self._queue = queue.Queue()
        self._stop = threading.Event()

        with open(self.filepath, "w") as f:
            f.write("time_s,angle_deg,yaw_deg,pitch_deg\n")

        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def log_pixel(self, u: float, v: float):
        """픽셀 좌표로 angle/yaw/pitch를 계산해 큐에 넣는다."""
        now = time.time()
        if self._t0 is None:
            self._t0 = now
        self._queue.put_nowait((now - self._t0, *all_angles(u, v)))

    def _writer_loop(self):
        buf = []
        last_flush = time.time()

        with open(self.filepath, "a", buffering=8192) as f:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    buf.append(self._queue.get(timeout=0.5))
                except queue.Empty:
                    pass

                now = time.time()
                if buf and (
                    len(buf) >= self.flush_count
                    or now - last_flush >= self.flush_interval
                ):
                    self._flush(f, buf)
                    last_flush = now

            self._flush(f, buf)  # 종료 직전 남은 버퍼

    @staticmethod
    def _flush(f, buf):
        if not buf:
            return
        f.write("".join(
            f"{t:.4f},{a:.4f},{y:.4f},{p:.4f}\n" for t, a, y, p in buf
        ))
        f.flush()
        buf.clear()

    def close(self, timeout: float = 5.0):
        """남은 큐를 모두 디스크에 쓰고 스레드를 종료한다."""
        self._stop.set()
        self._thread.join(timeout=timeout)
