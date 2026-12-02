"""픽셀 좌표 → 광축 기준 편각 변환 (카메라 내부 파라미터 포함)."""

import numpy as np

# 카메라 내부 파라미터 [px]
fx = 530.0
fy = 530.0
cx = 314.0
cy = 246.0


def getfx():
    return fx


def getcx():
    return cx


def getcy():
    return cy


def pixel_to_angles(u: float, v: float):
    """픽셀 (u, v)의 (yaw, pitch) [deg]. yaw: 오른쪽(+), pitch: 위(+)."""
    yaw = np.degrees(np.arctan2(u - cx, fx))
    pitch = np.degrees(np.arctan2(cy - v, fy))
    return yaw, pitch
