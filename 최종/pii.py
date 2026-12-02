"""
라즈베리파이 GPIO 레이저 송신 — 맨체스터 인코딩(IEEE 802.3), PRBS7 반복 전송.

pigpio wave(DMA)로 파형을 재생하므로 CPU/OS 스케줄링 지터의 영향을 받지 않는다.
start_tx()가 리턴한 뒤에도 pigpiod 데몬이 계속 전송하므로,
서보를 제어하는 트래킹 스크립트와 (다른 GPIO 핀으로) 독립적으로 동시에 실행할 수 있다.

실행:
    sudo pigpiod              # 데몬 (재부팅 전까지 한 번만)
    python3 pii.py &          # 레이저 송신
    python3 hybrid1.py        # 트래킹 스크립트

한 프로세스에서 함께 쓰려면 트래킹 스크립트 앞부분에서:
    import pigpio, pii
    pii.start_tx(pigpio.pi())   # non-blocking
"""

import time

import pigpio

# ── 설정 ────────────────────────────────────────────────────
LASER_PIN = 17        # BCM 번호
BIT_PERIOD_US = 1000  # 1비트 시간 [us] (1000us = 1 kbps)
HALF_PERIOD_US = BIT_PERIOD_US // 2

# IEEE 802.3: 0 -> High→Low, 1 -> Low→High (G.E. Thomas 방식과 반대이므로 수신부도 이 기준으로 디코딩)
MANCHESTER = {"0": (1, 0), "1": (0, 1)}


def generate_prbs7(length: int = 127, seed: int = 0x7F) -> str:
    """PRBS7 (x^7 + x^6 + 1). 127비트가 한 주기라 반복 재생해도 이음매가 없다."""
    reg = seed & 0x7F
    bits = []
    for _ in range(length):
        fb = ((reg >> 6) ^ (reg >> 5)) & 1
        bits.append(str(fb))
        reg = ((reg << 1) | fb) & 0x7F
    return "".join(bits)


DATA_BITS = generate_prbs7()  # BER 측정용 127비트


def manchester_encode(bits: str) -> list:
    """비트 문자열을 하프비트 단위 레벨 리스트로 변환한다."""
    levels = []
    for b in bits:
        if b not in MANCHESTER:
            raise ValueError(f"잘못된 비트 문자: {b}")
        levels.extend(MANCHESTER[b])
    return levels


def build_pulses(pin: int, levels: list, half_period_us: int) -> list:
    """레벨 리스트를 pigpio 펄스 리스트로 변환한다."""
    mask = 1 << pin
    return [
        pigpio.pulse(mask, 0, half_period_us) if level
        else pigpio.pulse(0, mask, half_period_us)
        for level in levels
    ]


def start_tx(pi: "pigpio.pi", pin: int = LASER_PIN, bits: str = DATA_BITS,
             half_period_us: int = HALF_PERIOD_US) -> int:
    """웨이브 반복 전송을 시작하고 바로 리턴한다. 반환값은 wave id."""
    pi.set_mode(pin, pigpio.OUTPUT)
    pi.write(pin, 0)

    pulses = build_pulses(pin, manchester_encode(bits), half_period_us)
    pi.wave_add_generic(pulses)
    wave_id = pi.wave_create()
    if wave_id < 0:
        raise RuntimeError("웨이브 생성 실패")

    pi.wave_send_repeat(wave_id)
    return wave_id


def stop_tx(pi: "pigpio.pi", wave_id: int, pin: int = LASER_PIN):
    """전송을 멈추고 핀을 Low로 내린다."""
    pi.wave_tx_stop()
    pi.wave_delete(wave_id)
    pi.write(pin, 0)


def main():
    pi = pigpio.pi()
    if not pi.connected:
        print("pigpiod에 연결할 수 없습니다. 먼저 'sudo pigpiod'를 실행하세요.")
        return

    wave_id = start_tx(pi)
    try:
        print(f"'{DATA_BITS}' 맨체스터(802.3) 반복 전송 중... (Ctrl+C로 종료)")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n종료합니다.")
    finally:
        stop_tx(pi, wave_id)
        pi.stop()


if __name__ == "__main__":
    main()
