/*
  레이저 수신 - 맨체스터 디코더 (IEEE 802.3) + PRBS7 BER 측정
  Arduino UNO R4 WiFi + PP-A435

  송신부(pii.py)의 BIT_PERIOD_US와 아래 BIT_PERIOD_US를 반드시 일치시킬 것.

  시리얼 명령 (115200 baud):
    r = 원시 엣지 로그 ON/OFF
    b = 비트 출력 ON/OFF (기본 OFF, USB Serial 부하 때문)
*/

// ── 설정 ────────────────────────────────────────────────────
const uint8_t RX_PIN = 2;
const bool RX_INVERT = true;  // 수신 모듈 출력이 반전되어 있으면 true

const unsigned long BIT_PERIOD_US = 1000;  // 1000us = 1 kbps
const unsigned long HALF_PERIOD_US = BIT_PERIOD_US / 2;
const unsigned long TOLERANCE_US = HALF_PERIOD_US / 3;
const unsigned long MIN_GLITCH_US = 50;                          // 이보다 짧은 엣지는 노이즈
const unsigned long NO_SIGNAL_TIMEOUT_US = BIT_PERIOD_US * 3;    // 이 시간 동안 비트가 없으면 끊김
const unsigned long DASH_PRINT_INTERVAL_US = 500000;             // 무신호 '-' 출력 주기
const uint8_t MAX_VALID_RUN = 8;                                 // 같은 값이 이만큼 연속이면 경고

// ── 상태 ────────────────────────────────────────────────────
// 비트 링 버퍼 (ISR → loop)
const uint8_t BUF_SIZE = 64;
volatile uint8_t bitBuffer[BUF_SIZE];
volatile uint8_t bufHead = 0;
volatile uint8_t bufTail = 0;
volatile uint32_t overflowCount = 0;

// 원시 엣지 로그 링 버퍼 (ISR → loop)
struct EdgeEvent {
  uint32_t delta;
  uint8_t rawLevel;
  char tag;  // G=glitch, L=long, S=short(전반), s=short(후반), X=범위 밖
};
const uint8_t EDGE_BUF_SIZE = 64;
volatile EdgeEvent edgeBuffer[EDGE_BUF_SIZE];
volatile uint8_t edgeHead = 0;
volatile uint8_t edgeTail = 0;

// 맨체스터 디코더
volatile unsigned long lastEdgeTime = 0;
volatile bool haveLastEdge = false;
volatile bool midFlag = false;  // 직전 엣지가 비트 중간 엣지(short)였는지

// 출력 옵션
volatile bool rawLogEnabled = false;
volatile bool bitPrintEnabled = false;

// PRBS7 BER
uint8_t prbsReg = 0;
uint8_t prbsWarmup = 0;  // 처음 7비트로 레지스터를 채운 뒤 비교 시작
uint32_t totalBits = 0;
uint32_t errorBits = 0;

// Gap(통신 끊김) 측정
bool haveGoodBit = false;
bool inGap = false;
unsigned long lastGoodBitUs = 0;
unsigned long gapStartUs = 0;
unsigned long lastDashTime = 0;
uint32_t gapCount = 0;
uint32_t totalGapUs = 0;

// 비정상 연속 비트 감지
uint8_t runValue = 2;  // 2 = 아직 없음
uint16_t runLength = 0;
uint32_t abnormalRunCount = 0;


// ── 유틸 ────────────────────────────────────────────────────
inline uint8_t readLevel() {
  uint8_t raw = digitalRead(RX_PIN);
  return RX_INVERT ? (uint8_t)!raw : raw;
}

inline bool nearUs(unsigned long delta, unsigned long target) {
  return delta > target - TOLERANCE_US && delta < target + TOLERANCE_US;
}

void pushEdgeEvent(uint32_t delta, char tag) {
  if (!rawLogEnabled) return;

  uint8_t next = (uint8_t)((edgeHead + 1) % EDGE_BUF_SIZE);
  if (next != edgeTail) {
    edgeBuffer[edgeHead].delta = delta;
    edgeBuffer[edgeHead].rawLevel = digitalRead(RX_PIN);
    edgeBuffer[edgeHead].tag = tag;
    edgeHead = next;
  }
}

void pushBit(uint8_t bit) {
  uint8_t next = (uint8_t)((bufHead + 1) % BUF_SIZE);
  if (next != bufTail) {
    bitBuffer[bufHead] = bit;
    bufHead = next;
  } else {
    overflowCount++;
  }
}


// ── 비트 분석 ───────────────────────────────────────────────
// PRBS7(x^7 + x^6 + 1) 예측값과 비교해 오류 비트를 센다.
void checkPrbsBit(uint8_t rxBit) {
  if (prbsWarmup < 7) {
    prbsReg = (uint8_t)((prbsReg << 1) | rxBit) & 0x7F;
    prbsWarmup++;
    return;
  }

  uint8_t predicted = (uint8_t)(((prbsReg >> 6) ^ (prbsReg >> 5)) & 1);
  totalBits++;
  if (predicted != rxBit) errorBits++;

  prbsReg = (uint8_t)((prbsReg << 1) | rxBit) & 0x7F;
}

void trackRunLength(uint8_t bit) {
  if (bit == runValue) {
    runLength++;
  } else {
    runValue = bit;
    runLength = 1;
  }

  if (runLength >= MAX_VALID_RUN && (runLength % MAX_VALID_RUN) == 0) {
    abnormalRunCount++;
    Serial.print("\n[경고] 비정상 연속 감지(");
    Serial.print(runLength);
    Serial.println("비트, 값 동일)");
  }
}


// ── 엣지 인터럽트 ───────────────────────────────────────────
// 엣지 간격으로 맨체스터를 디코딩한다.
//   long  (≈1비트)  : 비트 경계에서 값이 바뀐 경우 → 비트 확정
//   short (≈반비트) : 첫 번째는 비트 중간 엣지(midFlag 세움), 두 번째에서 비트 확정
void onEdge() {
  unsigned long now = micros();

  if (!haveLastEdge) {
    lastEdgeTime = now;
    haveLastEdge = true;
    midFlag = false;
    return;
  }

  unsigned long delta = now - lastEdgeTime;

  if (delta < MIN_GLITCH_US) {
    pushEdgeEvent(delta, 'G');
    return;
  }
  lastEdgeTime = now;

  char tag;
  if (nearUs(delta, BIT_PERIOD_US)) {
    tag = 'L';
    pushBit(readLevel());
    midFlag = false;
  } else if (nearUs(delta, HALF_PERIOD_US)) {
    if (midFlag) {
      tag = 's';
      pushBit(readLevel());
      midFlag = false;
    } else {
      tag = 'S';
      midFlag = true;
    }
  } else {
    tag = 'X';
    midFlag = false;
  }
  pushEdgeEvent(delta, tag);
}


// ── Setup ───────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  pinMode(RX_PIN, INPUT);
  attachInterrupt(digitalPinToInterrupt(RX_PIN), onEdge, CHANGE);

  Serial.println();
  Serial.println("맨체스터(IEEE 802.3) 수신 대기 중...");
  Serial.print("BIT_PERIOD = ");
  Serial.print(BIT_PERIOD_US);
  Serial.print(" us / 약 ");
  Serial.print(1000000UL / BIT_PERIOD_US);
  Serial.println(" bit/s");
  Serial.println("명령: 'r' = 원시 간격 로그 on/off, 'b' = 비트 출력 on/off");
  Serial.println("비트 출력 기본값: OFF");
}


// ── loop 단계별 처리 ────────────────────────────────────────
void handleSerialCommand() {
  if (!Serial.available()) return;

  char c = Serial.read();
  if (c == 'r' || c == 'R') {
    rawLogEnabled = !rawLogEnabled;
    Serial.print("\n[설정] 원시 간격 로그: ");
    Serial.println(rawLogEnabled ? "ON" : "OFF");
  } else if (c == 'b' || c == 'B') {
    bitPrintEnabled = !bitPrintEnabled;
    Serial.print("\n[설정] 비트 출력: ");
    Serial.println(bitPrintEnabled ? "ON" : "OFF");
  }
}

void printRawEdgeLog() {
  while (edgeTail != edgeHead) {
    noInterrupts();
    uint32_t delta = edgeBuffer[edgeTail].delta;
    uint8_t rawLevel = edgeBuffer[edgeTail].rawLevel;
    char tag = edgeBuffer[edgeTail].tag;
    edgeTail = (uint8_t)((edgeTail + 1) % EDGE_BUF_SIZE);
    interrupts();

    Serial.print("RAW delta=");
    Serial.print(delta);
    Serial.print("us level=");
    Serial.print(rawLevel);
    Serial.print(" tag=");
    Serial.println(tag);
  }
}

void processReceivedBits() {
  while (bufTail != bufHead) {
    noInterrupts();
    uint8_t bit = bitBuffer[bufTail];
    bufTail = (uint8_t)((bufTail + 1) % BUF_SIZE);
    interrupts();

    unsigned long bitNowUs = micros();

    // 끊김 이후 첫 비트: 끊김 구간을 기록하고 PRBS를 다시 7비트 학습
    if (inGap) {
      unsigned long gapDur = bitNowUs - gapStartUs;
      if (gapDur >= NO_SIGNAL_TIMEOUT_US) {
        gapCount++;
        totalGapUs += gapDur;

        Serial.print("\n[복구] ");
        Serial.print(gapDur / 1000.0, 1);
        Serial.println("ms 실제 통신 끊김 후 신호 재수신");

        prbsWarmup = 0;
      }
      inGap = false;
    }

    lastGoodBitUs = bitNowUs;
    haveGoodBit = true;

    if (bitPrintEnabled) Serial.print(bit);

    checkPrbsBit(bit);
    trackRunLength(bit);
  }
}

void updateGapState() {
  unsigned long nowUs = micros();

  // 신호가 끊긴 순간
  if (haveGoodBit && !inGap && nowUs - lastGoodBitUs >= NO_SIGNAL_TIMEOUT_US) {
    inGap = true;
    gapStartUs = lastGoodBitUs;

    // 다음 신호가 들어오면 맨체스터 위상을 처음부터 다시 잡는다
    noInterrupts();
    haveLastEdge = false;
    midFlag = false;
    interrupts();
  }

  // 신호가 없는 동안(시작 직후 포함) 0.5초마다 '-' 출력
  if ((!haveGoodBit || inGap) && nowUs - lastDashTime >= DASH_PRINT_INTERVAL_US) {
    Serial.print('-');
    lastDashTime = nowUs;
  }
}

void reportOverflow() {
  static uint32_t lastPrinted = 0;

  if (overflowCount != lastPrinted) {
    Serial.print("\n[경고] 버퍼 오버플로 ");
    Serial.print(overflowCount);
    Serial.println("회");
    lastPrinted = overflowCount;
  }
}

void reportBer() {
  static unsigned long lastReportMs = 0;

  unsigned long nowMs = millis();
  if (nowMs - lastReportMs < 1000) return;
  lastReportMs = nowMs;

  if (totalBits == 0) return;

  Serial.print("\n[BER] bits=");
  Serial.print(totalBits);
  Serial.print(" errors=");
  Serial.print(errorBits);
  Serial.print(" BER=");
  Serial.print((double)errorBits / (double)totalBits, 8);
  Serial.print(" | gaps=");
  Serial.print(gapCount);
  Serial.print(" gapTime=");
  Serial.print(totalGapUs / 1000.0, 1);
  Serial.print("ms | abnormalRuns=");
  Serial.println(abnormalRunCount);
}


// ── Main loop ───────────────────────────────────────────────
void loop() {
  handleSerialCommand();
  printRawEdgeLog();
  processReceivedBits();
  updateGapState();
  reportOverflow();
  reportBer();
}
