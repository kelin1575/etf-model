# ETF 투자 모델 시스템

국내 ETF 거래량 상위 종목을 대상으로 팩터 분석·예측·추천까지 수행하는 6단계 AI 파이프라인.
매일 아침 실행해 주간 추천 리포트를 이메일로 발송합니다.

---

## 디렉토리 구조

```
etf_model/
├── main.py                       # 1단계: 팩터 스코어 + 포트폴리오 최적화
├── screener.py                   # 2단계: 거래량 상위 ETF 스크리닝
├── backtest.py                   # 3단계: 일별 백테스팅 + 워크포워드
├── allocator.py                  # 4단계: 경기 사이클 감지 + 자산 배분
├── predictor.py                  # 5단계: XGBoost + MLP 방향성 예측
├── recommender.py                # 6단계: Kelly Criterion 추천 + 리포트
├── requirements.txt
├── data/
│   └── etf_universe.py           # ETF 마스터 (50종목) + 데이터 수집기
├── models/
│   ├── factor_engine.py          # 7개 팩터 스코어링
│   └── portfolio_optimizer.py    # 5가지 최적화 전략
└── reports/                      # 자동 생성 (gitignore)
    ├── weekly_YYYYMMDD.md        # 주간 추천 리포트
    ├── recommendations.csv       # 추천 이력
    └── predictions.csv           # 예측 정확도 추적
```

---

## 설치

```bash
# 가상환경 생성
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# 패키지 설치
pip install -r requirements.txt
```

---

## 실행

### 전체 파이프라인 (추천 리포트 생성)
```bash
# 샘플 데이터 (테스트용)
python recommender.py --mode sample --top 20

# 실데이터 (KRX 실시간)
python recommender.py --mode pykrx --top 20

# 이메일 발송 포함
python recommender.py --mode pykrx --top 20 --notify email --email-cfg email_cfg.json
```

### 단계별 실행
```bash
python main.py --mode pykrx --strategy sharpe    # 1단계
python screener.py --mode pykrx                  # 2단계
python backtest.py --mode pykrx                  # 3단계
python allocator.py --mode pykrx                 # 4단계
python predictor.py --mode pykrx                 # 5단계
```

---

## 6단계 파이프라인

| 단계 | 파일 | 핵심 기능 |
|------|------|----------|
| 1 | `main.py` | 7팩터 스코어링, 5가지 포트폴리오 최적화 (SLSQP) |
| 2 | `screener.py` | 거래량 상위 50 ETF 선정, 유동성·모멘텀·TE 등급화 |
| 3 | `backtest.py` | 수수료·매도세·슬리피지 반영, 월별 리밸런싱, 워크포워드 |
| 4 | `allocator.py` | 경기 사이클 4단계 감지, 자산군별 목표 비중 제시 |
| 5 | `predictor.py` | XGBoost(5일) + MLP(20일) 방향성 분류, 누적 정확도 추적 |
| 6 | `recommender.py` | 팩터+예측 통합, Half-Kelly 사이징, Markdown 리포트 + 이메일 발송 |

---

## 팩터 모델

| 팩터 | 지표 | 가중치 |
|------|------|--------|
| 단기 모멘텀 | 1M 수익률 | 15% |
| 중기 모멘텀 | 3M 수익률 | 25% |
| 장기 모멘텀 | 6M 수익률 | 10% |
| 위험조정수익 | 샤프비율 | 15% |
| 변동성 | 20일 연환산 역수 | 15% |
| AUM 유동성 | 운용 규모 | 10% |
| 거래량 모멘텀 | 단기/장기 비율 | 10% |

매매 신호: **BUY** (점수≥65 & 3M≥5%) / **SELL** (점수≤35) / **HOLD**

---

## Kelly Criterion 포지션 사이징

```
앙상블 승률 = XGBoost(40%) + MLP(40%) + 팩터점수(20%)
Kelly(raw)  = (p×b - q) / b
Kelly(half) = Kelly(raw) × 0.5      ← 과최적화 방지
최대 단일 비중: 20%  |  총 투자 상한: 90%  |  현금 최소: 10%
```

---

## 이메일 알림 설정

`email_cfg.json` 파일 생성 (gitignore 적용됨):

```json
{
  "smtp_host": "smtp.gmail.com",
  "smtp_port": 465,
  "sender": "your_email@gmail.com",
  "password": "Gmail 앱 비밀번호 16자리",
  "recipients": ["your_email@gmail.com"]
}
```

Gmail 앱 비밀번호 발급: Google 계정 → 보안 → 2단계 인증 → 앱 비밀번호

---

## 자동 실행 (Windows 작업 스케줄러)

`run_daily.bat` 실행 또는 `setup_scheduler.ps1` 스크립트로 등록:

```bash
# 스케줄러 등록 (관리자 권한 필요)
powershell -ExecutionPolicy Bypass -File setup_scheduler.ps1
```

평일 오전 8시 자동 실행 → `reports/` 에 리포트 저장 + 이메일 발송

---

## 데이터 소스

- **국내 ETF**: pykrx (KRX 공식, 인증 불필요)
- **샘플/테스트**: GBM 시뮬레이션 (pykrx 없이 동작)

---

## 주의사항

본 시스템의 결과는 **투자 참고용**이며 실제 투자 조언이 아닙니다.
모든 투자 결정은 본인 판단과 책임 하에 이루어져야 합니다.
