# ETF 투자 모델 시스템 — Claude Code 작업 컨텍스트

## 프로젝트 개요
국내외 ETF에 투자하는 AI 기반 투자 모델 시스템.
데이터 수집 → 팩터 스코어링 → 포트폴리오 최적화 → 백테스팅 → 예측 → 추천까지 6단계 파이프라인.

## 현재 완료된 작업 (1단계)

### 구현 완료
- `data/etf_universe.py` — ETF 마스터 데이터 (20개) + 데이터 수집기
  - pykrx (KRX 국내) / yfinance (해외) / GBM 시뮬레이션 3가지 모드
  - `get_new_listings(90)` — 최근 3개월 신규 상장 ETF 필터링
- `models/factor_engine.py` — 7개 팩터 스코어링 엔진
  - 모멘텀(1M/3M/6M) · 샤프비율 · 변동성 · AUM · 거래량
  - BUY/HOLD/SELL 신호 + HIGH/MED/LOW 신뢰도
- `models/portfolio_optimizer.py` — 5가지 최적화 전략
  - 동일가중 · 최소분산 · 리스크패리티 · 최대샤프 · 팩터가중
  - 카테고리별 상·하한 제약 조건 지원
- `main.py` — 전체 파이프라인 통합 실행

### 실행 확인된 결과
- 20개 ETF 데이터 수집, 18개 팩터 스코어링 완료
- KODEX 반도체(77.3점), TIGER 미국S&P500(66.5점), TIGER 미국나스닥100(66.3점) BUY 신호
- 최대샤프 전략: 연수익 +30.7%, 변동성 6.5%, 샤프 4.17, MDD -2.3%

## 다음 단계 (우선순위 순)

### 2단계: 신규 상장 ETF 스크리너 (`screener.py`)
- 상장 후 초기 패턴 분석 (J커브 효과, AUM 유입 속도)
- 트래킹 에러 자동 계산
- 동일 테마 기존 ETF와 성과 비교
- 유동성 부족 ETF 자동 필터링 (일평균 거래대금 < 5억 기준)

### 3단계: 백테스팅 엔진 (`backtest.py`)
- 일별 시뮬레이션 (수수료 0.015% · 매도세 0.18% · 슬리피지 0.1% 반영)
- 월별 리밸런싱 로직
- CAGR · 샤프 · 칼마 · MDD · 승률 · 평균 보유기간 자동 계산
- 워크포워드 테스트 (과최적화 방지)

### 4단계: 분산투자 배분 모델 (`allocator.py`)
- 자산군 분류: 국내주식 / 해외주식 / 채권 / 원자재 / 통화
- 상관관계 히트맵 생성
- 환헤지/언헤지 ETF 비교 분석
- 경기 사이클별 추천 배분 비율 (확장/둔화/수축/회복)

### 5단계: 방향성 예측 (`predictor.py`)
- XGBoost: 단기(1-5일) 방향성 분류
- LSTM: 중기(20일) 추세 예측
- 피처: 모멘텀 · 볼린저밴드 · RSI · MACD · 거래량 · 시장 변동성
- 일별 예측값 저장 → 실제값과 비교 → 누적 정확도 추적

### 6단계: 추천 시스템 (`recommender.py`)
- 팩터 스코어 + 예측 신호 통합
- Kelly Criterion 포지션 사이징
- 주간 리포트 자동 생성 (Markdown)
- 알림 시스템 (이메일 또는 슬랙 훅)

## 기술 스택
- Python 3.10+
- pykrx, yfinance — 데이터 수집
- pandas, numpy, scipy — 데이터 처리 및 최적화
- scikit-learn, xgboost — 예측 모델 (5단계)
- plotly, streamlit — 시각화 대시보드 (별도 구성)

## 실데이터 연동 시 필요한 것
```bash
# KRX 공식 데이터 (국내 ETF)
pip install pykrx
# 환경변수 선택사항 (없어도 공개 API 접근 가능)
export KRX_ID="your_id"
export KRX_PW="your_pw"

# 해외 ETF
pip install yfinance
# 국내: 069500.KS / 해외: SPY, QQQ 등
```

## 코딩 규칙
- 모든 함수에 한국어 docstring 포함
- 단위: 가격은 원(KRW), 수익률은 %, AUM은 억원
- 날짜 포맷: YYYYMMDD (KRX 표준) 또는 pandas DatetimeIndex
- 테스트 시 `mode="sample"` 사용, 실운영 시 `mode="pykrx"` 전환
- 오류 발생 시 빈 DataFrame 반환 (에러 중단 금지)

## 디렉토리 구조
```
etf_model/
├── CLAUDE.md                 ← 이 파일
├── main.py                   ← 1단계 통합 실행
├── screener.py               ← 2단계 (다음 작업)
├── backtest.py               ← 3단계 (다음 작업)
├── allocator.py              ← 4단계
├── predictor.py              ← 5단계
├── recommender.py            ← 6단계
├── requirements.txt
├── README.md
├── data/
│   └── etf_universe.py       ← ETF 마스터 + 데이터 수집기
├── models/
│   ├── factor_engine.py      ← 팩터 스코어링
│   └── portfolio_optimizer.py ← 포트폴리오 최적화
├── reports/                  ← 자동 생성 리포트
└── tests/                    ← 단위 테스트 (추후)
```

## 작업 재개 방법
```bash
# 현재까지 완료된 1단계 실행 확인
python main.py --mode sample --strategy sharpe

# 2단계 작업 시작
# screener.py 생성 후 아래 명령어로 테스트
python screener.py
```
