"""
5단계: ETF 방향성 예측
XGBoost  : 단기(5영업일) 방향성 분류
MLP 신경망: 중기(20영업일) 추세 예측  (LSTM 경량 대용 — torch/tf 불필요)
피처: 모멘텀·볼린저밴드·RSI·MACD·거래량·실현변동성
일별 예측 CSV 저장 → 누적 정확도 추적
실행: python predictor.py [--mode sample] [--top 20]
"""

import sys
import io
import os
import argparse
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")
# 임포트 시 중복 래핑 방지: 인코딩이 이미 utf-8이면 건너뜀
if getattr(sys.stdout, "encoding", "").lower().replace("-", "") != "utf8":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except AttributeError:
        pass

sys.path.insert(0, str(Path(__file__).parent))
from data.etf_universe import ETFDataCollector, ETF_MASTER
from models.factor_engine import FactorEngine

# 예측 저장 경로
REPORTS_DIR = Path(__file__).parent / "reports"
PRED_FILE   = REPORTS_DIR / "predictions.csv"
REPORTS_DIR.mkdir(exist_ok=True)


# ── 피처 이름 ─────────────────────────────────────────────────
FEATURE_COLS = [
    "mom_5d", "mom_20d", "mom_60d",
    "bb_pos", "bb_width",
    "rsi_14",
    "macd_hist", "macd_slope",
    "vol_trend", "vol_spike",
    "realized_vol", "vol_regime",
    "hi52w_pct",
]


# ── 결과 컨테이너 ─────────────────────────────────────────────
@dataclass
class ModelScore:
    name: str
    accuracy: float
    auc: float
    precision: float
    recall: float
    f1: float
    n_train: int
    n_val: int


@dataclass
class ETFPrediction:
    ticker: str
    name: str
    category: str
    # 단기 (XGBoost, 5일)
    short_signal: str        # UP / DOWN
    short_prob: float        # UP 확률
    # 중기 (MLP, 20일)
    med_signal: str          # BULL / BEAR
    med_prob: float
    # 최신 피처값 (리포트용)
    rsi: float
    bb_pos: float
    mom_5d: float
    mom_20d: float
    vol_trend: float


# ── 피처 엔지니어링 ───────────────────────────────────────────
class FeatureEngineer:
    """
    기술적 지표 기반 피처 생성
    WARMUP: 최소 63 거래일(3개월) 필요
    """
    WARMUP = 63

    def compute(self, close: pd.Series, volume: pd.Series) -> pd.DataFrame:
        """단일 ETF의 피처 DataFrame 반환"""
        df = pd.DataFrame(index=close.index)
        ret = close.pct_change(fill_method=None)

        # ── 모멘텀
        df["mom_5d"]  = close.pct_change(5,  fill_method=None)
        df["mom_20d"] = close.pct_change(20, fill_method=None)
        df["mom_60d"] = close.pct_change(60, fill_method=None)

        # ── 볼린저 밴드
        ma20  = close.rolling(20).mean()
        std20 = close.rolling(20).std()
        df["bb_pos"]   = (close - ma20) / std20.replace(0, np.nan)
        df["bb_width"] = (std20 * 4) / ma20.replace(0, np.nan)

        # ── RSI (14일)
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        df["rsi_14"] = 100 - 100 / (1 + rs)

        # ── MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd  = (ema12 - ema26) / close.replace(0, np.nan)
        sig   = macd.ewm(span=9, adjust=False).mean()
        df["macd_hist"]  = macd - sig
        df["macd_slope"] = df["macd_hist"].diff(3)  # 최근 기울기

        # ── 거래량
        v5  = volume.rolling(5).mean()
        v20 = volume.rolling(20).mean()
        df["vol_trend"] = v5 / v20.replace(0, np.nan)
        df["vol_spike"] = volume / v20.replace(0, np.nan)

        # ── 실현 변동성
        vol20 = ret.rolling(20).std() * np.sqrt(252)
        vol60 = ret.rolling(60).std() * np.sqrt(252)
        df["realized_vol"] = vol20
        df["vol_regime"]   = vol20 / vol60.replace(0, np.nan)  # 단기/장기 변동성 비율

        # ── 52주 고점 대비 (expanding: 가용 전체 기간 최고점 사용)
        hi52 = close.expanding().max()
        df["hi52w_pct"] = close / hi52.replace(0, np.nan) - 1

        return df[FEATURE_COLS].dropna()

    def make_label(self, close: pd.Series, horizon: int, threshold: float) -> pd.Series:
        """horizon일 후 수익률 > threshold → 1(UP/BULL), else 0"""
        fwd = close.pct_change(horizon, fill_method=None).shift(-horizon)
        return (fwd > threshold).astype(int)


# ── 풀링 데이터셋 빌더 ────────────────────────────────────────
class DatasetBuilder:
    """
    전체 ETF 데이터를 풀링하여 단일 데이터셋 구성
    48 ETF × ~190일 = ~9,000 샘플로 모델 안정성 향상
    """

    def __init__(self, fe: FeatureEngineer):
        self.fe = fe

    def build(
        self,
        price_dict: dict,
        horizon: int,
        threshold: float,
        min_rows: int = 80,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """(X, y) 풀링 데이터셋"""
        X_parts, y_parts = [], []

        for ticker, df in price_dict.items():
            if df.empty or len(df) < self.fe.WARMUP + horizon:
                continue
            close  = df["close"]
            volume = df["volume"]
            feats  = self.fe.compute(close, volume)
            labels = self.fe.make_label(close, horizon, threshold)

            # 피처·레이블 정렬 (레이블 NaN 제거)
            common = feats.index.intersection(labels.dropna().index)
            if len(common) < min_rows:
                continue

            X_parts.append(feats.loc[common])
            y_parts.append(labels.loc[common])

        if not X_parts:
            raise ValueError("유효 데이터 없음")

        X = pd.concat(X_parts).reset_index(drop=True)
        y = pd.concat(y_parts).reset_index(drop=True)
        return X, y

    def latest_features(self, price_dict: dict) -> dict[str, pd.Series]:
        """각 ETF의 최신 피처 행 반환"""
        latest = {}
        for ticker, df in price_dict.items():
            if df.empty or len(df) < self.fe.WARMUP:
                continue
            feats = self.fe.compute(df["close"], df["volume"])
            if feats.empty:
                continue
            latest[ticker] = feats.iloc[-1]
        return latest


# ── XGBoost 단기 예측기 ──────────────────────────────────────
class ShortTermPredictor:
    """XGBoost — 5영업일 방향성 분류"""

    HORIZON   = 5
    THRESHOLD = 0.003   # 0.3% 이상 상승 → UP

    def __init__(self):
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        self.trained = False

    def train_validate(self, X: pd.DataFrame, y: pd.Series) -> ModelScore:
        """시계열 분할 교차검증 + 전체 재학습"""
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

        tscv = TimeSeriesSplit(n_splits=5)
        accs, aucs, f1s, precs, recs = [], [], [], [], []

        for tr_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            if len(y_val.unique()) < 2:
                continue
            self.model.fit(X_tr, y_tr)
            prob = self.model.predict_proba(X_val)[:, 1]
            pred = (prob >= 0.5).astype(int)
            accs.append(accuracy_score(y_val, pred))
            aucs.append(roc_auc_score(y_val, prob))
            f1s.append(f1_score(y_val, pred, zero_division=0))
            precs.append(precision_score(y_val, pred, zero_division=0))
            recs.append(recall_score(y_val, pred, zero_division=0))

        # 전체 데이터로 최종 학습
        self.model.fit(X, y)
        self.trained = True

        n = len(X)
        return ModelScore(
            name="XGBoost (단기 5일)",
            accuracy=round(float(np.mean(accs)) * 100, 1) if accs else 0,
            auc=round(float(np.mean(aucs)), 3) if aucs else 0,
            precision=round(float(np.mean(precs)), 3) if precs else 0,
            recall=round(float(np.mean(recs)), 3) if recs else 0,
            f1=round(float(np.mean(f1s)), 3) if f1s else 0,
            n_train=int(n * 0.8),
            n_val=int(n * 0.2),
        )

    def predict(self, x: pd.Series) -> tuple[str, float]:
        """(signal, UP 확률)"""
        if not self.trained:
            return "N/A", 0.5
        prob = float(self.model.predict_proba(x.values.reshape(1, -1))[0, 1])
        return ("UP" if prob >= 0.5 else "DOWN"), round(prob, 3)

    def feature_importance(self) -> pd.Series:
        if not self.trained:
            return pd.Series(dtype=float)
        return pd.Series(
            self.model.feature_importances_,
            index=FEATURE_COLS,
        ).sort_values(ascending=False)


# ── MLP 중기 예측기 ──────────────────────────────────────────
class MedTermPredictor:
    """
    MLP 신경망 — 20영업일 추세 예측
    (LSTM 경량 대용: 시계열 패턴을 피처로 압축하여 입력)
    전체 LSTM 구현 시 torch.nn.LSTM 또는 keras.LSTM으로 교체 가능
    """

    HORIZON   = 20
    THRESHOLD = 0.02    # 2% 이상 상승 → BULL

    def __init__(self):
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        self.model  = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            max_iter=500,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self.trained = False

    def train_validate(self, X: pd.DataFrame, y: pd.Series) -> ModelScore:
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

        tscv = TimeSeriesSplit(n_splits=5)
        accs, aucs, f1s = [], [], []

        for tr_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            if len(y_val.unique()) < 2:
                continue
            Xtr_s = self.scaler.fit_transform(X_tr)
            Xval_s = self.scaler.transform(X_val)
            self.model.fit(Xtr_s, y_tr)
            prob = self.model.predict_proba(Xval_s)[:, 1]
            pred = (prob >= 0.5).astype(int)
            accs.append(accuracy_score(y_val, pred))
            aucs.append(roc_auc_score(y_val, prob))
            f1s.append(f1_score(y_val, pred, zero_division=0))

        # 전체 재학습
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y)
        self.trained = True

        n = len(X)
        return ModelScore(
            name="MLP 신경망 (중기 20일)",
            accuracy=round(float(np.mean(accs)) * 100, 1) if accs else 0,
            auc=round(float(np.mean(aucs)), 3) if aucs else 0,
            precision=0,
            recall=0,
            f1=round(float(np.mean(f1s)), 3) if f1s else 0,
            n_train=int(n * 0.8),
            n_val=int(n * 0.2),
        )

    def predict(self, x: pd.Series) -> tuple[str, float]:
        if not self.trained:
            return "N/A", 0.5
        x_s = self.scaler.transform(x.values.reshape(1, -1))
        prob = float(self.model.predict_proba(x_s)[0, 1])
        return ("BULL" if prob >= 0.5 else "BEAR"), round(prob, 3)


# ── 예측 추적 ────────────────────────────────────────────────
def save_predictions(preds: list[ETFPrediction], today: str) -> None:
    """예측 결과를 CSV에 누적 저장 (일별 정확도 추적용)"""
    rows = []
    for p in preds:
        rows.append({
            "date": today,
            "ticker": p.ticker,
            "name": p.name,
            "short_signal": p.short_signal,
            "short_prob": p.short_prob,
            "med_signal": p.med_signal,
            "med_prob": p.med_prob,
            "actual_5d_return": None,    # 5거래일 후 채움
            "actual_20d_return": None,   # 20거래일 후 채움
        })
    df = pd.DataFrame(rows)
    if PRED_FILE.exists():
        old = pd.read_csv(PRED_FILE)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(PRED_FILE, index=False, encoding="utf-8-sig")


def load_accuracy_history() -> pd.DataFrame | None:
    """저장된 예측 불러와 정확도 계산 (actual 값 있는 행만)"""
    if not PRED_FILE.exists():
        return None
    df = pd.read_csv(PRED_FILE)
    filled = df.dropna(subset=["actual_5d_return"])
    if filled.empty:
        return None
    filled["short_correct"] = (
        (filled["short_signal"] == "UP") & (filled["actual_5d_return"] > 0) |
        (filled["short_signal"] == "DOWN") & (filled["actual_5d_return"] <= 0)
    )
    return filled


# ── 리포트 출력 ──────────────────────────────────────────────
def print_report(
    preds: list[ETFPrediction],
    short_score: ModelScore,
    med_score: ModelScore,
    feat_imp: pd.Series,
    n_samples: int,
    today: str,
) -> None:
    bar = "=" * 72
    print(f"\n{bar}")
    print(f"  ETF 방향성 예측 리포트  |  {today}")
    print(bar)

    # ── 모델 정보 ────────────────────────────────────────────
    up_ratio = sum(1 for p in preds if p.short_signal == "UP") / max(len(preds), 1) * 100
    bull_ratio = sum(1 for p in preds if p.med_signal == "BULL") / max(len(preds), 1) * 100

    print(f"\n  ■ 데이터 · 모델 개요\n")
    print(f"  학습 샘플: {n_samples:,}개  |  ETF {len(preds)}개 예측")
    print(f"  단기 UP 비율: {up_ratio:.0f}%  |  중기 BULL 비율: {bull_ratio:.0f}%\n")

    # ── 피처 중요도 ─────────────────────────────────────────
    if not feat_imp.empty:
        print(f"  XGBoost 피처 중요도 (상위 6개)")
        for feat, imp in feat_imp.head(6).items():
            bar_len = int(imp * 200)
            print(f"  {feat:<16} {imp:.3f}  {'▓' * bar_len}")
        print()

    # ── 교차검증 성과 ────────────────────────────────────────
    print(f"{'─'*72}")
    print(f"\n  ■ 모델 교차검증 성과 (TimeSeriesSplit 5-Fold)\n")
    for sc in [short_score, med_score]:
        grade = ("우수" if sc.accuracy >= 60 else "보통" if sc.accuracy >= 55 else "기준선 수준")
        print(f"  [{sc.name}]")
        print(f"    정확도:  {sc.accuracy:.1f}%  ({grade})   |  AUC: {sc.auc:.3f}  |  F1: {sc.f1:.3f}")
        if sc.precision > 0:
            print(f"    정밀도:  {sc.precision:.3f}   |  재현율: {sc.recall:.3f}")
        print(f"    학습: {sc.n_train:,}샘플  /  검증: {sc.n_val:,}샘플")
        print()
    print(f"  ※ 기준선 = 50% (무작위 분류). 금융 예측의 특성상 55~65%면 실용적")

    # ── ETF별 예측 ───────────────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"\n  ■ ETF별 예측 결과\n")

    SIG = {"UP": "▲", "DOWN": "▼", "BULL": "▲", "BEAR": "▼", "N/A": "─"}

    # 단기 (UP 확률 내림차순)
    sorted_short = sorted(preds, key=lambda p: p.short_prob if p.short_signal == "UP" else 1 - p.short_prob, reverse=True)
    print(f"  ── 단기(5일) — XGBoost\n")
    print(f"  {'ETF명':<26} {'신호':>4} {'확률':>6} {'RSI':>6} {'BB위치':>7} {'1M':>7} {'거래량추세':>8}")
    print(f"  {'─'*68}")
    for p in sorted_short:
        sig_mark = SIG.get(p.short_signal, "─")
        prob_disp = p.short_prob if p.short_signal == "UP" else 1 - p.short_prob
        print(
            f"  {p.name:<26} {sig_mark}{p.short_signal:<4} {prob_disp*100:>5.1f}%"
            f"  {p.rsi:>5.1f}  {p.bb_pos:>+6.2f}  {p.mom_20d*100:>+5.1f}%  {p.vol_trend:>6.2f}x"
        )

    # 중기 (BULL 확률 내림차순)
    sorted_med = sorted(preds, key=lambda p: p.med_prob if p.med_signal == "BULL" else 1 - p.med_prob, reverse=True)
    print(f"\n  ── 중기(20일) — MLP 신경망\n")
    print(f"  {'ETF명':<26} {'신호':>5} {'확률':>6} {'5D모멘텀':>9} {'변동성추세':>9}")
    print(f"  {'─'*60}")
    for p in sorted_med:
        sig_mark = SIG.get(p.med_signal, "─")
        prob_disp = p.med_prob if p.med_signal == "BULL" else 1 - p.med_prob
        print(
            f"  {p.name:<26} {sig_mark}{p.med_signal:<5} {prob_disp*100:>5.1f}%"
            f"  {p.mom_5d*100:>+7.2f}%  {p.vol_trend:>7.2f}x"
        )

    # ── 합의 신호 (양쪽 모두 일치) ───────────────────────────
    consensus_up   = [p for p in preds if p.short_signal == "UP"   and p.med_signal == "BULL"]
    consensus_down = [p for p in preds if p.short_signal == "DOWN" and p.med_signal == "BEAR"]

    if consensus_up or consensus_down:
        print(f"\n{'─'*72}")
        print(f"\n  ■ 합의 신호 (단기+중기 일치)\n")
        if consensus_up:
            print(f"  ▲ 강세 합의 ({len(consensus_up)}개):")
            for p in sorted(consensus_up, key=lambda x: x.short_prob, reverse=True):
                print(f"    · {p.name:<26} 단기 {p.short_prob*100:.0f}%  중기 {p.med_prob*100:.0f}%")
        if consensus_down:
            print(f"\n  ▼ 약세 합의 ({len(consensus_down)}개):")
            for p in sorted(consensus_down, key=lambda x: x.short_prob):
                print(f"    · {p.name:<26} 단기 {(1-p.short_prob)*100:.0f}%  중기 {(1-p.med_prob)*100:.0f}%")

    # ── 저장 안내 ────────────────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  예측 저장: {PRED_FILE}")

    # ── 누적 정확도 ─────────────────────────────────────────
    hist = load_accuracy_history()
    if hist is not None:
        acc = hist["short_correct"].mean() * 100
        n   = len(hist)
        print(f"  누적 정확도 ({n}건): {acc:.1f}%")
    else:
        print(f"  누적 정확도: 아직 실제값 없음 (5거래일 후 자동 업데이트 가능)")

    print(f"\n{bar}")
    print(f"  ✅ 5단계 완료. 다음: python recommender.py (6단계 추천 리포트)")
    print(f"{bar}\n")


# ── 진입점 ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETF 방향성 예측 (5단계)")
    parser.add_argument("--mode", default="sample", choices=["sample", "pykrx"])
    parser.add_argument("--top",  type=int, default=20, help="예측 대상 ETF 수 (팩터 스코어 상위)")
    args = parser.parse_args()

    today = datetime.now().strftime("%Y-%m-%d")
    print("데이터 수집 중...")
    collector  = ETFDataCollector(mode=args.mode)
    price_dict = collector.get_all(periods=252)

    print("팩터 스코어 계산 중...")
    fe_engine     = FactorEngine()
    factor_df     = fe_engine.score_universe(price_dict, ETF_MASTER)
    factor_scores = factor_df.set_index("ticker")["score"]

    # 파생 제외, 팩터 상위 ETF
    valid = [
        t for t in factor_scores.index
        if t in price_dict and ETF_MASTER.loc[t, "category"] != "파생"
    ]
    top_tickers = factor_scores.reindex(valid).nlargest(args.top).index.tolist()
    top_price   = {t: price_dict[t] for t in top_tickers}

    print(f"피처 엔지니어링 중... ({len(top_tickers)}개 ETF)")
    fe      = FeatureEngineer()
    builder = DatasetBuilder(fe)

    # 단기 데이터셋
    print("XGBoost 모델 학습 중...")
    X_short, y_short = builder.build(top_price, ShortTermPredictor.HORIZON, ShortTermPredictor.THRESHOLD)
    short_pred = ShortTermPredictor()
    short_score = short_pred.train_validate(X_short, y_short)

    # 중기 데이터셋
    print("MLP 모델 학습 중...")
    X_med, y_med = builder.build(top_price, MedTermPredictor.HORIZON, MedTermPredictor.THRESHOLD)
    med_pred = MedTermPredictor()
    med_score = med_pred.train_validate(X_med, y_med)

    # 최신 피처 → 각 ETF 예측
    latest = builder.latest_features(top_price)
    predictions: list[ETFPrediction] = []

    for ticker in top_tickers:
        if ticker not in latest:
            continue
        x = latest[ticker].reindex(FEATURE_COLS).fillna(0)
        ss, sp = short_pred.predict(x)
        ms, mp = med_pred.predict(x)
        predictions.append(ETFPrediction(
            ticker=ticker,
            name=ETF_MASTER.loc[ticker, "name"],
            category=ETF_MASTER.loc[ticker, "category"],
            short_signal=ss, short_prob=sp,
            med_signal=ms,   med_prob=mp,
            rsi=float(x["rsi_14"]),
            bb_pos=float(x["bb_pos"]),
            mom_5d=float(x["mom_5d"]),
            mom_20d=float(x["mom_20d"]),
            vol_trend=float(x["vol_trend"]),
        ))

    save_predictions(predictions, today)
    feat_imp = short_pred.feature_importance()
    n_samples = len(X_short)

    print_report(predictions, short_score, med_score, feat_imp, n_samples, today)
