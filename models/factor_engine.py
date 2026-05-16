"""
팩터 스코어링 엔진
모멘텀 · 퀄리티 · 밸류 · 유동성 팩터 계산 및 종합 점수 산출
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional


# ── 팩터 가중치 설정 ────────────────────────────────────────
@dataclass
class FactorWeights:
    momentum_1m:  float = 0.15   # 단기 모멘텀
    momentum_3m:  float = 0.25   # 중기 모멘텀 (핵심)
    momentum_6m:  float = 0.10   # 장기 모멘텀
    quality_sharpe: float = 0.15 # 위험조정 수익률
    quality_vol:  float = 0.15   # 변동성 역수 (낮을수록 유리)
    liquidity_aum: float = 0.10  # AUM 유동성
    liquidity_vol: float = 0.10  # 거래량 모멘텀


@dataclass
class ETFFactors:
    """ETF 개별 팩터 결과 컨테이너"""
    ticker:       str
    name:         str
    category:     str
    theme:        str
    aum_억:       float
    expense_pct:  float
    close_last:   float

    # 모멘텀
    mom_1m:   float = 0.0
    mom_3m:   float = 0.0
    mom_6m:   float = 0.0
    mom_12m:  float = 0.0

    # 퀄리티
    vol_20d:  float = 0.0   # 연환산 변동성 (%)
    vol_60d:  float = 0.0
    sharpe:   float = 0.0
    calmar:   float = 0.0

    # 리스크
    mdd:      float = 0.0   # 최대 낙폭 (%)
    var_95:   float = 0.0   # 95% VaR (일별)

    # 유동성
    vol_ratio:  float = 1.0  # 단기/장기 거래량 비율
    data_days:  int   = 0

    # 종합
    score:           float = 0.0
    score_components: dict = field(default_factory=dict)
    signal:          str   = "HOLD"   # BUY / HOLD / SELL
    confidence:      str   = "LOW"    # HIGH / MED / LOW


class FactorEngine:
    """ETF 팩터 계산 및 스코어링 엔진"""

    def __init__(self, weights: FactorWeights = None, rf_annual: float = 0.035):
        self.weights = weights or FactorWeights()
        self.rf_daily = rf_annual / 252

    # ── 단일 ETF 팩터 계산 ─────────────────────────────────
    def compute(self, ticker: str, price_df: pd.DataFrame, meta: dict) -> Optional[ETFFactors]:
        """
        price_df: DatetimeIndex, 'close' & 'volume' 컬럼 필수
        meta:     ETF_MASTER 한 행 (dict 또는 pd.Series)
        """
        if price_df.empty or len(price_df) < 20:
            return None

        close = price_df["close"].dropna()
        volume = price_df["volume"].dropna()
        n = len(close)

        # ── 모멘텀 계산 ────────────────────────────────────
        def safe_mom(periods):
            if n > periods:
                return (close.iloc[-1] / close.iloc[-periods] - 1) * 100
            return np.nan

        mom_1m  = safe_mom(21)
        mom_3m  = safe_mom(63)
        mom_6m  = safe_mom(126)
        mom_12m = safe_mom(252)

        # ── 퀄리티 계산 ────────────────────────────────────
        daily_ret = close.pct_change().dropna()

        vol_20d = daily_ret.tail(20).std() * np.sqrt(252) * 100
        vol_60d = daily_ret.tail(60).std() * np.sqrt(252) * 100 if n >= 60 else vol_20d

        excess_ret = daily_ret - self.rf_daily
        sharpe = (
            (excess_ret.mean() / excess_ret.std()) * np.sqrt(252)
            if excess_ret.std() > 0 else 0.0
        )

        # 최대 낙폭 (MDD)
        roll_max = close.cummax()
        drawdown = (close / roll_max - 1) * 100
        mdd = drawdown.min()

        # 칼마 비율 (연수익률 / |MDD|)
        annual_ret = (close.iloc[-1] / close.iloc[0]) ** (252 / n) - 1
        calmar = (annual_ret * 100) / abs(mdd) if mdd < -0.1 else 0.0

        # 95% VaR (히스토리컬)
        var_95 = float(np.percentile(daily_ret, 5)) * 100

        # ── 유동성 ────────────────────────────────────────
        vol_ratio = (
            volume.tail(5).mean() / volume.tail(60).mean()
            if len(volume) >= 60 else 1.0
        )

        # ── 종합 스코어 (0~100) ────────────────────────────
        W = self.weights
        aum_score = min(float(meta.get("aum", 0)) / 8500 * 100, 100)

        def normalize_mom(val, cap=30):
            if np.isnan(val):
                return 50.0  # 데이터 부족 시 중립
            return min(max((val / cap) * 50 + 50, 0), 100)

        def normalize_vol(val, low=5, high=50):
            """낮은 변동성이 높은 점수"""
            return max(0, min((high - val) / (high - low) * 100, 100))

        def normalize_sharpe(val, low=-2, high=3):
            return max(0, min((val - low) / (high - low) * 100, 100))

        components = {
            "mom_1m":    normalize_mom(mom_1m, 15)  * W.momentum_1m,
            "mom_3m":    normalize_mom(mom_3m, 30)  * W.momentum_3m,
            "mom_6m":    normalize_mom(mom_6m, 40)  * W.momentum_6m,
            "sharpe":    normalize_sharpe(sharpe)   * W.quality_sharpe,
            "vol":       normalize_vol(vol_20d)      * W.quality_vol,
            "aum":       aum_score                   * W.liquidity_aum,
            "vol_ratio": min(vol_ratio * 50, 100)    * W.liquidity_vol,
        }
        score = sum(components.values())

        # ── 매매 신호 ─────────────────────────────────────
        if score >= 65 and not np.isnan(mom_3m) and mom_3m > 5:
            signal, confidence = "BUY",  "HIGH" if score >= 75 else "MED"
        elif score <= 35 or (not np.isnan(mom_3m) and mom_3m < -10):
            signal, confidence = "SELL", "HIGH" if score <= 25 else "MED"
        else:
            signal, confidence = "HOLD", "MED" if 40 <= score <= 60 else "LOW"

        return ETFFactors(
            ticker=ticker,
            name=str(meta.get("name", "")),
            category=str(meta.get("category", "")),
            theme=str(meta.get("theme", "")),
            aum_억=float(meta.get("aum", 0)),
            expense_pct=float(meta.get("expense", 0)),
            close_last=float(close.iloc[-1]),
            mom_1m=round(mom_1m, 2) if not np.isnan(mom_1m) else 0.0,
            mom_3m=round(mom_3m, 2) if not np.isnan(mom_3m) else 0.0,
            mom_6m=round(mom_6m, 2) if not np.isnan(mom_6m) else 0.0,
            mom_12m=round(mom_12m, 2) if not np.isnan(mom_12m) else 0.0,
            vol_20d=round(vol_20d, 2),
            vol_60d=round(vol_60d, 2),
            sharpe=round(sharpe, 3),
            calmar=round(calmar, 3),
            mdd=round(mdd, 2),
            var_95=round(var_95, 3),
            vol_ratio=round(float(vol_ratio), 3),
            data_days=n,
            score=round(score, 1),
            score_components={k: round(v, 2) for k, v in components.items()},
            signal=signal,
            confidence=confidence,
        )

    # ── 전체 유니버스 스코어링 ─────────────────────────────
    def score_universe(
        self,
        price_data: dict[str, pd.DataFrame],
        etf_master: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        price_data: {ticker: OHLCV DataFrame}
        etf_master: ETF_MASTER DataFrame
        returns: 팩터 결과 DataFrame (score 기준 정렬)
        """
        results = []
        for ticker, df in price_data.items():
            if ticker not in etf_master.index:
                continue
            meta = etf_master.loc[ticker].to_dict()
            meta["ticker"] = ticker
            factor = self.compute(ticker, df, meta)
            if factor:
                results.append(factor.__dict__)

        df_out = pd.DataFrame(results)
        if df_out.empty:
            return df_out

        # 순위 컬럼 추가
        df_out["rank"] = df_out["score"].rank(ascending=False).astype(int)
        df_out = df_out.sort_values("score", ascending=False).reset_index(drop=True)

        # 스코어 분위 (Quintile)
        df_out["quintile"] = pd.qcut(
            df_out["score"], q=5, labels=["Q5", "Q4", "Q3", "Q2", "Q1"]
        )
        return df_out

    # ── 카테고리별 요약 ────────────────────────────────────
    def category_summary(self, factor_df: pd.DataFrame) -> pd.DataFrame:
        return (
            factor_df.groupby("category")
            .agg(
                count=("ticker", "count"),
                avg_score=("score", "mean"),
                avg_mom3m=("mom_3m", "mean"),
                avg_sharpe=("sharpe", "mean"),
                avg_mdd=("mdd", "mean"),
            )
            .round(2)
            .sort_values("avg_score", ascending=False)
        )


# ── CLI 실행 ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/etf_model")
    from data.etf_universe import ETFDataCollector, ETF_MASTER

    collector = ETFDataCollector(mode="sample")
    price_data = collector.get_all()

    engine = FactorEngine()
    factor_df = engine.score_universe(price_data, ETF_MASTER)

    print("=" * 70)
    print("ETF 팩터 스코어 순위")
    print("=" * 70)
    display_cols = ["rank", "name", "category", "mom_3m", "vol_20d",
                    "sharpe", "mdd", "score", "signal", "confidence"]
    print(factor_df[display_cols].to_string(index=False))

    print("\n" + "=" * 70)
    print("카테고리별 평균 점수")
    print("=" * 70)
    print(engine.category_summary(factor_df).to_string())

    buy_signals = factor_df[factor_df["signal"] == "BUY"]
    print(f"\n매수 신호: {len(buy_signals)}개 ETF")
    print(buy_signals[["name", "score", "confidence"]].to_string(index=False))
