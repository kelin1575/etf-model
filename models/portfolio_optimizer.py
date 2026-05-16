"""
포트폴리오 최적화 엔진
최대샤프 · 최소분산 · 리스크패리티 · 팩터가중 전략
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PortfolioResult:
    """포트폴리오 최적화 결과"""
    strategy:     str
    weights:      dict[str, float]        # {ticker: weight}
    annual_return: float
    annual_vol:   float
    sharpe:       float
    mdd:          float
    calmar:       float
    var_95:       float
    diversification: float                # 포트폴리오 변동성 / 가중평균 개별 변동성
    n_effective:  float                   # 유효 종목 수 (1/HHI)
    rebalance_freq: str = "월별"


class PortfolioOptimizer:
    """
    ETF 포트폴리오 최적화 엔진
    
    사용법:
        optimizer = PortfolioOptimizer(returns_df, etf_master)
        result = optimizer.optimize("sharpe")
        print(result.weights)
    """

    def __init__(
        self,
        returns_df: pd.DataFrame,      # 일별 수익률 (날짜 × 티커)
        etf_master: pd.DataFrame,       # ETF 마스터 정보
        rf_annual: float = 0.035,       # 무위험이자율
        min_weight: float = 0.02,       # 개별 ETF 최소 비중
        max_weight: float = 0.35,       # 개별 ETF 최대 비중
    ):
        self.returns   = returns_df.dropna(axis=1, how="all")
        self.master    = etf_master
        self.rf        = rf_annual / 252
        self.tickers   = list(self.returns.columns)
        self.n         = len(self.tickers)
        self.min_w     = min_weight
        self.max_w     = max_weight

        # 연율화 통계
        self.mean_ret  = self.returns.mean()
        self.cov       = self.returns.cov()
        self.ann_ret   = self.mean_ret * 252
        self.ann_cov   = self.cov * 252

    # ── 포트폴리오 통계 ────────────────────────────────────
    def _stats(self, w: np.ndarray) -> tuple[float, float, float]:
        """(연수익률, 연변동성, 샤프비율) 반환"""
        w = np.array(w)
        ret = float(w @ self.ann_ret.values)
        std = float(np.sqrt(w @ self.ann_cov.values @ w))
        sharpe = (ret - self.rf * 252) / std if std > 0 else 0.0
        return ret, std, sharpe

    def _mdd(self, w: np.ndarray) -> float:
        """포트폴리오 MDD 계산"""
        port_ret = self.returns.values @ w
        cum = np.cumprod(1 + port_ret)
        roll_max = np.maximum.accumulate(cum)
        dd = (cum / roll_max - 1) * 100
        return float(dd.min())

    def _build_result(self, strategy: str, w: np.ndarray) -> PortfolioResult:
        w = w / w.sum()  # 정규화
        ret, std, sharpe = self._stats(w)
        mdd = self._mdd(w)
        calmar = (ret * 100) / abs(mdd) if mdd < -0.01 else 0.0

        # 95% VaR (히스토리컬)
        port_daily = self.returns.values @ w
        var_95 = float(np.percentile(port_daily, 5)) * 100

        # 분산화 비율
        ind_vols = np.sqrt(np.diag(self.ann_cov.values))
        weighted_ind_vol = float(w @ ind_vols)
        diversification = std / weighted_ind_vol if weighted_ind_vol > 0 else 1.0

        # 유효 종목 수 (HHI 역수)
        hhi = float(np.sum(w**2))
        n_effective = 1.0 / hhi if hhi > 0 else self.n

        return PortfolioResult(
            strategy=strategy,
            weights={tk: round(float(w[i]), 6) for i, tk in enumerate(self.tickers)},
            annual_return=round(ret * 100, 2),
            annual_vol=round(std * 100, 2),
            sharpe=round(sharpe, 3),
            mdd=round(mdd, 2),
            calmar=round(calmar, 3),
            var_95=round(var_95, 3),
            diversification=round(diversification, 4),
            n_effective=round(n_effective, 1),
        )

    # ── 최적화 전략들 ────────────────────────────────────
    def max_sharpe(self, category_constraints: dict = None) -> PortfolioResult:
        """최대 샤프비율 포트폴리오 (Mean-Variance Optimization)"""
        bounds = [(self.min_w, self.max_w)] * self.n
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

        # 카테고리 제약 추가 (예: 국내주식 최대 50%)
        if category_constraints:
            for cat, (lo, hi) in category_constraints.items():
                idx = [i for i, tk in enumerate(self.tickers)
                       if tk in self.master.index
                       and self.master.loc[tk, "category"] == cat]
                if idx:
                    cons.append({
                        "type": "ineq",
                        "fun": lambda w, i=idx, lo=lo: np.sum(w[i]) - lo
                    })
                    cons.append({
                        "type": "ineq",
                        "fun": lambda w, i=idx, hi=hi: hi - np.sum(w[i])
                    })

        w0 = np.ones(self.n) / self.n
        res = minimize(
            lambda w: -self._stats(w)[2],
            w0, method="SLSQP", bounds=bounds, constraints=cons,
            options={"maxiter": 2000, "ftol": 1e-9}
        )
        return self._build_result("최대샤프", res.x)

    def min_variance(self) -> PortfolioResult:
        """최소 분산 포트폴리오"""
        bounds = [(self.min_w, self.max_w)] * self.n
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        res = minimize(
            lambda w: self._stats(w)[1],
            np.ones(self.n) / self.n,
            method="SLSQP", bounds=bounds, constraints=cons,
            options={"maxiter": 2000}
        )
        return self._build_result("최소분산", res.x)

    def risk_parity(self) -> PortfolioResult:
        """리스크 패리티 — 모든 ETF의 리스크 기여도 균등화"""
        cov = self.cov.values
        target = np.ones(self.n) / self.n  # 균등 리스크 기여 목표

        def obj(w):
            w = np.maximum(w, 1e-8)
            port_var = w @ cov @ w
            mrc = cov @ w
            rc = w * mrc / port_var     # 정규화된 리스크 기여
            return float(np.sum((rc - target) ** 2))

        res = minimize(
            obj,
            np.ones(self.n) / self.n,
            method="SLSQP",
            bounds=[(0.01, 0.50)] * self.n,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
            options={"maxiter": 3000, "ftol": 1e-10}
        )
        w = res.x / res.x.sum()
        return self._build_result("리스크패리티", w)

    def factor_weighted(self, factor_scores: pd.Series) -> PortfolioResult:
        """팩터 스코어 가중 포트폴리오 (스코어 비례 배분 후 제약 적용)"""
        scores = factor_scores.reindex(self.tickers).fillna(0)
        scores = np.maximum(scores.values, 0)

        if scores.sum() == 0:
            return self.equal_weight()

        raw_w = scores / scores.sum()
        # 상·하한 클리핑 후 재정규화
        clipped = np.clip(raw_w, self.min_w, self.max_w)
        w = clipped / clipped.sum()
        return self._build_result("팩터가중", w)

    def equal_weight(self) -> PortfolioResult:
        """동일가중 포트폴리오 (벤치마크)"""
        w = np.ones(self.n) / self.n
        return self._build_result("동일가중", w)

    # ── 전략 비교 ────────────────────────────────────────
    def compare_all(
        self,
        factor_scores: pd.Series = None,
        category_constraints: dict = None,
    ) -> pd.DataFrame:
        """4가지 전략 성과 비교 DataFrame 반환"""
        results = [
            self.equal_weight(),
            self.min_variance(),
            self.risk_parity(),
            self.max_sharpe(category_constraints),
        ]
        if factor_scores is not None:
            results.append(self.factor_weighted(factor_scores))

        rows = []
        for r in results:
            rows.append({
                "전략":        r.strategy,
                "연수익률(%)":  r.annual_return,
                "연변동성(%)":  r.annual_vol,
                "샤프비율":     r.sharpe,
                "MDD(%)":      r.mdd,
                "칼마비율":     r.calmar,
                "VaR95(%)":    r.var_95,
                "유효종목수":   r.n_effective,
            })
        return pd.DataFrame(rows)

    def weights_table(self, result: PortfolioResult) -> pd.DataFrame:
        """포트폴리오 비중 상세 테이블"""
        rows = []
        for tk, w in result.weights.items():
            if w < 0.001:
                continue
            meta = self.master.loc[tk] if tk in self.master.index else {}
            rows.append({
                "ticker":   tk,
                "name":     meta.get("name", tk) if hasattr(meta, "get") else tk,
                "category": meta.get("category", "") if hasattr(meta, "get") else "",
                "theme":    meta.get("theme", "") if hasattr(meta, "get") else "",
                "weight_pct": round(w * 100, 1),
            })
        return (
            pd.DataFrame(rows)
            .sort_values("weight_pct", ascending=False)
            .reset_index(drop=True)
        )


# ── CLI 실행 ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/etf_model")
    from data.etf_universe import ETFDataCollector, ETF_MASTER
    from models.factor_engine import FactorEngine

    # 데이터 수집
    collector = ETFDataCollector(mode="sample")
    price_data = collector.get_all()

    # 수익률 매트릭스 (인버스 제외)
    exclude = ["114800"]
    tickers = [tk for tk in price_data if tk not in exclude]
    close_matrix = pd.DataFrame(
        {tk: price_data[tk]["close"] for tk in tickers}
    ).dropna()
    returns_df = close_matrix.pct_change().dropna()

    # 팩터 스코어
    engine = FactorEngine()
    factor_df = engine.score_universe(price_data, ETF_MASTER)
    factor_scores = factor_df.set_index("ticker")["score"]

    # 최적화
    optimizer = PortfolioOptimizer(
        returns_df, ETF_MASTER,
        min_weight=0.02, max_weight=0.35
    )

    # 카테고리 제약 (국내주식 15~55%, 채권 5~25%)
    cat_constraints = {
        "국내주식": (0.15, 0.55),
        "채권":    (0.05, 0.25),
    }

    print("=" * 65)
    print("포트폴리오 전략 비교")
    print("=" * 65)
    comparison = optimizer.compare_all(factor_scores, cat_constraints)
    print(comparison.to_string(index=False))

    print("\n" + "=" * 65)
    print("최대 샤프비율 포트폴리오 — 비중 상세")
    print("=" * 65)
    best = optimizer.max_sharpe(cat_constraints)
    wt = optimizer.weights_table(best)
    print(wt.to_string(index=False))
    print(f"\n유효 종목 수: {best.n_effective:.1f}개")
    print(f"분산화 비율: {best.diversification:.3f}")
