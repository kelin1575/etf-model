"""
3단계: 백테스팅 엔진
일별 포트폴리오 가치 시뮬레이션 + 성과 지표 계산 + 워크포워드 테스트
실행: python backtest.py [--mode sample] [--strategy sharpe|minvar|rp|ew]
"""

import sys
import io
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from data.etf_universe import ETFDataCollector, ETF_MASTER
from models.factor_engine import FactorEngine
from models.portfolio_optimizer import PortfolioOptimizer


# ── 설정 ─────────────────────────────────────────────────────
@dataclass
class BacktestConfig:
    commission_pct: float = 0.015   # 수수료 (%)
    sell_tax_pct:   float = 0.18    # 매도세 (%)
    slippage_pct:   float = 0.10    # 슬리피지 (%)
    rebalance_freq: str   = "ME"    # ME=월말  QE=분기말


# ── 결과 컨테이너 ─────────────────────────────────────────────
@dataclass
class PeriodResult:
    label: str
    start: str
    end: str
    n_days: int
    total_return_pct: float
    cagr_pct: float
    annual_vol_pct: float
    sharpe: float
    mdd_pct: float
    calmar: float
    win_rate_pct: float
    avg_turnover_pct: float          # 월평균 회전율 (%)
    total_cost_bp: float             # 기간 총 거래비용 (bps)
    equity: pd.Series = field(default_factory=pd.Series)
    monthly_returns: pd.Series = field(default_factory=pd.Series)


@dataclass
class WalkForwardResult:
    fold: int
    train_period: str
    test_period: str
    strategy: str
    in_cagr: float
    in_sharpe: float
    in_mdd: float
    out_cagr: float
    out_sharpe: float
    out_mdd: float
    efficiency: float    # out_sharpe / in_sharpe (과최적화 지표)


# ── 백테스팅 엔진 ─────────────────────────────────────────────
class BacktestEngine:

    BUY_EXCLUDED  = ["파생"]        # 매수 제외 카테고리 (레버리지·인버스)
    AUM_MIN_억    = 100             # 최소 AUM 기준

    def __init__(self, cfg: BacktestConfig = None):
        self.cfg = cfg or BacktestConfig()

    @property
    def _buy_cost(self) -> float:
        return (self.cfg.commission_pct + self.cfg.slippage_pct) / 100

    @property
    def _sell_cost(self) -> float:
        return (self.cfg.commission_pct + self.cfg.sell_tax_pct + self.cfg.slippage_pct) / 100

    # ── 단일 기간 백테스트 ───────────────────────────────────
    def run(
        self,
        weights: pd.Series,
        close_matrix: pd.DataFrame,
        label: str = "백테스트",
    ) -> PeriodResult:
        """
        일별 포트폴리오 가치 시뮬레이션
        - 월별(or 분기별) 리밸런싱
        - 수수료 0.015% · 매도세 0.18% · 슬리피지 0.1% 반영
        - 드리프트 후 목표 비중 복귀
        """
        tickers = [t for t in weights.index if t in close_matrix.columns]
        w_target = weights.reindex(tickers).fillna(0)
        if w_target.sum() == 0:
            raise ValueError("유효한 가중치 없음")
        w_target /= w_target.sum()

        close = close_matrix[tickers].ffill().dropna(how="all")
        rets  = close.pct_change().fillna(0)

        equity        = np.ones(len(rets))
        curr_w        = w_target.values.copy()
        total_cost    = 0.0
        turnovers     = []

        rebal_set = set(
            rets.resample(self.cfg.rebalance_freq).last().index.tolist()
        )

        for i in range(1, len(rets)):
            r = rets.iloc[i].values

            # 일별 수익률 반영
            port_ret  = float(np.dot(curr_w, r))
            equity[i] = equity[i - 1] * (1 + port_ret)

            # 가중치 드리프트
            curr_w = curr_w * (1 + r)
            s = curr_w.sum()
            if s > 0:
                curr_w /= s

            # 리밸런싱
            if rets.index[i] in rebal_set:
                diff      = w_target.values - curr_w
                buy_amt   = diff[diff > 0].sum()
                sell_amt  = (-diff[diff < 0]).sum()
                turnover  = (buy_amt + sell_amt) / 2
                cost      = buy_amt * self._buy_cost + sell_amt * self._sell_cost
                equity[i] *= (1 - cost)
                total_cost += cost
                turnovers.append(turnover * 100)
                curr_w = w_target.values.copy()

        eq = pd.Series(equity, index=rets.index)
        return self._build_result(label, eq, turnovers, total_cost)

    def _build_result(
        self,
        label: str,
        eq: pd.Series,
        turnovers: list,
        total_cost: float,
    ) -> PeriodResult:
        """성과 지표 계산"""
        ret = eq.pct_change().dropna()
        n_years = max(len(eq) / 252, 1 / 252)

        total_return = (eq.iloc[-1] - 1) * 100
        cagr = ((eq.iloc[-1]) ** (1 / n_years) - 1) * 100
        vol  = float(ret.std() * np.sqrt(252)) * 100

        sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0

        rolling_max = eq.cummax()
        dd  = (eq - rolling_max) / rolling_max
        mdd = float(dd.min()) * 100

        calmar = cagr / abs(mdd) if mdd < -0.01 else 0.0

        monthly = eq.resample("ME").last().pct_change().dropna()
        win_rate = float((monthly > 0).mean()) * 100 if len(monthly) > 0 else 0.0

        return PeriodResult(
            label=label,
            start=eq.index[0].strftime("%Y-%m-%d"),
            end=eq.index[-1].strftime("%Y-%m-%d"),
            n_days=len(eq),
            total_return_pct=round(total_return, 2),
            cagr_pct=round(cagr, 2),
            annual_vol_pct=round(vol, 2),
            sharpe=round(sharpe, 3),
            mdd_pct=round(mdd, 2),
            calmar=round(calmar, 3),
            win_rate_pct=round(win_rate, 1),
            avg_turnover_pct=round(float(np.mean(turnovers)) if turnovers else 0, 1),
            total_cost_bp=round(total_cost * 10000, 1),
            equity=eq,
            monthly_returns=monthly,
        )

    # ── 전략 비교 ────────────────────────────────────────────
    def compare_strategies(
        self,
        close_matrix: pd.DataFrame,
        factor_scores: pd.Series,
        cat_constraints: dict | None = None,
    ) -> list[PeriodResult]:
        """5개 전략 백테스트 결과 비교"""
        tickers = [
            t for t in close_matrix.columns
            if t in ETF_MASTER.index
            and ETF_MASTER.loc[t, "category"] not in self.BUY_EXCLUDED
            and ETF_MASTER.loc[t, "aum"] >= self.AUM_MIN_억
        ]
        close = close_matrix[tickers].dropna(thresh=60, axis=1)
        rets  = close.pct_change().dropna()

        opt = PortfolioOptimizer(rets, ETF_MASTER, min_weight=0.02, max_weight=0.35)
        fs  = factor_scores.reindex(rets.columns).dropna()

        strategies = {
            "동일가중":  pd.Series(opt.equal_weight().weights),
            "최소분산":  pd.Series(opt.min_variance().weights),
            "리스크패리티": pd.Series(opt.risk_parity().weights),
            "최대샤프":  pd.Series(opt.max_sharpe().weights),
            "팩터가중":  pd.Series(opt.factor_weighted(fs).weights),
        }

        results = []
        for name, w in strategies.items():
            try:
                r = self.run(w, close, label=name)
                results.append(r)
            except Exception as e:
                print(f"  [{name}] 실패: {e}")
        return results

    # ── 워크포워드 테스트 ────────────────────────────────────
    def walk_forward(
        self,
        close_matrix: pd.DataFrame,
        strategy: str = "sharpe",
        train_days: int = 126,
        test_days: int  = 63,
    ) -> list[WalkForwardResult]:
        """
        워크포워드(롤링) 테스트 — 과최적화 탐지
        훈련(126일, 약 6개월) → 검증(63일, 약 3개월) 순환
        efficiency = 검증 샤프 / 훈련 샤프  (1에 가까울수록 과최적화 없음)
        """
        tickers = [
            t for t in close_matrix.columns
            if t in ETF_MASTER.index
            and ETF_MASTER.loc[t, "category"] not in self.BUY_EXCLUDED
            and ETF_MASTER.loc[t, "aum"] >= self.AUM_MIN_억
        ]
        close = close_matrix[tickers].dropna(thresh=40, axis=1)

        strat_map_key = {"sharpe": "최대샤프", "minvar": "최소분산",
                         "rp": "리스크패리티", "ew": "동일가중"}
        strat_label = strat_map_key.get(strategy, strategy)

        results  = []
        total    = len(close)
        start    = train_days
        fold     = 1

        while start + test_days <= total:
            # ── 훈련 구간 최적화
            train_close = close.iloc[start - train_days : start]
            train_ret   = train_close.pct_change(fill_method=None)

            # 훈련 윈도우 내 30거래일 이상 데이터 있는 종목만 선택
            valid_cols = [c for c in train_ret.columns if train_ret[c].count() >= 30]
            if not valid_cols:
                start += test_days
                continue
            train_ret = train_close[valid_cols].ffill().pct_change(fill_method=None).fillna(0).iloc[1:]

            if not valid_cols:
                start += test_days
                continue

            try:
                opt = PortfolioOptimizer(train_ret, ETF_MASTER,
                                         min_weight=0.02, max_weight=0.35)
                fn_map = {
                    "sharpe": opt.max_sharpe,
                    "minvar": opt.min_variance,
                    "rp":     opt.risk_parity,
                    "ew":     opt.equal_weight,
                }
                opt_res = fn_map.get(strategy, opt.max_sharpe)()
                weights = pd.Series(opt_res.weights)
            except Exception:
                weights = pd.Series(
                    1 / len(valid_cols),
                    index=valid_cols,
                )

            # ── 인샘플 성과
            in_r  = self.run(weights, train_close, label=f"F{fold} 훈련")

            # ── 아웃샘플 성과
            test_close = close.iloc[start : start + test_days]
            out_r = self.run(weights, test_close, label=f"F{fold} 검증")

            efficiency = (out_r.sharpe / in_r.sharpe
                          if in_r.sharpe > 0.01 else float("nan"))

            results.append(WalkForwardResult(
                fold=fold,
                train_period=f"{train_close.index[0].strftime('%y/%m')}~{train_close.index[-1].strftime('%y/%m')}",
                test_period=f"{test_close.index[0].strftime('%y/%m')}~{test_close.index[-1].strftime('%y/%m')}",
                strategy=strat_label,
                in_cagr=in_r.cagr_pct,
                in_sharpe=in_r.sharpe,
                in_mdd=in_r.mdd_pct,
                out_cagr=out_r.cagr_pct,
                out_sharpe=out_r.sharpe,
                out_mdd=out_r.mdd_pct,
                efficiency=round(efficiency, 2) if not np.isnan(efficiency) else 0.0,
            ))

            start += test_days
            fold  += 1

        return results


# ── 리포트 출력 ──────────────────────────────────────────────
def print_report(
    strategy_results: list[PeriodResult],
    best: PeriodResult,
    wf_results: list[WalkForwardResult],
) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    bar = "=" * 72

    print(f"\n{bar}")
    print(f"  ETF 백테스팅 리포트  |  {now}")
    print(f"  기간: {best.start} ~ {best.end}  ({best.n_days}거래일)")
    print(f"  비용: 수수료 0.015% · 매도세 0.18% · 슬리피지 0.1%")
    print(bar)

    # ── 전략별 성과 비교 ─────────────────────────────────────
    print(f"\n  ■ 전략별 성과 비교\n")
    print(f"  {'전략':<12} {'총수익':>8} {'CAGR':>7} {'변동성':>7} "
          f"{'샤프':>7} {'MDD':>7} {'칼마':>7} {'승률':>6} {'회전율':>7} {'비용':>6}")
    print(f"  {'─'*82}")
    for r in strategy_results:
        flag = " ◀" if r.label == best.label else ""
        print(
            f"  {r.label:<12} {r.total_return_pct:>7.1f}% {r.cagr_pct:>6.1f}% "
            f"{r.annual_vol_pct:>6.1f}% {r.sharpe:>7.3f} {r.mdd_pct:>6.1f}% "
            f"{r.calmar:>7.3f} {r.win_rate_pct:>5.1f}% "
            f"{r.avg_turnover_pct:>6.1f}% {r.total_cost_bp:>5.1f}bp{flag}"
        )

    # ── 최선 전략 상세 ───────────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  ■ 최고 성과 전략: [{best.label}]\n")
    print(f"  {'지표':<18} {'값':>12}   해석")
    print(f"  {'─'*55}")
    rows = [
        ("총 수익률",      f"{best.total_return_pct:+.2f}%",   f"{best.n_days}거래일 누적"),
        ("CAGR",          f"{best.cagr_pct:+.2f}%",           "연환산 복리 수익률"),
        ("연간 변동성",     f"{best.annual_vol_pct:.2f}%",      "낮을수록 안정"),
        ("샤프비율",        f"{best.sharpe:.3f}",              ">1 양호, >2 우수"),
        ("최대낙폭(MDD)",   f"{best.mdd_pct:.2f}%",            "최대 손실 구간"),
        ("칼마비율",        f"{best.calmar:.3f}",              "CAGR/MDD (높을수록 좋음)"),
        ("월별 승률",       f"{best.win_rate_pct:.1f}%",       ">60% 양호"),
        ("월평균 회전율",   f"{best.avg_turnover_pct:.1f}%",   "낮을수록 거래비용 절약"),
        ("총 거래비용",     f"{best.total_cost_bp:.1f} bp",    f"({best.total_cost_bp/100:.2f}%)"),
    ]
    for name, val, comment in rows:
        print(f"  {name:<18} {val:>12}   {comment}")

    # ── 월별 수익률 히트맵 ──────────────────────────────────
    if not best.monthly_returns.empty:
        print(f"\n  ■ 월별 수익률\n")
        mr = best.monthly_returns * 100
        for date, ret in mr.items():
            bar_len = int(abs(ret) / 2)
            bar_str = ("▓" * bar_len if ret >= 0 else "░" * bar_len)
            sign    = "+" if ret >= 0 else ""
            print(f"  {date.strftime('%Y-%m')}  {sign}{ret:5.1f}%  {bar_str}")

    # ── 워크포워드 결과 ──────────────────────────────────────
    if wf_results:
        print(f"\n{'─'*72}")
        print(f"  ■ 워크포워드 테스트 — [{wf_results[0].strategy}] 전략\n")
        print(f"  {'폴드':<4} {'훈련 기간':<14} {'검증 기간':<14} "
              f"{'훈련CAGR':>9} {'훈련샤프':>8} {'훈련MDD':>8} "
              f"{'검증CAGR':>9} {'검증샤프':>8} {'검증MDD':>8} {'효율':>6}")
        print(f"  {'─'*96}")
        for wf in wf_results:
            eff_str = f"{wf.efficiency:.2f}" if wf.efficiency else "N/A"
            eff_mark = ("✓" if wf.efficiency >= 0.7
                        else "△" if wf.efficiency >= 0.4
                        else "✗") if wf.efficiency else " "
            print(
                f"  F{wf.fold:<3} {wf.train_period:<14} {wf.test_period:<14} "
                f"{wf.in_cagr:>8.1f}% {wf.in_sharpe:>8.3f} {wf.in_mdd:>7.1f}% "
                f"{wf.out_cagr:>8.1f}% {wf.out_sharpe:>8.3f} {wf.out_mdd:>7.1f}% "
                f"  {eff_mark}{eff_str}"
            )

        valid_eff = [wf.efficiency for wf in wf_results if wf.efficiency]
        if valid_eff:
            avg_eff = np.mean(valid_eff)
            stability = ("안정적" if avg_eff >= 0.7
                         else "보통"  if avg_eff >= 0.4
                         else "과최적화 의심")
            print(f"\n  → 평균 효율: {avg_eff:.2f}  |  전략 안정성: {stability}")
            print(f"  → 효율 해석: 검증 샤프 / 훈련 샤프 (1.0 = 완벽 일관성)")

    print(f"\n{bar}")
    print(f"  ✅ 3단계 완료. 다음: python allocator.py (4단계 분산 배분)")
    print(f"{bar}\n")


# ── 진입점 ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETF 백테스팅 엔진 (3단계)")
    parser.add_argument("--mode",     default="sample",  choices=["sample", "pykrx"])
    parser.add_argument("--strategy", default="sharpe",  choices=["sharpe", "minvar", "rp", "ew"])
    parser.add_argument("--train",    type=int, default=126, help="워크포워드 훈련 기간(거래일)")
    parser.add_argument("--test",     type=int, default=63,  help="워크포워드 검증 기간(거래일)")
    args = parser.parse_args()

    print(f"\n데이터 수집 중...")
    collector    = ETFDataCollector(mode=args.mode)
    price_dict   = collector.get_all(periods=252)
    close_matrix = pd.DataFrame(
        {tk: df["close"] for tk, df in price_dict.items()}
    ).sort_index()

    print(f"팩터 스코어 계산 중...")
    engine       = FactorEngine()
    factor_df    = engine.score_universe(price_dict, ETF_MASTER)
    factor_scores = factor_df.set_index("ticker")["score"]

    print(f"전략별 백테스트 실행 중...\n")
    bt = BacktestEngine()

    strategy_results = bt.compare_strategies(close_matrix, factor_scores)
    if not strategy_results:
        print("백테스트 결과 없음")
        sys.exit(1)

    # 선택 전략 결과 추출
    strat_name_map = {
        "sharpe": "최대샤프", "minvar": "최소분산",
        "rp": "리스크패리티", "ew": "동일가중",
    }
    target = strat_name_map.get(args.strategy, "최대샤프")
    best = next((r for r in strategy_results if r.label == target), strategy_results[0])

    print(f"워크포워드 테스트 실행 중...")
    wf_results = bt.walk_forward(
        close_matrix,
        strategy=args.strategy,
        train_days=args.train,
        test_days=args.test,
    )

    print_report(strategy_results, best, wf_results)
