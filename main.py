"""
ETF 투자 모델 — 1단계 메인 실행 파일
실행: python main.py [--mode sample|pykrx] [--strategy sharpe|minvar|rp|factor]
"""

import sys
import io
import argparse
import pandas as pd
import numpy as np
from datetime import datetime

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from data.etf_universe import ETFDataCollector, ETF_MASTER, get_new_listings
from models.factor_engine import FactorEngine, FactorWeights
from models.portfolio_optimizer import PortfolioOptimizer


def run_pipeline(mode: str = "sample", strategy: str = "sharpe"):
    """전체 파이프라인 실행"""

    print("\n" + "=" * 70)
    print(f"  ETF 투자 모델 1단계  |  데이터: {mode}  |  전략: {strategy}")
    print(f"  실행 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ── 1. 데이터 수집 ────────────────────────────────────
    print("\n[1/4] ETF 데이터 수집 중...")
    collector = ETFDataCollector(mode=mode)
    price_data = collector.get_all()
    print(f"  → {len(price_data)}개 ETF 수집 완료")

    # 신규 상장 ETF 출력
    new_etfs = get_new_listings(90)
    print(f"\n  ■ 최근 3개월 신규 상장 ETF ({len(new_etfs)}개):")
    for _, row in new_etfs.iterrows():
        print(f"    · {row['name']:<25} | AUM {row['aum']:,}억 | 상장일 {row['listed']}")

    # ── 2. 팩터 스코어링 ──────────────────────────────────
    print("\n[2/4] 팩터 스코어 계산 중...")
    engine = FactorEngine()
    factor_df = engine.score_universe(price_data, ETF_MASTER)
    print(f"  → {len(factor_df)}개 ETF 스코어링 완료")

    # 상위 ETF 출력
    top_n = factor_df.head(8)
    print(f"\n  ■ 팩터 스코어 TOP 8:")
    print(f"  {'순위':<4} {'ETF명':<26} {'카테고리':<8} {'3M모멘텀':>8} {'변동성':>7} {'샤프':>7} {'MDD':>7} {'점수':>6} {'신호'}")
    print("  " + "-" * 80)
    for _, r in top_n.iterrows():
        print(
            f"  {int(r['rank']):<4} {r['name']:<26} {r['category']:<8} "
            f"{r['mom_3m']:>7.1f}%  {r['vol_20d']:>6.1f}%  {r['sharpe']:>6.2f}  "
            f"{r['mdd']:>6.1f}%  {r['score']:>5.1f}  "
            f"{'🟢' if r['signal']=='BUY' else '🔴' if r['signal']=='SELL' else '⚪'} {r['signal']}"
        )

    # ── 3. 포트폴리오 최적화 ──────────────────────────────
    print("\n[3/4] 포트폴리오 최적화 중...")

    # 인버스/파생 제외, 유동성 기준 필터링
    exclude_cats = ["파생"]
    tickers = [
        tk for tk in price_data
        if tk in ETF_MASTER.index
        and ETF_MASTER.loc[tk, "category"] not in exclude_cats
        and ETF_MASTER.loc[tk, "aum"] >= 100  # AUM 100억 이상
    ]

    close_matrix = pd.DataFrame(
        {tk: price_data[tk]["close"] for tk in tickers if "close" in price_data[tk].columns}
    )
    # 최소 60일 이상 데이터 있는 ETF만
    close_matrix = close_matrix.dropna(thresh=60, axis=1)
    returns_df = close_matrix.pct_change().dropna()

    optimizer = PortfolioOptimizer(
        returns_df, ETF_MASTER,
        min_weight=0.02, max_weight=0.35
    )

    factor_scores = factor_df.set_index("ticker")["score"]
    cat_constraints = {
        "국내주식": (0.10, 0.60),
        "채권":    (0.05, 0.30),
        "원자재":  (0.00, 0.20),
    }

    comparison = optimizer.compare_all(factor_scores, cat_constraints)
    print(f"\n  ■ 전략별 성과 비교:")
    print("  " + "-" * 65)
    print(f"  {'전략':<14} {'연수익률':>8} {'연변동성':>8} {'샤프':>7} {'MDD':>8} {'유효종목수':>8}")
    print("  " + "-" * 65)
    for _, r in comparison.iterrows():
        print(
            f"  {r['전략']:<14} {r['연수익률(%)']:>7.1f}%  {r['연변동성(%)']:>7.1f}%  "
            f"{r['샤프비율']:>6.3f}  {r['MDD(%)']:>7.1f}%  {r['유효종목수']:>7.1f}"
        )

    # 선택한 전략으로 최적 포트폴리오
    strat_map = {
        "sharpe": optimizer.max_sharpe,
        "minvar": optimizer.min_variance,
        "rp":     optimizer.risk_parity,
        "factor": lambda: optimizer.factor_weighted(factor_scores),
        "ew":     optimizer.equal_weight,
    }
    best = strat_map.get(strategy, optimizer.max_sharpe)()

    # ── 4. 최종 추천 포트폴리오 출력 ─────────────────────
    print(f"\n[4/4] 최종 포트폴리오 — [{best.strategy}] 전략")
    print("=" * 70)
    wt = optimizer.weights_table(best)
    print(f"\n  ■ ETF별 편입 비중:")
    print(f"  {'ETF명':<26} {'카테고리':<8} {'테마':<8} {'비중':>6}")
    print("  " + "-" * 55)
    for _, r in wt.iterrows():
        bar = "▓" * int(r["weight_pct"] / 2)
        print(f"  {r['name']:<26} {r['category']:<8} {r['theme']:<8} {r['weight_pct']:>5.1f}%  {bar}")

    print(f"\n  ■ 포트폴리오 기대 성과:")
    print(f"    · 연간 기대수익률:  {best.annual_return:+.1f}%")
    print(f"    · 연간 변동성:      {best.annual_vol:.1f}%")
    print(f"    · 샤프비율:         {best.sharpe:.3f}")
    print(f"    · 최대낙폭(MDD):   {best.mdd:.1f}%")
    print(f"    · 칼마비율:         {best.calmar:.3f}")
    print(f"    · 95% VaR(일별):   {best.var_95:.2f}%")
    print(f"    · 유효 종목 수:     {best.n_effective:.1f}개")

    print("\n" + "=" * 70)
    print("  ✅ 1단계 완료. 다음 단계: python backtest.py (3단계 백테스팅)")
    print("=" * 70 + "\n")

    return factor_df, best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETF 투자 모델 1단계")
    parser.add_argument("--mode",     default="sample", choices=["sample","pykrx","yfinance"])
    parser.add_argument("--strategy", default="sharpe", choices=["sharpe","minvar","rp","factor","ew"])
    args = parser.parse_args()

    factor_df, portfolio = run_pipeline(args.mode, args.strategy)
