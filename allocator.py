"""
4단계: 분산투자 배분 모델
자산군 상관관계 분석 · 환헤지 비교 · 경기 사이클 감지 · 사이클별 배분 추천
실행: python allocator.py [--mode sample] [--cycle auto|확장|둔화|수축|회복]
"""

import sys
import io
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field

if getattr(sys.stdout, "encoding", "").lower().replace("-", "") != "utf8":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except AttributeError:
        pass

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from data.etf_universe import ETFDataCollector, ETF_MASTER
from models.factor_engine import FactorEngine


# ── 경기 사이클별 자산군 목표 비중 (%) ───────────────────────
CYCLE_WEIGHTS: dict[str, dict[str, float]] = {
    "확장": {"국내주식": 30, "해외주식": 35, "채권":  10, "원자재": 12, "통화": 5, "부동산": 8},
    "둔화": {"국내주식": 18, "해외주식": 22, "채권":  30, "원자재": 15, "통화": 8, "부동산": 7},
    "수축": {"국내주식":  8, "해외주식": 12, "채권":  45, "원자재":  8, "통화":20, "부동산": 7},
    "회복": {"국내주식": 25, "해외주식": 30, "채권":  22, "원자재": 15, "통화": 5, "부동산": 3},
}

# 각 사이클의 대표 특성 설명
CYCLE_DESC: dict[str, str] = {
    "확장": "GDP·고용 증가, 기업이익 호조 — 위험자산 선호",
    "둔화": "성장 둔화, 금리 고점권 — 채권·원자재 방어",
    "수축": "경기침체 우려, 변동성 확대 — 현금·채권 방어",
    "회복": "침체 탈출, 유동성 개선 — 위험자산 조기 편입",
}

CATEGORIES = ["국내주식", "해외주식", "채권", "원자재", "통화", "부동산"]


# ── 결과 컨테이너 ─────────────────────────────────────────────
@dataclass
class CycleSignal:
    cycle: str
    confidence: str          # 높음 / 보통 / 낮음
    equity_mom_3m: float     # 주식 평균 3M 수익률
    bond_mom_3m: float       # 채권 평균 3M 수익률
    commodity_mom_3m: float  # 원자재 평균 3M 수익률
    vol_level: str           # 저 / 보통 / 고  (변동성 수준)
    rationale: str


@dataclass
class AllocationResult:
    cycle: str
    cat_weights: dict[str, float]       # 자산군별 비중
    etf_weights: pd.Series              # ETF별 최종 비중
    expected_return: float
    expected_vol: float
    diversification_ratio: float        # 포트폴리오vol / 가중평균 개별vol
    correlation_benefit_pct: float      # 분산 효과로 감소된 변동성 비율


# ── 핵심 엔진 ─────────────────────────────────────────────────
class AssetAllocator:

    # 환헤지 ETF 식별: 이름에 (H) 포함
    def _is_hedged(self, name: str) -> bool:
        return "(H)" in name or "(h)" in name

    def __init__(self, mode: str = "sample"):
        self.mode      = mode
        self.collector = ETFDataCollector(mode=mode)
        np.random.seed(42)

    # ── 자산군 통계 ──────────────────────────────────────────
    def category_stats(self, close_matrix: pd.DataFrame) -> pd.DataFrame:
        """자산군별 ETF 수 · AUM · 수익률 · 변동성 집계"""
        rets = close_matrix.pct_change(fill_method=None).fillna(0)
        records = []
        for cat in CATEGORIES:
            tickers = ETF_MASTER[ETF_MASTER["category"] == cat].index.tolist()
            tickers = [t for t in tickers if t in close_matrix.columns]
            if not tickers:
                continue
            cat_ret  = rets[tickers]
            mom_1m   = float(((close_matrix[tickers].iloc[-1] / close_matrix[tickers].iloc[-22]) - 1).mean() * 100)
            mom_3m   = float(((close_matrix[tickers].iloc[-1] / close_matrix[tickers].iloc[-63]) - 1).mean() * 100)
            vol_ann  = float(cat_ret.mean(axis=1).std() * np.sqrt(252) * 100)
            aum_sum  = ETF_MASTER.loc[tickers, "aum"].sum()
            records.append({
                "카테고리": cat,
                "ETF수": len(tickers),
                "AUM합계(억)": int(aum_sum),
                "1M수익률": round(mom_1m, 1),
                "3M수익률": round(mom_3m, 1),
                "연변동성": round(vol_ann, 1),
            })
        return pd.DataFrame(records).set_index("카테고리")

    # ── 상관관계 분석 ────────────────────────────────────────
    def correlation_matrix(self, close_matrix: pd.DataFrame) -> pd.DataFrame:
        """카테고리 대표 ETF(AUM 최대) 간 상관관계 행렬"""
        reps = {}
        for cat in CATEGORIES:
            tickers = ETF_MASTER[ETF_MASTER["category"] == cat].index.tolist()
            tickers = [t for t in tickers if t in close_matrix.columns]
            if not tickers:
                continue
            # AUM 최대 ETF를 대표로
            rep = ETF_MASTER.loc[tickers, "aum"].idxmax()
            reps[cat] = rep

        rep_close = close_matrix[list(reps.values())].ffill()
        rep_ret   = rep_close.pct_change(fill_method=None).fillna(0)
        corr      = rep_ret.corr()
        corr.columns = list(reps.keys())
        corr.index   = list(reps.keys())
        return corr

    # ── 환헤지 분석 ─────────────────────────────────────────
    def hedge_analysis(self, close_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        환헤지(H) ETF와 비헤지 ETF 성과 비교
        - 해외주식·원자재 ETF에서 헤지 여부 구분
        - 원달러 환율 영향: 헤지 = 환율 변동 차단, 비헤지 = 달러 노출
        """
        rets = close_matrix.pct_change(fill_method=None).fillna(0)
        records = []

        hedge_cats = ["해외주식", "원자재", "채권"]
        for ticker in ETF_MASTER.index:
            if ticker not in close_matrix.columns:
                continue
            row = ETF_MASTER.loc[ticker]
            if row["category"] not in hedge_cats:
                continue

            hedged = self._is_hedged(row["name"])
            r = rets[ticker]
            mom_3m = float((close_matrix[ticker].iloc[-1] / close_matrix[ticker].iloc[-63] - 1) * 100)
            vol    = float(r.std() * np.sqrt(252) * 100)
            sharpe = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0

            records.append({
                "티커": ticker,
                "ETF명": row["name"],
                "카테고리": row["category"],
                "환헤지": "헤지(H)" if hedged else "비헤지",
                "3M수익률": round(mom_3m, 1),
                "연변동성": round(vol, 1),
                "샤프": round(sharpe, 2),
                "보수(%)": row["expense"],
            })

        return pd.DataFrame(records).sort_values(["카테고리", "환헤지"])

    # ── 경기 사이클 감지 ─────────────────────────────────────
    def detect_cycle(self, close_matrix: pd.DataFrame) -> CycleSignal:
        """
        모멘텀·변동성 신호로 현재 경기 사이클 추정
        주식 3M 수익률 / 채권 3M / 원자재 3M / 포트폴리오 변동성 종합
        """
        def avg_mom(cat: str, window: int = 63) -> float:
            tickers = [t for t in ETF_MASTER[ETF_MASTER["category"] == cat].index
                       if t in close_matrix.columns]
            if not tickers:
                return 0.0
            prices = close_matrix[tickers]
            return float(((prices.iloc[-1] / prices.iloc[-min(window, len(prices))]) - 1).mean() * 100)

        eq_mom   = (avg_mom("국내주식") + avg_mom("해외주식")) / 2
        bond_mom = avg_mom("채권")
        com_mom  = avg_mom("원자재")

        # 포트폴리오 변동성 (전체 평균)
        all_tickers = [t for t in ETF_MASTER.index if t in close_matrix.columns]
        port_vol = float(
            close_matrix[all_tickers].pct_change(fill_method=None)
            .fillna(0).mean(axis=1).std() * np.sqrt(252) * 100
        )
        vol_level = "저" if port_vol < 5 else ("고" if port_vol > 15 else "보통")

        # 사이클 판단 로직
        if eq_mom >= 8 and com_mom >= 0:
            cycle, confidence = "확장", "높음"
            rationale = f"주식 3M +{eq_mom:.1f}%, 원자재 +{com_mom:.1f}% — 성장 모멘텀 강함"
        elif eq_mom >= 3 and bond_mom > eq_mom * 0.5:
            cycle, confidence = "둔화", "보통"
            rationale = f"주식 둔화(+{eq_mom:.1f}%), 채권 강세(+{bond_mom:.1f}%) — 성장 피크 통과"
        elif eq_mom < 0 or (eq_mom < 3 and vol_level == "고"):
            cycle, confidence = "수축", "높음" if eq_mom < -5 else "보통"
            rationale = f"주식 약세({eq_mom:.1f}%), 변동성 {vol_level} — 경기 위축 국면"
        else:
            cycle, confidence = "회복", "보통"
            rationale = f"주식 회복세(+{eq_mom:.1f}%), 변동성 안정({vol_level}) — 저점 탈출 구간"

        return CycleSignal(
            cycle=cycle,
            confidence=confidence,
            equity_mom_3m=round(eq_mom, 1),
            bond_mom_3m=round(bond_mom, 1),
            commodity_mom_3m=round(com_mom, 1),
            vol_level=vol_level,
            rationale=rationale,
        )

    # ── 사이클별 ETF 배분 ────────────────────────────────────
    def allocate(
        self,
        cycle: str,
        close_matrix: pd.DataFrame,
        factor_scores: pd.Series | None = None,
        exclude_cats: list | None = None,
    ) -> AllocationResult:
        """
        경기 사이클 → 자산군 비중 → 개별 ETF 비중 산출
        각 자산군 내에서 팩터 스코어(없으면 AUM) 기준으로 ETF 선택
        """
        if exclude_cats is None:
            exclude_cats = ["파생"]
        cat_w = CYCLE_WEIGHTS[cycle].copy()

        etf_weights: dict[str, float] = {}

        for cat, cat_pct in cat_w.items():
            if cat_pct == 0:
                continue
            tickers = [
                t for t in ETF_MASTER[ETF_MASTER["category"] == cat].index
                if t in close_matrix.columns
                and ETF_MASTER.loc[t, "category"] not in exclude_cats
                and ETF_MASTER.loc[t, "aum"] >= 100
            ]
            if not tickers:
                continue

            # 팩터 스코어 or AUM 기반 내부 비중
            if factor_scores is not None:
                fs = factor_scores.reindex(tickers).fillna(0)
            else:
                fs = ETF_MASTER.loc[tickers, "aum"].astype(float)

            # 상위 3개 ETF만 편입 (집중도 방지)
            top = fs.nlargest(min(3, len(tickers)))
            top = top / top.sum() * (cat_pct / 100)
            for tk, w in top.items():
                etf_weights[tk] = round(float(w), 4)

        # 정규화
        total = sum(etf_weights.values())
        if total > 0:
            etf_weights = {k: round(v / total, 4) for k, v in etf_weights.items()}

        weights = pd.Series(etf_weights)

        # 기대 수익률·변동성·분산효과
        close   = close_matrix[list(weights.index)].ffill()
        rets    = close.pct_change(fill_method=None).fillna(0)
        w_arr   = weights.values
        mu_ann  = float(rets.mean().values @ w_arr * 252 * 100)
        cov_ann = rets.cov().values * 252
        port_vol = float(np.sqrt(w_arr @ cov_ann @ w_arr) * 100)
        ind_vols = np.sqrt(np.diag(cov_ann))
        wt_ind_vol = float(w_arr @ ind_vols * 100)
        div_ratio  = port_vol / wt_ind_vol if wt_ind_vol > 0 else 1.0
        benefit    = (1 - div_ratio) * 100

        return AllocationResult(
            cycle=cycle,
            cat_weights=cat_w,
            etf_weights=weights,
            expected_return=round(mu_ann, 1),
            expected_vol=round(port_vol, 1),
            diversification_ratio=round(div_ratio, 3),
            correlation_benefit_pct=round(benefit, 1),
        )


# ── 리포트 출력 ──────────────────────────────────────────────
def _corr_symbol(v: float) -> str:
    """상관관계 값 → 시각적 기호"""
    av = abs(v)
    sym = ("██" if av >= 0.8 else "▓▓" if av >= 0.6
           else "▒▒" if av >= 0.4 else "░░" if av >= 0.2 else "··")
    return f"-{sym}" if v < -0.2 else sym


def print_report(
    stats_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    hedge_df: pd.DataFrame,
    signal: CycleSignal,
    alloc: AllocationResult,
    all_allocs: dict[str, AllocationResult],
) -> None:
    bar = "=" * 72
    now = datetime.now().strftime("%Y-%m-%d")

    print(f"\n{bar}")
    print(f"  분산투자 배분 모델 (4단계)  |  {now}")
    print(bar)

    # ── 1. 자산군 현황 ──────────────────────────────────────
    print("\n  ■ 자산군별 현황\n")
    print(f"  {'자산군':<8} {'ETF수':>5} {'AUM합계':>10} {'1M수익':>8} {'3M수익':>8} {'변동성':>8}")
    print(f"  {'─'*52}")
    for cat, row in stats_df.iterrows():
        print(
            f"  {cat:<8} {row['ETF수']:>5}개  {row['AUM합계(억)']:>8,}억"
            f"  {row['1M수익률']:>+6.1f}%  {row['3M수익률']:>+6.1f}%  {row['연변동성']:>6.1f}%"
        )

    # ── 2. 상관관계 히트맵 ──────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  ■ 자산군 간 상관관계 (대표 ETF 기준)\n")
    cats = corr_df.columns.tolist()
    header = "  " + " " * 8 + "".join(f"{c:^8}" for c in cats)
    print(header)
    print(f"  {'─'*72}")
    for row_cat in cats:
        row_str = f"  {row_cat:<8}"
        for col_cat in cats:
            v = corr_df.loc[row_cat, col_cat]
            sym = "  ■   " if row_cat == col_cat else f" {_corr_symbol(v):^6}"
            row_str += sym
        print(row_str)
    print()
    print("  기호: ██ ≥0.8  ▓▓ 0.6~0.8  ▒▒ 0.4~0.6  ░░ 0.2~0.4  ·· <0.2  (-) 음의 상관")

    # ── 3. 환헤지 비교 ──────────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  ■ 환헤지(H) vs 비헤지 ETF 비교\n")
    print(f"  {'ETF명':<28} {'구분':<8} {'카테고리':<8} {'3M':>7} {'변동성':>7} {'샤프':>6} {'보수':>6}")
    print(f"  {'─'*70}")
    for cat in ["해외주식", "원자재", "채권"]:
        sub = hedge_df[hedge_df["카테고리"] == cat]
        if sub.empty:
            continue
        print(f"  [{cat}]")
        for _, r in sub.iterrows():
            print(
                f"  {r['ETF명']:<28} {r['환헤지']:<8} {r['카테고리']:<8}"
                f"  {r['3M수익률']:>+5.1f}%  {r['연변동성']:>5.1f}%  {r['샤프']:>5.2f}  {r['보수(%)']:.2f}%"
            )
        # 헤지/비헤지 평균 비교
        hedged_rows   = sub[sub["환헤지"] == "헤지(H)"]
        unhedged_rows = sub[sub["환헤지"] == "비헤지"]
        if not hedged_rows.empty and not unhedged_rows.empty:
            h_ret = hedged_rows["3M수익률"].mean()
            u_ret = unhedged_rows["3M수익률"].mean()
            h_vol = hedged_rows["연변동성"].mean()
            u_vol = unhedged_rows["연변동성"].mean()
            print(f"    → 헤지 평균  3M {h_ret:+.1f}% / 변동성 {h_vol:.1f}%")
            print(f"    → 비헤지평균 3M {u_ret:+.1f}% / 변동성 {u_vol:.1f}%")
            verdict = "환헤지 유리" if h_vol < u_vol else "비헤지 유리 (달러 강세)"
            print(f"    → 현 국면 판단: {verdict}\n")

    # ── 4. 경기 사이클 감지 ─────────────────────────────────
    print(f"{'─'*72}")
    cycle_icons = {"확장": "📈", "둔화": "📊", "수축": "📉", "회복": "🌱"}
    icon = cycle_icons.get(signal.cycle, "")
    print(f"\n  ■ 경기 사이클 감지\n")
    print(f"  현재 사이클:  {signal.cycle}  (신뢰도: {signal.confidence})")
    print(f"  {signal.rationale}\n")
    print(f"  {'지표':<14} {'값':>10}   의미")
    print(f"  {'─'*50}")
    print(f"  {'주식 3M 모멘텀':<14} {signal.equity_mom_3m:>+9.1f}%   "
          f"{'강세' if signal.equity_mom_3m > 5 else '약세' if signal.equity_mom_3m < 0 else '보합'}")
    print(f"  {'채권 3M 모멘텀':<14} {signal.bond_mom_3m:>+9.1f}%   "
          f"{'금리 하락(채권 강세)' if signal.bond_mom_3m > 2 else '금리 상승' if signal.bond_mom_3m < -2 else '안정'}")
    print(f"  {'원자재 3M':<14} {signal.commodity_mom_3m:>+9.1f}%   "
          f"{'인플레 압력' if signal.commodity_mom_3m > 5 else '디플레 우려' if signal.commodity_mom_3m < -5 else '중립'}")
    print(f"  {'변동성 수준':<14} {'':>10}   {signal.vol_level}  (低/보통/高)")

    # 사이클 설명
    print(f"\n  사이클별 특성:")
    for c, desc in CYCLE_DESC.items():
        mark = "▶" if c == signal.cycle else " "
        print(f"  {mark} {c:<4}  {desc}")

    # ── 5. 사이클별 배분 추천 ────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  ■ 경기 사이클별 자산군 배분 비교\n")
    print(f"  {'자산군':<8}" + "".join(f"  {c:^6}" for c in CYCLE_WEIGHTS.keys()))
    print(f"  {'─'*44}")
    for cat in CATEGORIES:
        row_str = f"  {cat:<8}"
        for c, cw in CYCLE_WEIGHTS.items():
            v = cw.get(cat, 0)
            mark = "◀" if c == signal.cycle and cat in alloc.cat_weights else " "
            row_str += f"  {v:>4}%{mark}"
        print(row_str)

    # ── 6. 현재 사이클 ETF 배분 ─────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  ■ 현재 사이클 [{signal.cycle}] 추천 포트폴리오\n")
    print(f"  기대수익률 {alloc.expected_return:+.1f}%  |  기대변동성 {alloc.expected_vol:.1f}%  |  "
          f"분산화비율 {alloc.diversification_ratio:.3f}  |  분산효과 {alloc.correlation_benefit_pct:.1f}%\n")

    print(f"  {'ETF명':<28} {'카테고리':<8} {'테마':<8} {'비중':>6}  비중그래프")
    print(f"  {'─'*65}")
    sorted_w = alloc.etf_weights.sort_values(ascending=False)
    for tk, w in sorted_w.items():
        name = ETF_MASTER.loc[tk, "name"]
        cat  = ETF_MASTER.loc[tk, "category"]
        theme = ETF_MASTER.loc[tk, "theme"]
        bar_len = int(w * 100 / 2)
        bar_str = "▓" * bar_len
        print(f"  {name:<28} {cat:<8} {theme:<8} {w*100:>5.1f}%  {bar_str}")

    # ── 7. 분산효과 상세 ────────────────────────────────────
    print(f"\n{'─'*72}")
    print(f"  ■ 분산투자 효과 분석\n")
    print(f"  분산화 비율:    {alloc.diversification_ratio:.3f}  (1.0 = 분산효과 없음, 낮을수록 좋음)")
    print(f"  변동성 감소:    {alloc.correlation_benefit_pct:.1f}%  (자산 상관관계에 의한 변동성 절감)")
    print()

    print(f"  사이클별 기대 성과 비교:")
    print(f"  {'사이클':<6} {'기대수익':>8} {'기대변동':>8} {'분산화비율':>10} {'분산효과':>8}")
    print(f"  {'─'*46}")
    for c, a in all_allocs.items():
        mark = " ◀" if c == signal.cycle else ""
        print(
            f"  {c:<6} {a.expected_return:>+7.1f}%  {a.expected_vol:>7.1f}%  "
            f"{a.diversification_ratio:>10.3f}  {a.correlation_benefit_pct:>7.1f}%{mark}"
        )

    print(f"\n{bar}")
    print(f"  ✅ 4단계 완료. 다음: python predictor.py (5단계 방향성 예측)")
    print(f"{bar}\n")


# ── 진입점 ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="분산투자 배분 모델 (4단계)")
    parser.add_argument("--mode",  default="sample", choices=["sample", "pykrx"])
    parser.add_argument("--cycle", default="auto",
                        choices=["auto", "확장", "둔화", "수축", "회복"])
    args = parser.parse_args()

    print("데이터 수집 중...")
    allocator    = AssetAllocator(mode=args.mode)
    price_dict   = allocator.collector.get_all(periods=252)
    close_matrix = pd.DataFrame(
        {tk: df["close"] for tk, df in price_dict.items()}
    ).sort_index().ffill()

    print("팩터 스코어 계산 중...")
    fe           = FactorEngine()
    factor_df    = fe.score_universe(price_dict, ETF_MASTER)
    factor_scores = factor_df.set_index("ticker")["score"]

    print("분석 실행 중...\n")
    stats_df  = allocator.category_stats(close_matrix)
    corr_df   = allocator.correlation_matrix(close_matrix)
    hedge_df  = allocator.hedge_analysis(close_matrix)
    signal    = allocator.detect_cycle(close_matrix)

    if args.cycle != "auto":
        signal.cycle = args.cycle
        signal.confidence = "수동 지정"

    # 현재 사이클 배분
    alloc = allocator.allocate(signal.cycle, close_matrix, factor_scores)

    # 전체 사이클 비교
    all_allocs = {
        c: allocator.allocate(c, close_matrix, factor_scores)
        for c in ["확장", "둔화", "수축", "회복"]
    }

    print_report(stats_df, corr_df, hedge_df, signal, alloc, all_allocs)
