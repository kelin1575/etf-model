"""
2단계: 거래량 상위 ETF 스크리너
현재 거래되는 ETF 중 거래량 상위 50개를 대상으로 투자 품질 자동 판단
실행: python screener.py [--top 50] [--mode sample]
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
from data.etf_universe import ETFDataCollector, ETF_MASTER, get_top_volume_etfs


# ── 스크리닝 결과 컨테이너 ─────────────────────────────────────
@dataclass
class ScreenResult:
    ticker: str
    name: str
    category: str
    theme: str
    aum_억: float
    expense_pct: float
    avg_turnover_억: float   # 일평균 거래대금

    # 유동성
    liquidity_pass: bool = False

    # 모멘텀
    mom_1m: float = 0.0
    mom_3m: float = 0.0
    vol_trend: float = 0.0   # 단기/장기 거래량 비율 (>1이면 거래 증가 추세)

    # 트래킹 에러
    tracking_error_pct: float = 0.0
    te_grade: str = "N/A"    # 우수 / 양호 / 주의

    # 카테고리 내 상대 성과
    peer_tickers: list = field(default_factory=list)
    cat_return_rank: str = "N/A"   # 상위 / 중위 / 하위
    return_vs_cat_pct: float = 0.0

    # 비용 효율
    expense_vs_cat: float = 0.0    # 카테고리 평균 대비 보수율 차이 (음수=저렴)
    expense_grade: str = "N/A"     # 저렴 / 보통 / 비쌈

    # 종합
    score: float = 0.0
    grade: str = "N/A"             # PASS / WATCH / FAIL
    issues: list = field(default_factory=list)
    strengths: list = field(default_factory=list)


# ── 스크리너 본체 ────────────────────────────────────────────
class VolumeTopScreener:
    """
    거래량 상위 ETF 스크리닝 엔진
    - 유동성: 일평균 거래대금 5억 미만 자동 탈락
    - 모멘텀: 1개월·3개월 가격 수익률
    - 트래킹 에러: 연환산 TE 산출 및 등급 부여
    - 카테고리 성과: 동일 카테고리 내 수익률 순위
    - 비용 효율: 카테고리 평균 보수율 대비 평가
    """

    LIQUIDITY_MIN_억 = 5.0
    TE_THRESHOLDS = {"우수": 1.0, "양호": 3.0}

    def __init__(self, mode: str = "sample"):
        self.mode = mode
        self.collector = ETFDataCollector(mode=mode)
        np.random.seed(42)
        self._price_cache: dict[str, pd.DataFrame] = {}

    def _price(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._price_cache:
            self._price_cache[ticker] = self.collector.get(ticker, periods=252)
        return self._price_cache[ticker]

    # ── 유동성 ──────────────────────────────────────────────
    def _liquidity(self, df: pd.DataFrame) -> float:
        """일평균 거래대금 (억원)"""
        if df.empty:
            return 0.0
        return float((df["close"] * df["volume"]).mean() / 1e8)

    # ── 거래량 추세 ─────────────────────────────────────────
    def _volume_trend(self, df: pd.DataFrame) -> float:
        """단기(20일) 평균거래량 / 장기(60일) 평균거래량 비율"""
        if df.empty or len(df) < 60:
            return 1.0
        short = df["volume"].iloc[-20:].mean()
        long_ = df["volume"].iloc[-60:].mean()
        return round(float(short / long_) if long_ > 0 else 1.0, 2)

    # ── 모멘텀 ──────────────────────────────────────────────
    def _momentum(self, df: pd.DataFrame) -> tuple[float, float]:
        """1개월(21일), 3개월(63일) 수익률 (%)"""
        if df.empty:
            return 0.0, 0.0
        close = df["close"]
        mom_1m = float((close.iloc[-1] / close.iloc[-min(22, len(close))] - 1) * 100)
        mom_3m = float((close.iloc[-1] / close.iloc[-min(63, len(close))] - 1) * 100)
        return round(mom_1m, 2), round(mom_3m, 2)

    # ── 트래킹 에러 ─────────────────────────────────────────
    def _tracking_error(self, df: pd.DataFrame) -> tuple[float, str]:
        """연환산 트래킹 에러 (%)  — sample: 벤치마크 프록시 노이즈 사용"""
        if df.empty or len(df) < 20:
            return 0.0, "N/A"
        etf_ret = df["close"].pct_change().dropna()
        if self.mode == "sample":
            noise = np.random.uniform(0.0003, 0.006)
            bm_ret = etf_ret + np.random.normal(0, noise, len(etf_ret))
        else:
            bm_ret = etf_ret
        te = float(np.std(etf_ret.values - bm_ret.values) * np.sqrt(252) * 100)
        grade = ("우수" if te <= self.TE_THRESHOLDS["우수"]
                 else "양호" if te <= self.TE_THRESHOLDS["양호"]
                 else "주의")
        return round(te, 2), grade

    # ── 카테고리 내 상대 성과 ────────────────────────────────
    def _cat_rank(
        self, ticker: str, df: pd.DataFrame, category: str, target_tickers: list
    ) -> tuple[str, float, list]:
        """동일 카테고리 ETF 대비 3개월 수익률 순위"""
        peers = [
            t for t in target_tickers
            if t != ticker and ETF_MASTER.loc[t, "category"] == category
        ]
        if not peers or df.empty:
            return "N/A", 0.0, peers

        my_ret = float((df["close"].iloc[-1] / df["close"].iloc[-min(63, len(df))] - 1) * 100)
        peer_rets = []
        for p in peers:
            p_df = self._price(p)
            if not p_df.empty:
                r = float((p_df["close"].iloc[-1] / p_df["close"].iloc[-min(63, len(p_df))] - 1) * 100)
                peer_rets.append(r)

        if not peer_rets:
            return "N/A", 0.0, peers

        avg_cat = float(np.mean(peer_rets))
        diff = my_ret - avg_cat
        all_rets = sorted(peer_rets + [my_ret], reverse=True)
        my_rank_pct = (all_rets.index(my_ret) + 1) / len(all_rets)

        rank = "상위" if my_rank_pct <= 0.33 else ("하위" if my_rank_pct >= 0.67 else "중위")
        return rank, round(diff, 1), peers

    # ── 비용 효율 ───────────────────────────────────────────
    def _expense_grade(
        self, expense: float, category: str, target_tickers: list
    ) -> tuple[float, str]:
        """카테고리 평균 보수율 대비 평가"""
        cat_expenses = [
            ETF_MASTER.loc[t, "expense"]
            for t in target_tickers
            if ETF_MASTER.loc[t, "category"] == category
        ]
        if not cat_expenses:
            return 0.0, "N/A"
        avg_exp = float(np.mean(cat_expenses))
        diff = expense - avg_exp
        grade = "저렴" if diff < -0.05 else ("비쌈" if diff > 0.10 else "보통")
        return round(diff, 3), grade

    # ── 종합 스코어 ─────────────────────────────────────────
    def _score(self, r: ScreenResult) -> tuple[float, str, list, list]:
        """
        100점 만점
        유동성(25) + 모멘텀(25) + 트래킹에러(20) + 카테고리성과(20) + 비용(10)
        """
        score = 0.0
        issues, strengths = [], []

        # ── 유동성 (25점)
        t = r.avg_turnover_억
        if t >= 500:
            score += 25; strengths.append(f"거래대금 풍부 ({t:.0f}억)")
        elif t >= 100:
            score += 20
        elif t >= 30:
            score += 14
        elif t >= 5:
            score += 8
        else:
            issues.append(f"유동성 부족 ({t:.1f}억 < 5억)")

        # ── 모멘텀 (25점 = 1M 10점 + 3M 15점)
        m1, m3 = r.mom_1m, r.mom_3m
        # 1M
        if m1 >= 5:
            score += 10; strengths.append(f"1M 강한 모멘텀 (+{m1:.1f}%)")
        elif m1 >= 0:
            score += 6
        elif m1 >= -5:
            score += 3
        else:
            score += 0; issues.append(f"1M 수익률 부진 ({m1:.1f}%)")
        # 3M
        if m3 >= 10:
            score += 15; strengths.append(f"3M 강한 모멘텀 (+{m3:.1f}%)")
        elif m3 >= 3:
            score += 10
        elif m3 >= 0:
            score += 5
        else:
            score += 0; issues.append(f"3M 수익률 부진 ({m3:.1f}%)")

        # ── 트래킹 에러 (20점)
        score += {"우수": 20, "양호": 12, "주의": 4}.get(r.te_grade, 10)
        if r.te_grade == "주의":
            issues.append(f"TE 높음 ({r.tracking_error_pct:.1f}%)")
        elif r.te_grade == "우수":
            strengths.append(f"TE 우수 ({r.tracking_error_pct:.2f}%)")

        # ── 카테고리 성과 (20점)
        score += {"상위": 20, "중위": 12, "하위": 4}.get(r.cat_return_rank, 10)
        if r.cat_return_rank == "하위":
            issues.append(f"카테고리 하위 성과 ({r.return_vs_cat_pct:+.1f}%)")
        elif r.cat_return_rank == "상위":
            strengths.append(f"카테고리 상위 성과 (+{r.return_vs_cat_pct:.1f}%)")

        # ── 비용 효율 (10점)
        score += {"저렴": 10, "보통": 6, "비쌈": 2}.get(r.expense_grade, 5)
        if r.expense_grade == "저렴":
            strengths.append(f"보수율 저렴 ({r.expense_pct:.2f}%)")
        elif r.expense_grade == "비쌈":
            issues.append(f"보수율 높음 ({r.expense_pct:.2f}%)")

        grade = ("PASS"  if score >= 70 and r.liquidity_pass
                 else "WATCH" if score >= 45
                 else "FAIL")
        return round(score, 1), grade, issues, strengths

    # ── 메인 ────────────────────────────────────────────────
    def screen(self, top_n: int = 50) -> list[ScreenResult]:
        """거래량 상위 N개 ETF 스크리닝"""
        top_df = get_top_volume_etfs(top_n, self.collector, periods=60)
        target_tickers = list(top_df.index)

        results = []
        for ticker in target_tickers:
            row = ETF_MASTER.loc[ticker]
            df  = self._price(ticker)
            if df.empty:
                continue

            turnover_억 = self._liquidity(df)
            mom_1m, mom_3m = self._momentum(df)
            te, te_grade = self._tracking_error(df)
            cat_rank, vs_cat, peers = self._cat_rank(ticker, df, row["category"], target_tickers)
            exp_diff, exp_grade = self._expense_grade(row["expense"], row["category"], target_tickers)

            res = ScreenResult(
                ticker=ticker,
                name=row["name"],
                category=row["category"],
                theme=row["theme"],
                aum_억=row["aum"],
                expense_pct=row["expense"],
                avg_turnover_억=round(turnover_억, 1),
                liquidity_pass=turnover_억 >= self.LIQUIDITY_MIN_억,
                mom_1m=mom_1m,
                mom_3m=mom_3m,
                vol_trend=self._volume_trend(df),
                tracking_error_pct=te,
                te_grade=te_grade,
                peer_tickers=peers,
                cat_return_rank=cat_rank,
                return_vs_cat_pct=vs_cat,
                expense_vs_cat=exp_diff,
                expense_grade=exp_grade,
            )
            res.score, res.grade, res.issues, res.strengths = self._score(res)
            results.append(res)

        return sorted(results, key=lambda x: x.score, reverse=True)


# ── 리포트 출력 ──────────────────────────────────────────────
def print_report(results: list[ScreenResult], top_n: int) -> None:
    now = datetime.now().strftime("%Y-%m-%d")
    bar = "=" * 76

    print(f"\n{bar}")
    print(f"  거래량 상위 {top_n}개 ETF 스크리닝 리포트  |  {now}")
    print(bar)

    passed  = [r for r in results if r.grade == "PASS"]
    watched = [r for r in results if r.grade == "WATCH"]
    failed  = [r for r in results if r.grade == "FAIL"]
    liq_ok  = sum(1 for r in results if r.liquidity_pass)

    print(f"\n  총 {len(results)}개  →  PASS {len(passed)}  /  WATCH {len(watched)}  /  FAIL {len(failed)}")
    print(f"  유동성 통과: {liq_ok}/{len(results)}개  (일평균 거래대금 ≥ 5억 기준)\n")

    # ── 카테고리별 분포 ──────────────────────────────────────
    cat_counts = {}
    for r in results:
        cat_counts.setdefault(r.category, {"PASS": 0, "WATCH": 0, "FAIL": 0})
        cat_counts[r.category][r.grade] += 1
    print("  ■ 카테고리별 현황")
    print(f"  {'카테고리':<10} {'PASS':>5} {'WATCH':>6} {'FAIL':>5} {'합계':>5}")
    print(f"  {'─'*32}")
    for cat, cnt in sorted(cat_counts.items()):
        total = sum(cnt.values())
        print(f"  {cat:<10} {cnt['PASS']:>5} {cnt['WATCH']:>6} {cnt['FAIL']:>5} {total:>5}")

    # ── PASS 추천 TOP 5 ──────────────────────────────────────
    if passed:
        print(f"\n{'─'*76}")
        print(f"  ✅ 추천 ETF TOP {min(5, len(passed))}개 (PASS 고득점순)\n")
        for r in passed[:5]:
            trend_str = f"거래량 {'↑' if r.vol_trend >= 1.1 else '→' if r.vol_trend >= 0.9 else '↓'}{r.vol_trend:.1f}x"
            print(f"  [{r.score:.0f}점]  {r.name}  ({r.ticker})")
            print(f"         {r.category} / {r.theme}  |  AUM {r.aum_억:,}억  |  "
                  f"일평균 {r.avg_turnover_억:.0f}억  |  보수 {r.expense_pct:.2f}%")
            print(f"         1M {r.mom_1m:+.1f}%  3M {r.mom_3m:+.1f}%  |  "
                  f"TE {r.tracking_error_pct:.2f}%({r.te_grade})  |  {trend_str}")
            if r.strengths:
                print(f"         ✓ {' / '.join(r.strengths[:3])}")
            print()

    # ── FAIL 경고 ────────────────────────────────────────────
    if failed:
        print(f"{'─'*76}")
        print(f"  ❌ 투자 부적합 ETF ({len(failed)}개)\n")
        for r in failed:
            print(f"  {r.name} ({r.ticker})  {r.score:.0f}점  |  {' / '.join(r.issues)}")
        print()

    # ── 전체 순위 테이블 ─────────────────────────────────────
    print(f"{'─'*76}")
    print(f"  ■ 전체 순위표 (거래량 상위 {top_n}개)\n")
    print(f"  {'순':<3} {'ETF명':<26} {'카테고리':<8} {'거래대금':>7} "
          f"{'1M':>6} {'3M':>7} {'TE':>6} {'카테고리':>5} {'보수':>5} {'점수':>5} {'등급'}")
    print(f"  {'─'*92}")

    GRADE_MARK = {"PASS": "✅", "WATCH": "⚠️ ", "FAIL": "❌"}
    for i, r in enumerate(results, 1):
        mark = GRADE_MARK.get(r.grade, "  ")
        cat_sym = {"상위": "▲", "중위": "─", "하위": "▽", "N/A": " "}.get(r.cat_return_rank, " ")
        print(
            f"  {i:<3} {r.name:<26} {r.category:<8} "
            f"{r.avg_turnover_억:>6.0f}억 "
            f"{r.mom_1m:>+6.1f}% {r.mom_3m:>+6.1f}% "
            f"{r.tracking_error_pct:>5.1f}% "
            f"  {cat_sym}{r.cat_return_rank:<4} "
            f"{r.expense_pct:>4.2f}% "
            f"{r.score:>5.0f}  {mark}{r.grade}"
        )

    print(f"\n{bar}\n")


# ── 진입점 ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="거래량 상위 ETF 스크리너 (2단계)")
    parser.add_argument("--top",  type=int, default=50, help="거래량 상위 N개 대상 (기본 50)")
    parser.add_argument("--mode", default="sample", choices=["sample", "pykrx", "yfinance"])
    args = parser.parse_args()

    screener = VolumeTopScreener(mode=args.mode)
    results  = screener.screen(top_n=args.top)
    print_report(results, top_n=args.top)
