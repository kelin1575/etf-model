"""
6단계: ETF 추천 시스템
팩터 스코어 + 예측 신호 통합 → Kelly Criterion 포지션 사이징
주간 리포트 자동 생성 (Markdown) + 알림 시스템 (이메일/슬랙)
실행: python recommender.py [--mode sample] [--top 20] [--notify slack|email|none]
"""

import sys
import io
import os
import argparse
import warnings
import smtplib
import json
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if getattr(sys.stdout, "encoding", "").lower().replace("-", "") != "utf8":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except AttributeError:
        pass

sys.path.insert(0, str(Path(__file__).parent))
from data.etf_universe import ETFDataCollector, ETF_MASTER, get_top_volume_etfs
from models.factor_engine import FactorEngine
from predictor import (
    FeatureEngineer, DatasetBuilder,
    ShortTermPredictor, MedTermPredictor,
    ETFPrediction, FEATURE_COLS,
)
from allocator import AssetAllocator, CYCLE_WEIGHTS, CYCLE_DESC

REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


# ── 신호 강도 등급 ────────────────────────────────────────────
SIGNAL_LABEL = {
    ("UP",   "BULL"): ("강력매수", "★★★"),
    ("UP",   "BEAR"): ("단기매수", "★★☆"),
    ("DOWN", "BULL"): ("중기관망", "★☆☆"),
    ("DOWN", "BEAR"): ("매도관망", "☆☆☆"),
}


# ── 결과 컨테이너 ─────────────────────────────────────────────
@dataclass
class RecoItem:
    ticker: str
    name: str
    category: str
    factor_score: float          # 팩터 스코어 (0~100)
    signal_label: str            # 강력매수 / 단기매수 / 중기관망 / 매도관망
    signal_stars: str            # ★★★ 등
    short_signal: str            # UP / DOWN
    short_prob: float            # UP 확률
    med_signal: str              # BULL / BEAR
    med_prob: float              # BULL 확률
    combined_score: float        # 팩터+예측 종합 점수
    kelly_raw: float             # Kelly fraction (raw)
    kelly_half: float            # Half-Kelly (권장)
    position_pct: float          # 실제 배분 비중 (%)
    rsi: float
    mom_5d: float
    mom_20d: float
    aum_억: float
    expense_pct: float


@dataclass
class WeeklyReport:
    date: str
    cycle: str
    cycle_confidence: str
    cycle_desc: str
    top_buys: list[RecoItem]
    all_items: list[RecoItem]
    portfolio_expected_return: float
    portfolio_expected_vol: float
    portfolio_sharpe: float
    total_invested_pct: float    # 추천 포지션 합계 비중
    cash_pct: float              # 현금 보유 비중 권장


# ── Kelly Criterion 포지션 사이징 ─────────────────────────────
class KellySizer:
    """
    ETF에 적용한 단순화된 Kelly Criterion
    f* = (p*b - q) / b  where b ≈ expected_gain / expected_loss
    과적합 방지를 위해 Half-Kelly 사용, 최대 비중 상한 적용
    """

    def __init__(
        self,
        max_single: float = 0.20,   # 단일 종목 최대 비중 20%
        max_total: float  = 0.90,   # 총 투자 상한 90% (10% 현금 유지)
        half_kelly: bool  = True,
    ):
        self.max_single  = max_single
        self.max_total   = max_total
        self.half_kelly  = half_kelly

    def compute(
        self,
        short_prob: float,    # UP 확률 (0~1)
        med_prob: float,      # BULL 확률 (0~1)
        factor_score: float,  # 팩터 스코어 (0~100)
        vol_20d: float,       # 연환산 변동성 (소수점)
    ) -> tuple[float, float]:
        """
        (kelly_raw, kelly_half) 반환
        입력값 기반 승률/배당 계산 후 Kelly fraction 산출
        """
        # 앙상블 승률: 단기 40% + 중기 40% + 팩터 20% 가중
        p = 0.40 * short_prob + 0.40 * med_prob + 0.20 * (factor_score / 100)
        q = 1 - p

        # 기대 손익비: 변동성 기반 (높은 변동성 → 낮은 b)
        vol = max(vol_20d, 0.05)   # 최소 5% 변동성 하한
        b = min(p / (q * vol), 5.0)  # 최대 5배 상한

        kelly = (p * b - q) / b if b > 0 else 0.0
        kelly = max(kelly, 0.0)
        kelly_h = kelly * 0.5 if self.half_kelly else kelly

        return round(kelly, 4), round(kelly_h, 4)

    def allocate(self, items: list[RecoItem]) -> list[RecoItem]:
        """
        Kelly 비중을 정규화하여 최대 비중·총합 상한 적용
        """
        # 강력매수·단기매수만 Kelly 적용, 나머지는 0
        active = [r for r in items if r.short_signal == "UP"]
        for r in items:
            if r not in active:
                r.position_pct = 0.0

        if not active:
            return items

        total_raw = sum(r.kelly_half for r in active)
        for r in active:
            if total_raw > 0:
                raw_pct = (r.kelly_half / total_raw) * self.max_total * 100
            else:
                raw_pct = 0.0
            r.position_pct = round(min(raw_pct, self.max_single * 100), 2)

        # 총합 재확인 및 스케일 다운
        total_pos = sum(r.position_pct for r in active)
        if total_pos > self.max_total * 100:
            scale = (self.max_total * 100) / total_pos
            for r in active:
                r.position_pct = round(r.position_pct * scale, 2)

        return items


# ── 종합 스코어 계산 ──────────────────────────────────────────
def _combined_score(
    factor_score: float,
    short_prob: float,
    med_prob: float,
) -> float:
    """
    팩터 스코어 50% + 단기예측 25% + 중기예측 25% 합산
    결과: 0~100 점
    """
    pred_score = (short_prob * 0.5 + med_prob * 0.5) * 100
    return round(factor_score * 0.50 + pred_score * 0.50, 2)


# ── 리포트 마크다운 생성 ──────────────────────────────────────
def build_markdown(report: WeeklyReport) -> str:
    lines = []

    lines.append(f"# ETF 주간 투자 추천 리포트")
    lines.append(f"**생성일**: {report.date}  |  **경기 사이클**: {report.cycle} ({report.cycle_confidence} 신뢰도)")
    lines.append(f"")
    lines.append(f"> {report.cycle_desc}")
    lines.append(f"")

    # ── 포트폴리오 요약
    lines.append(f"## 포트폴리오 요약")
    lines.append(f"| 항목 | 값 |")
    lines.append(f"|------|-----|")
    lines.append(f"| 예상 연수익률 | {report.portfolio_expected_return:+.1f}% |")
    lines.append(f"| 예상 변동성 | {report.portfolio_expected_vol:.1f}% |")
    lines.append(f"| 예상 샤프비율 | {report.portfolio_sharpe:.2f} |")
    lines.append(f"| 총 투자 비중 | {report.total_invested_pct:.1f}% |")
    lines.append(f"| 현금 보유 권장 | {report.cash_pct:.1f}% |")
    lines.append(f"")

    # ── 핵심 추천 (강력매수)
    top3 = [r for r in report.top_buys if r.signal_label == "강력매수"][:5]
    if top3:
        lines.append(f"## 핵심 추천 — 강력매수 {len(top3)}종목")
        lines.append(f"| 종목 | 이름 | 분류 | 종합점수 | 신호 | 배분비중 | RSI | 5일수익률 |")
        lines.append(f"|------|------|------|---------|------|---------|-----|---------|")
        for r in top3:
            lines.append(
                f"| {r.ticker} | {r.name} | {r.category} "
                f"| {r.combined_score:.1f} | {r.signal_stars} "
                f"| {r.position_pct:.1f}% | {r.rsi:.0f} | {r.mom_5d*100:+.2f}% |"
            )
        lines.append(f"")

    # ── 전체 추천 테이블
    lines.append(f"## 전체 ETF 평가")
    lines.append(f"| 종목 | 이름 | 팩터점수 | 단기신호 | 중기신호 | 종합점수 | Kelly(H) | 배분 | 카테고리 |")
    lines.append(f"|------|------|---------|---------|---------|---------|---------|------|---------|")
    for r in report.all_items:
        lines.append(
            f"| {r.ticker} | {r.name[:10]} | {r.factor_score:.1f} "
            f"| {r.short_signal}({r.short_prob:.0%}) | {r.med_signal}({r.med_prob:.0%}) "
            f"| {r.combined_score:.1f} | {r.kelly_half:.3f} | {r.position_pct:.1f}% | {r.category} |"
        )
    lines.append(f"")

    # ── 포지션 사이징 상세
    invested = [r for r in report.all_items if r.position_pct > 0]
    if invested:
        lines.append(f"## 포지션 사이징 (Half-Kelly)")
        lines.append(f"| 종목 | 이름 | Kelly(Raw) | Kelly(Half) | 권장 배분 | AUM(억) | 운용보수 |")
        lines.append(f"|------|------|-----------|------------|---------|---------|---------|")
        for r in invested:
            lines.append(
                f"| {r.ticker} | {r.name[:10]} | {r.kelly_raw:.4f} "
                f"| {r.kelly_half:.4f} | **{r.position_pct:.1f}%** "
                f"| {r.aum_억:.0f} | {r.expense_pct:.2f}% |"
            )
        lines.append(f"")

    # ── 기술적 신호 요약
    lines.append(f"## 기술적 신호 요약")
    lines.append(f"| 종목 | RSI | BB위치 | 5일수익 | 20일수익 | 단기신호 | 중기신호 |")
    lines.append(f"|------|-----|-------|--------|---------|---------|---------|")
    for r in report.all_items[:15]:
        rsi_flag = " (과매수)" if r.rsi > 70 else (" (과매도)" if r.rsi < 30 else "")
        lines.append(
            f"| {r.ticker} | {r.rsi:.0f}{rsi_flag} | — "
            f"| {r.mom_5d*100:+.2f}% | {r.mom_20d*100:+.2f}% "
            f"| {r.short_signal}({r.short_prob:.0%}) | {r.med_signal}({r.med_prob:.0%}) |"
        )
    lines.append(f"")

    # ── 투자 유의사항
    lines.append(f"---")
    lines.append(f"")
    lines.append(f"### 투자 유의사항")
    lines.append(f"- 본 리포트는 샘플 데이터 기반 시뮬레이션이며 실제 투자 조언이 아닙니다.")
    lines.append(f"- Kelly Criterion은 확률 추정의 불확실성으로 인해 Half-Kelly를 사용합니다.")
    lines.append(f"- 모든 투자 결정은 본인 판단과 책임 하에 이루어져야 합니다.")
    lines.append(f"- 실데이터 연동 시 `--mode pykrx` 옵션으로 전환하세요.")
    lines.append(f"")
    lines.append(f"*생성: ETF 모델 6단계 추천 시스템 | {report.date}*")

    return "\n".join(lines)


# ── 알림 시스템 ───────────────────────────────────────────────
class Notifier:
    """이메일 또는 슬랙 웹훅으로 알림 발송"""

    def send_slack(self, webhook_url: str, text: str) -> bool:
        """슬랙 웹훅 POST"""
        payload = json.dumps({"text": text}).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except urllib.error.URLError as e:
            print(f"[알림] 슬랙 전송 실패: {e}")
            return False

    def send_email(
        self,
        subject: str,
        body: str,
        smtp_host: str,
        smtp_port: int,
        sender: str,
        password: str,
        recipients: list[str],
    ) -> bool:
        """SMTP 이메일 발송"""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = sender
        msg["To"]      = ", ".join(recipients)
        msg.attach(MIMEText(body, "plain", "utf-8"))
        try:
            with smtplib.SMTP_SSL(smtp_host, smtp_port) as server:
                server.login(sender, password)
                server.sendmail(sender, recipients, msg.as_string())
            return True
        except Exception as e:
            print(f"[알림] 이메일 전송 실패: {e}")
            return False

    def send_summary(
        self,
        report: WeeklyReport,
        method: str = "none",
        slack_webhook: str = "",
        email_cfg: dict | None = None,
    ) -> None:
        """리포트 요약을 선택한 채널로 발송"""
        top3 = [r for r in report.top_buys if r.position_pct > 0][:3]
        lines = [
            f"[ETF 주간 추천] {report.date}",
            f"사이클: {report.cycle} ({report.cycle_confidence})",
            f"예상수익: {report.portfolio_expected_return:+.1f}%  변동성: {report.portfolio_expected_vol:.1f}%",
            f"",
            f"핵심 추천:",
        ]
        for r in top3:
            lines.append(f"  {r.signal_stars} {r.ticker} {r.name} — {r.position_pct:.1f}%")

        text = "\n".join(lines)

        if method == "slack" and slack_webhook:
            ok = self.send_slack(slack_webhook, text)
            print(f"[알림] 슬랙 {'전송완료' if ok else '전송실패'}")

        elif method == "email" and email_cfg:
            ok = self.send_email(
                subject=f"ETF 주간 추천 {report.date}",
                body=text,
                **email_cfg,
            )
            print(f"[알림] 이메일 {'전송완료' if ok else '전송실패'}")

        else:
            print("[알림] 알림 미설정 (--notify slack|email 로 활성화)")


# ── 메인 추천 엔진 ─────────────────────────────────────────────
class RecommendationEngine:
    """
    팩터 + 예측 신호 통합 → Kelly 사이징 → 리포트 생성
    """

    def __init__(self, mode: str = "sample", top_n: int = 20):
        self.mode    = mode
        self.top_n   = top_n
        self.collector = ETFDataCollector(mode=mode)
        self.sizer     = KellySizer()

    def _load_price_dict(self, tickers: list[str]) -> dict:
        out = {}
        for tk in tickers:
            df = self.collector.get(tk, periods=252)
            if not df.empty:
                out[tk] = df
        return out

    def _factor_scores(self, price_dict: dict) -> dict[str, float]:
        """팩터 엔진으로 각 ETF 스코어 계산"""
        engine   = FactorEngine()
        score_df = engine.score_universe(price_dict, ETF_MASTER)
        if score_df.empty:
            return {tk: 50.0 for tk in price_dict}
        return dict(zip(score_df["ticker"], score_df["score"]))

    def _prediction_signals(
        self,
        price_dict: dict,
        tickers: list[str],
    ) -> dict[str, ETFPrediction]:
        """XGBoost + MLP 예측 신호"""
        fe  = FeatureEngineer()
        db  = DatasetBuilder(fe)

        # 학습 데이터 구성
        try:
            X_s, y_s = db.build(price_dict, horizon=5,  threshold=0.003, min_rows=60)
            X_m, y_m = db.build(price_dict, horizon=20, threshold=0.02,  min_rows=60)
        except ValueError:
            # 데이터 부족 → 중립 신호 반환
            preds = {}
            for tk in tickers:
                info = ETF_MASTER.loc[tk] if tk in ETF_MASTER.index else {}
                preds[tk] = ETFPrediction(
                    ticker=tk,
                    name=str(info.get("name", tk)),
                    category=str(info.get("category", "기타")),
                    short_signal="DOWN", short_prob=0.5,
                    med_signal="BEAR",  med_prob=0.5,
                    rsi=50.0, bb_pos=0.0, mom_5d=0.0, mom_20d=0.0, vol_trend=1.0,
                )
            return preds

        short_m = ShortTermPredictor()
        med_m   = MedTermPredictor()

        print("  XGBoost 학습 중...", end=" ", flush=True)
        sc_s = short_m.train_validate(X_s, y_s)
        print(f"정확도 {sc_s.accuracy}%  AUC {sc_s.auc}")

        print("  MLP 학습 중...", end=" ", flush=True)
        sc_m = med_m.train_validate(X_m, y_m)
        print(f"정확도 {sc_m.accuracy}%  AUC {sc_m.auc}")

        # 최신 피처로 예측
        latest = db.latest_features(price_dict)
        preds  = {}

        for tk in tickers:
            info = ETF_MASTER.loc[tk] if tk in ETF_MASTER.index else {}
            feats = latest.get(tk)

            if feats is None:
                preds[tk] = ETFPrediction(
                    ticker=tk, name=str(info.get("name", tk)),
                    category=str(info.get("category", "기타")),
                    short_signal="DOWN", short_prob=0.5,
                    med_signal="BEAR", med_prob=0.5,
                    rsi=50.0, bb_pos=0.0, mom_5d=0.0, mom_20d=0.0, vol_trend=1.0,
                )
                continue

            ss, sp = short_m.predict(feats)
            ms, mp = med_m.predict(feats)

            preds[tk] = ETFPrediction(
                ticker=tk,
                name=str(info.get("name", tk)),
                category=str(info.get("category", "기타")),
                short_signal=ss, short_prob=sp,
                med_signal=ms,   med_prob=mp,
                rsi=float(feats.get("rsi_14", 50)),
                bb_pos=float(feats.get("bb_pos", 0)),
                mom_5d=float(feats.get("mom_5d", 0)),
                mom_20d=float(feats.get("mom_20d", 0)),
                vol_trend=float(feats.get("vol_trend", 1)),
            )

        return preds

    def run(self) -> WeeklyReport:
        today = datetime.today().strftime("%Y-%m-%d")
        print(f"\n{'='*60}")
        print(f" ETF 추천 시스템 — {today}")
        print(f"{'='*60}")

        # 1) 전체 ETF 가격 데이터 로드 (252일) — 캐시 충돌 방지로 먼저 실행
        print(f"\n[1] 가격 데이터 로드 (252일)...")
        all_tickers = list(ETF_MASTER.index)
        full_price_dict = self._load_price_dict(all_tickers)
        print(f"    {len(full_price_dict)}개 ETF 데이터 확보")

        # 거래량 기준 상위 N개 선정 (이미 로드된 252일 데이터 기반)
        print(f"\n[2] 거래량 상위 {self.top_n}개 ETF 선정...")
        vol_ranks = []
        for tk, df in full_price_dict.items():
            if df.empty:
                continue
            turnover = float((df["close"] * df["volume"]).tail(60).mean() / 1e8)
            vol_ranks.append((tk, turnover))
        vol_ranks.sort(key=lambda x: x[1], reverse=True)
        tickers = [tk for tk, _ in vol_ranks[: self.top_n]]
        price_dict = {tk: full_price_dict[tk] for tk in tickers if tk in full_price_dict}
        print(f"    {len(tickers)}개 선정완료")

        # 파생형 제외 (XGBoost 학습용)
        non_deriv = {
            tk: df for tk, df in price_dict.items()
            if ETF_MASTER.loc[tk, "category"] != "파생" if tk in ETF_MASTER.index
        }

        # 3) 팩터 스코어
        print(f"\n[3] 팩터 스코어 계산...")
        factor_scores = self._factor_scores(non_deriv)
        print(f"    완료 ({len(factor_scores)}개)")

        # 4) 예측 신호
        print(f"\n[4] 예측 신호 생성...")
        pred_dict = self._prediction_signals(non_deriv, list(non_deriv.keys()))

        # 5) 경기 사이클 감지
        print(f"\n[5] 경기 사이클 감지...")
        close_matrix = pd.DataFrame(
            {tk: df["close"] for tk, df in price_dict.items()}
        ).sort_index()
        allocator   = AssetAllocator(self.collector)
        cycle_sig   = allocator.detect_cycle(close_matrix)
        print(f"    감지 사이클: {cycle_sig.cycle} ({cycle_sig.confidence})")
        print(f"    {cycle_sig.rationale}")

        # 사이클별 자산군 가중치 → 카테고리 부스트 계수
        cyc_w = CYCLE_WEIGHTS[cycle_sig.cycle]
        cat_boost: dict[str, float] = {}
        max_w = max(cyc_w.values()) or 1
        for cat, w in cyc_w.items():
            cat_boost[cat] = 0.8 + 0.4 * (w / max_w)  # 0.8~1.2 범위

        # 6) RecoItem 조합
        print(f"\n[6] 종합 스코어 산출 및 Kelly 사이징...")
        items: list[RecoItem] = []

        for tk, pred in pred_dict.items():
            fs = factor_scores.get(tk, 50.0)
            sp = pred.short_prob
            mp = pred.med_prob

            # 사이클 보정
            boost = cat_boost.get(pred.category, 1.0)
            fs_boosted = min(fs * boost, 100.0)

            label, stars = SIGNAL_LABEL.get(
                (pred.short_signal, pred.med_signal),
                ("매도관망", "☆☆☆"),
            )

            # 실현 변동성 (가격 데이터에서 추출)
            df = price_dict.get(tk)
            if df is not None and len(df) >= 20:
                vol_20d = float(
                    df["close"].pct_change(fill_method=None).rolling(20).std().iloc[-1]
                    * np.sqrt(252)
                )
            else:
                vol_20d = 0.15

            kr, kh = self.sizer.compute(sp, mp, fs_boosted, vol_20d)
            cs = _combined_score(fs_boosted, sp, mp)

            meta = ETF_MASTER.loc[tk] if tk in ETF_MASTER.index else {}

            items.append(RecoItem(
                ticker=tk,
                name=pred.name,
                category=pred.category,
                factor_score=round(fs_boosted, 2),
                signal_label=label,
                signal_stars=stars,
                short_signal=pred.short_signal,
                short_prob=sp,
                med_signal=pred.med_signal,
                med_prob=mp,
                combined_score=cs,
                kelly_raw=kr,
                kelly_half=kh,
                position_pct=0.0,    # allocate() 후 채워짐
                rsi=pred.rsi,
                mom_5d=pred.mom_5d,
                mom_20d=pred.mom_20d,
                aum_억=float(meta.get("aum_억", 0)),
                expense_pct=float(meta.get("expense_pct", 0)),
            ))

        # 7) Kelly 배분
        items = self.sizer.allocate(items)
        items.sort(key=lambda x: x.combined_score, reverse=True)

        top_buys = [r for r in items if r.short_signal == "UP"]

        # 8) 포트폴리오 기대수익/변동성
        invested = [r for r in items if r.position_pct > 0]
        total_pos = sum(r.position_pct for r in invested)
        cash_pct  = max(0.0, 100.0 - total_pos)

        # 간이 기대 수익/변동성 (가격 데이터 기반)
        port_rets   = []
        port_vols   = []
        for r in invested:
            df = price_dict.get(r.ticker)
            if df is None or len(df) < 60:
                continue
            ret_ann  = float(df["close"].pct_change(fill_method=None).mean() * 252 * 100)
            vol_ann  = float(df["close"].pct_change(fill_method=None).std() * np.sqrt(252) * 100)
            w = r.position_pct / 100
            port_rets.append(ret_ann * w)
            port_vols.append((vol_ann * w) ** 2)

        exp_ret = sum(port_rets)
        exp_vol = np.sqrt(sum(port_vols)) if port_vols else 0.0
        sharpe  = exp_ret / exp_vol if exp_vol > 0 else 0.0

        report = WeeklyReport(
            date=today,
            cycle=cycle_sig.cycle,
            cycle_confidence=cycle_sig.confidence,
            cycle_desc=CYCLE_DESC[cycle_sig.cycle],
            top_buys=top_buys,
            all_items=items,
            portfolio_expected_return=round(exp_ret, 2),
            portfolio_expected_vol=round(exp_vol, 2),
            portfolio_sharpe=round(sharpe, 2),
            total_invested_pct=round(total_pos, 2),
            cash_pct=round(cash_pct, 2),
        )

        return report


# ── 출력 함수 ─────────────────────────────────────────────────
def print_report(report: WeeklyReport) -> None:
    print(f"\n{'='*60}")
    print(f"  ETF 주간 추천 리포트 — {report.date}")
    print(f"{'='*60}")
    print(f"  경기 사이클 : {report.cycle}  [{report.cycle_confidence} 신뢰도]")
    print(f"  {report.cycle_desc}")
    print()

    # 포트폴리오 요약
    print(f"  [포트폴리오 예상 성과]")
    print(f"  기대수익률  : {report.portfolio_expected_return:+.1f}%")
    print(f"  기대변동성  : {report.portfolio_expected_vol:.1f}%")
    print(f"  기대샤프    : {report.portfolio_sharpe:.2f}")
    print(f"  투자비중    : {report.total_invested_pct:.1f}%   현금 {report.cash_pct:.1f}%")
    print()

    # 핵심 추천
    stars3 = [r for r in report.top_buys if r.signal_label == "강력매수"]
    if stars3:
        print(f"  [강력매수 종목 — {len(stars3)}개]")
        print(f"  {'종목':<8} {'이름':<16} {'종합':<6} {'신호':<5} {'배분':>6}  RSI  5일수익")
        print(f"  {'-'*60}")
        for r in stars3[:10]:
            print(
                f"  {r.ticker:<8} {r.name[:14]:<16} {r.combined_score:>5.1f} "
                f"{r.signal_stars} {r.position_pct:>5.1f}%  "
                f"{r.rsi:>3.0f}  {r.mom_5d*100:>+.2f}%"
            )
        print()

    # 전체 순위
    print(f"  [전체 ETF 종합 순위 (상위 {min(15, len(report.all_items))}개)]")
    print(f"  {'#':<3} {'종목':<8} {'이름':<14} {'팩터':>5} {'단기':>12} {'중기':>12} {'종합':>5} {'배분':>6}")
    print(f"  {'-'*72}")
    for i, r in enumerate(report.all_items[:15], 1):
        print(
            f"  {i:<3} {r.ticker:<8} {r.name[:12]:<14} {r.factor_score:>5.1f} "
            f"  {r.short_signal}({r.short_prob:.0%})  "
            f"  {r.med_signal}({r.med_prob:.0%})   {r.combined_score:>5.1f}  {r.position_pct:>5.1f}%"
        )
    print()

    # Kelly 상세
    invested = [r for r in report.all_items if r.position_pct > 0]
    if invested:
        print(f"  [Kelly Criterion 포지션 사이징]")
        print(f"  {'종목':<8} {'이름':<14} {'Kelly(원)':<10} {'Kelly(H)':<10} {'배분':>6}")
        print(f"  {'-'*52}")
        for r in invested:
            print(
                f"  {r.ticker:<8} {r.name[:12]:<14} {r.kelly_raw:<10.4f} "
                f"{r.kelly_half:<10.4f} {r.position_pct:>5.1f}%"
            )
        print()


# ── 진입점 ────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="ETF 추천 시스템 (6단계)")
    parser.add_argument("--mode",   default="sample", choices=["sample", "pykrx", "yfinance"])
    parser.add_argument("--top",    type=int, default=20, help="거래량 상위 N개")
    parser.add_argument("--notify", default="none", choices=["none", "slack", "email"])
    parser.add_argument("--slack-webhook", default="", help="슬랙 웹훅 URL")
    parser.add_argument("--email-cfg", default="", help="이메일 설정 JSON 파일 경로")
    args = parser.parse_args()

    engine = RecommendationEngine(mode=args.mode, top_n=args.top)
    report = engine.run()

    print_report(report)

    # Markdown 저장
    md_path = REPORTS_DIR / f"weekly_{report.date.replace('-','')}.md"
    md_text = build_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[저장] Markdown 리포트: {md_path}")

    # CSV 저장 (이력 추적)
    rows = []
    for r in report.all_items:
        rows.append({
            "date": report.date,
            "cycle": report.cycle,
            "ticker": r.ticker,
            "name": r.name,
            "category": r.category,
            "factor_score": r.factor_score,
            "combined_score": r.combined_score,
            "short_signal": r.short_signal,
            "short_prob": r.short_prob,
            "med_signal": r.med_signal,
            "med_prob": r.med_prob,
            "kelly_half": r.kelly_half,
            "position_pct": r.position_pct,
            "rsi": r.rsi,
            "mom_5d": r.mom_5d,
            "mom_20d": r.mom_20d,
        })
    reco_df  = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / "recommendations.csv"
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        reco_df  = pd.concat([existing, reco_df], ignore_index=True)
    reco_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[저장] 추천 이력: {csv_path}")

    # 알림 발송
    notifier = Notifier()
    email_cfg = None
    if args.email_cfg and Path(args.email_cfg).exists():
        with open(args.email_cfg, encoding="utf-8") as f:
            email_cfg = json.load(f)

    notifier.send_summary(
        report,
        method=args.notify,
        slack_webhook=args.slack_webhook,
        email_cfg=email_cfg,
    )

    print(f"\n완료. 6단계 추천 시스템 실행 완료.")
    print(f"  Markdown : {md_path}")
    print(f"  CSV 이력 : {csv_path}")


if __name__ == "__main__":
    main()
