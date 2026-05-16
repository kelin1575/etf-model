"""
ETF 유니버스 마스터 데이터 & 데이터 수집 모듈
실제 운영 시: pykrx / yfinance / KRX API로 교체
"""

from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# ── ETF 마스터 데이터 (50개) ──────────────────────────────────
ETF_UNIVERSE = [
    # ── 국내주식 지수 ────────────────────────────────────────
    {"ticker": "069500", "name": "KODEX 200",                   "category": "국내주식", "theme": "대형주",     "aum": 8500, "listed": "20021014", "expense": 0.15, "benchmark": "KOSPI200"},
    {"ticker": "102110", "name": "TIGER 200",                   "category": "국내주식", "theme": "대형주",     "aum": 4200, "listed": "20080421", "expense": 0.05, "benchmark": "KOSPI200"},
    {"ticker": "229200", "name": "KODEX 코스닥150",              "category": "국내주식", "theme": "중소형",     "aum": 1800, "listed": "20161102", "expense": 0.20, "benchmark": "KOSDAQ150"},

    # ── 국내주식 섹터 ────────────────────────────────────────
    {"ticker": "091160", "name": "KODEX 반도체",                 "category": "국내주식", "theme": "반도체",     "aum": 2600, "listed": "20090611", "expense": 0.45, "benchmark": "KRX반도체"},
    {"ticker": "305080", "name": "KODEX 2차전지산업",             "category": "국내주식", "theme": "2차전지",    "aum": 4200, "listed": "20190118", "expense": 0.45, "benchmark": "FnGuide2차전지"},
    {"ticker": "139220", "name": "TIGER 200 IT",                "category": "국내주식", "theme": "IT",        "aum":  780, "listed": "20101102", "expense": 0.40, "benchmark": "KOSPI200IT"},
    {"ticker": "157450", "name": "TIGER 소프트웨어",              "category": "국내주식", "theme": "소프트웨어",  "aum":  450, "listed": "20120117", "expense": 0.40, "benchmark": "KRX소프트웨어"},
    {"ticker": "244580", "name": "KODEX 바이오",                 "category": "국내주식", "theme": "바이오",     "aum":  520, "listed": "20160726", "expense": 0.45, "benchmark": "KRX헬스케어"},
    {"ticker": "091180", "name": "KODEX 은행",                  "category": "국내주식", "theme": "금융",      "aum":  820, "listed": "20090601", "expense": 0.45, "benchmark": "KRX은행"},
    {"ticker": "195980", "name": "TIGER 200 에너지화학",          "category": "국내주식", "theme": "에너지",     "aum":  310, "listed": "20141201", "expense": 0.40, "benchmark": "KOSPI200에너지화학"},
    {"ticker": "280930", "name": "KODEX 배당가치",               "category": "국내주식", "theme": "배당",      "aum":  580, "listed": "20180305", "expense": 0.30, "benchmark": "FnGuide배당가치"},
    {"ticker": "315960", "name": "TIGER 200 고배당",             "category": "국내주식", "theme": "배당",      "aum":  420, "listed": "20190520", "expense": 0.29, "benchmark": "KOSPI200고배당"},

    # ── 파생 (레버리지 / 인버스) ─────────────────────────────
    {"ticker": "122630", "name": "KODEX 레버리지",               "category": "파생",   "theme": "레버리지",   "aum": 7800, "listed": "20101002", "expense": 0.64, "benchmark": "KOSPI200"},
    {"ticker": "233740", "name": "KODEX 코스닥150레버리지",        "category": "파생",   "theme": "레버리지",   "aum": 2100, "listed": "20160810", "expense": 0.64, "benchmark": "KOSDAQ150"},
    {"ticker": "233160", "name": "TIGER 코스닥150레버리지",        "category": "파생",   "theme": "레버리지",   "aum": 1500, "listed": "20160810", "expense": 0.58, "benchmark": "KOSDAQ150"},
    {"ticker": "252670", "name": "KODEX 200선물인버스2X",          "category": "파생",   "theme": "인버스",     "aum": 1500, "listed": "20171016", "expense": 0.64, "benchmark": "KOSPI200"},
    {"ticker": "114800", "name": "KODEX 인버스",                 "category": "파생",   "theme": "인버스",     "aum":  900, "listed": "20090730", "expense": 0.64, "benchmark": "KOSPI200인버스"},
    {"ticker": "251340", "name": "KODEX 코스닥150선물인버스",       "category": "파생",   "theme": "인버스",     "aum":  780, "listed": "20170330", "expense": 0.64, "benchmark": "KOSDAQ150"},

    # ── 해외주식 미국 ────────────────────────────────────────
    {"ticker": "360750", "name": "TIGER 미국S&P500",             "category": "해외주식", "theme": "미국",      "aum": 6800, "listed": "20210202", "expense": 0.07, "benchmark": "S&P500"},
    {"ticker": "379800", "name": "KODEX 미국S&P500",             "category": "해외주식", "theme": "미국",      "aum": 5000, "listed": "20211006", "expense": 0.05, "benchmark": "S&P500"},
    {"ticker": "360200", "name": "ACE 미국S&P500",               "category": "해외주식", "theme": "미국",      "aum": 2000, "listed": "20210219", "expense": 0.07, "benchmark": "S&P500"},
    {"ticker": "371460", "name": "TIGER 미국나스닥100",            "category": "해외주식", "theme": "미국",      "aum": 5100, "listed": "20210930", "expense": 0.07, "benchmark": "NASDAQ100"},
    {"ticker": "381180", "name": "KODEX 미국나스닥100",            "category": "해외주식", "theme": "미국",      "aum": 2500, "listed": "20211027", "expense": 0.05, "benchmark": "NASDAQ100"},
    {"ticker": "133690", "name": "TIGER 미국S&P500선물",          "category": "해외주식", "theme": "미국",      "aum": 3200, "listed": "20130219", "expense": 0.30, "benchmark": "S&P500"},
    {"ticker": "261240", "name": "KODEX 미국반도체MV",             "category": "해외주식", "theme": "반도체",     "aum": 1400, "listed": "20170420", "expense": 0.49, "benchmark": "필라델피아반도체"},
    {"ticker": "406970", "name": "TIGER 미국필라델피아반도체나스닥", "category": "해외주식", "theme": "반도체",     "aum": 2000, "listed": "20221010", "expense": 0.49, "benchmark": "필라델피아반도체"},
    {"ticker": "448290", "name": "TIGER 미국AI반도체핵심기업",      "category": "해외주식", "theme": "AI",        "aum": 1500, "listed": "20231116", "expense": 0.49, "benchmark": "글로벌AI반도체"},

    # ── 해외주식 글로벌 ─────────────────────────────────────
    {"ticker": "195930", "name": "TIGER 선진국MSCI World",        "category": "해외주식", "theme": "글로벌",     "aum": 1200, "listed": "20141125", "expense": 0.19, "benchmark": "MSCI World"},
    {"ticker": "192090", "name": "TIGER 차이나CSI300",            "category": "해외주식", "theme": "중국",      "aum":  680, "listed": "20140122", "expense": 0.59, "benchmark": "CSI300"},
    {"ticker": "241180", "name": "TIGER 일본니케이225",            "category": "해외주식", "theme": "일본",      "aum":  820, "listed": "20160601", "expense": 0.19, "benchmark": "Nikkei225"},

    # ── 채권 ────────────────────────────────────────────────
    {"ticker": "114260", "name": "KODEX 국채3년",                 "category": "채권",   "theme": "국채",      "aum": 3000, "listed": "20100930", "expense": 0.05, "benchmark": "KTB3Y"},
    {"ticker": "148070", "name": "KOSEF 국고채10년",              "category": "채권",   "theme": "국채",      "aum": 2100, "listed": "20110927", "expense": 0.07, "benchmark": "KTB10Y"},
    {"ticker": "214980", "name": "KODEX 단기채권PLUS",            "category": "채권",   "theme": "단기채",     "aum": 2000, "listed": "20150921", "expense": 0.05, "benchmark": "CD91일"},
    {"ticker": "273130", "name": "KODEX 종합채권(AA-)액티브",      "category": "채권",   "theme": "회사채",     "aum": 3200, "listed": "20171109", "expense": 0.09, "benchmark": "KAP채권종합"},
    {"ticker": "385720", "name": "TIGER 미국채10년선물",           "category": "채권",   "theme": "미국채",     "aum": 1200, "listed": "20211008", "expense": 0.29, "benchmark": "미국국채10년"},
    {"ticker": "453850", "name": "ACE 미국30년국채액티브(H)",       "category": "채권",   "theme": "미국채",     "aum": 1500, "listed": "20230627", "expense": 0.05, "benchmark": "ICE미국30년채"},

    # ── 원자재 ──────────────────────────────────────────────
    {"ticker": "272560", "name": "TIGER 골드선물(H)",              "category": "원자재",  "theme": "금",        "aum":  890, "listed": "20170706", "expense": 0.39, "benchmark": "금선물"},
    {"ticker": "261220", "name": "KODEX WTI원유선물(H)",           "category": "원자재",  "theme": "원유",      "aum":  480, "listed": "20170420", "expense": 0.64, "benchmark": "WTI원유선물"},
    {"ticker": "284430", "name": "KODEX 구리선물(H)",              "category": "원자재",  "theme": "구리",      "aum":  280, "listed": "20180917", "expense": 0.64, "benchmark": "구리선물"},

    # ── 통화 ────────────────────────────────────────────────
    {"ticker": "168580", "name": "KODEX 미국달러선물",              "category": "통화",   "theme": "달러",      "aum":  520, "listed": "20121108", "expense": 0.30, "benchmark": "원달러선물"},
    {"ticker": "261270", "name": "KODEX 미국달러선물레버리지",        "category": "파생",   "theme": "달러레버리지","aum":  280, "listed": "20170420", "expense": 0.64, "benchmark": "원달러선물"},

    # ── 부동산·리츠 ─────────────────────────────────────────
    {"ticker": "352560", "name": "TIGER 부동산인프라고배당",          "category": "부동산",  "theme": "리츠",      "aum":  650, "listed": "20201112", "expense": 0.29, "benchmark": "FnGuide부동산인프라"},
    {"ticker": "432320", "name": "KODEX 한국부동산리츠인프라",         "category": "부동산",  "theme": "리츠",      "aum":  420, "listed": "20230424", "expense": 0.09, "benchmark": "FnGuideKRX리츠"},

    # ── 신규 상장 (최근 3개월) ───────────────────────────────
    {"ticker": "458640", "name": "KODEX AI반도체핵심장비",           "category": "국내주식", "theme": "AI",        "aum":  320, "listed": "20260310", "expense": 0.45, "benchmark": "FnGuideAI반도체"},
    {"ticker": "462180", "name": "TIGER 글로벌AI인프라",             "category": "해외주식", "theme": "AI",        "aum":  280, "listed": "20260402", "expense": 0.49, "benchmark": "글로벌AI인프라"},
    {"ticker": "465900", "name": "KODEX 원자력발전SMR",              "category": "국내주식", "theme": "에너지",     "aum":  190, "listed": "20260415", "expense": 0.50, "benchmark": "원자력SMR"},
    {"ticker": "468330", "name": "TIGER 미국방산",                  "category": "해외주식", "theme": "방산",      "aum":  240, "listed": "20260430", "expense": 0.49, "benchmark": "미국방산"},
    {"ticker": "471020", "name": "KODEX 로봇AI",                   "category": "국내주식", "theme": "로봇",      "aum":  175, "listed": "20260512", "expense": 0.50, "benchmark": "로봇AI"},
]

ETF_MASTER = pd.DataFrame(ETF_UNIVERSE).set_index("ticker")


def get_new_listings(days: int = 90) -> pd.DataFrame:
    """최근 N일 내 신규 상장 ETF 필터링"""
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    return ETF_MASTER[ETF_MASTER["listed"] >= cutoff].copy()


def get_top_volume_etfs(n: int = 50, collector=None, periods: int = 60) -> pd.DataFrame:
    """
    거래량 기준 상위 N개 ETF 반환
    sample 모드: 시뮬레이션 일평균 거래대금(억원) 기준 정렬
    pykrx  모드: 실제 거래대금 기준 정렬 (collector 필요)
    """
    if collector is None:
        collector = ETFDataCollector(mode="sample")

    records = []
    for ticker in ETF_MASTER.index:
        df = collector.get(ticker, periods=periods)
        if df.empty:
            continue
        turnover_억 = float((df["close"] * df["volume"]).mean() / 1e8)
        records.append({"ticker": ticker, "avg_turnover_억": turnover_억})

    rank_df = (
        pd.DataFrame(records)
        .sort_values("avg_turnover_억", ascending=False)
        .head(n)
        .set_index("ticker")
    )
    return ETF_MASTER.loc[rank_df.index].join(rank_df)


# ── 가격 데이터 수집기 ────────────────────────────────────────
class ETFDataCollector:
    """
    실제 운영 환경:
        - pykrx.stock.get_etf_ohlcv_by_date() 로 국내 ETF
        - yfinance.Ticker().history() 로 해외 ETF
    개발/테스트 환경:
        - generate_sample_data() 로 현실적 시뮬레이션 데이터
    """

    def __init__(self, mode: str = "sample", seed: int = 42):
        self.mode = mode
        self.seed = seed
        np.random.seed(seed)
        self._cache: dict[str, pd.DataFrame] = {}

    # ── 실제 데이터 수집 ────────────────────────────────────
    def fetch_pykrx(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """[실 운영용] pykrx로 KRX 상장 ETF OHLCV 수집 (인증 불필요)"""
        try:
            from pykrx import stock
            df = stock.get_market_ohlcv_by_date(start, end, ticker)
            if df.empty:
                return pd.DataFrame()
            df.index = pd.to_datetime(df.index)
            # 한국어 컬럼 → 영어 매핑
            col_map = {"시가": "open", "고가": "high", "저가": "low",
                       "종가": "close", "거래량": "volume"}
            df = df.rename(columns=col_map)
            return df[["open", "high", "low", "close", "volume"]]
        except Exception as e:
            print(f"[pykrx] {ticker} 수집 실패: {e}")
            return pd.DataFrame()

    def fetch_yfinance(self, ticker: str, period: str = "1y") -> pd.DataFrame:
        """[실 운영용] yfinance로 해외 ETF 수집"""
        try:
            import yfinance as yf
            df = yf.Ticker(ticker).history(period=period)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.columns = [c.lower() for c in df.columns]
            return df[["open", "high", "low", "close", "volume"]]
        except Exception as e:
            print(f"[yfinance] {ticker} 수집 실패: {e}")
            return pd.DataFrame()

    # ── 샘플 데이터 생성 ────────────────────────────────────
    # (시작가격, 연수익률, 연변동성, 거래량스케일)
    # 거래량스케일: 1.0 = 일평균 50K~2M주, 숫자 높을수록 거래 많음
    _PRICE_PARAMS: dict[str, tuple] = {
        # 국내주식 지수
        "069500": (28000, 0.08, 0.18, 4.0),   # KODEX 200
        "102110": (27000, 0.08, 0.18, 2.5),   # TIGER 200
        "229200": ( 8500, 0.04, 0.25, 2.0),   # KODEX 코스닥150
        # 국내주식 섹터
        "091160": (35000, 0.15, 0.28, 2.5),   # KODEX 반도체
        "305080": (12000, 0.10, 0.32, 2.0),   # KODEX 2차전지
        "139220": (14500, 0.12, 0.22, 1.2),   # TIGER 200 IT
        "157450": ( 8200, 0.08, 0.24, 0.8),   # TIGER 소프트웨어
        "244580": (18000, 0.06, 0.25, 1.0),   # KODEX 바이오
        "091180": ( 8500, 0.10, 0.22, 1.0),   # KODEX 은행
        "195980": (12000, 0.05, 0.20, 0.6),   # TIGER 에너지화학
        "280930": (11000, 0.09, 0.15, 0.7),   # KODEX 배당가치
        "315960": (13000, 0.08, 0.16, 0.6),   # TIGER 고배당
        # 파생
        "122630": (18000, 0.16, 0.36, 12.0),  # KODEX 레버리지 (거래량 최다)
        "233740": ( 9000, 0.08, 0.50,  6.0),  # KODEX 코스닥150레버리지
        "233160": ( 8500, 0.08, 0.50,  4.0),  # TIGER 코스닥150레버리지
        "252670": ( 3500,-0.16, 0.36,  5.0),  # KODEX 200선물인버스2X
        "114800": ( 6500,-0.12, 0.18,  3.0),  # KODEX 인버스
        "251340": ( 5000,-0.08, 0.50,  2.5),  # KODEX 코스닥150선물인버스
        # 해외주식 미국
        "360750": (18000, 0.25, 0.20,  3.5),  # TIGER 미국S&P500
        "379800": (16000, 0.25, 0.20,  3.0),  # KODEX 미국S&P500
        "360200": (14500, 0.25, 0.20,  1.8),  # ACE 미국S&P500
        "371460": (22000, 0.28, 0.22,  3.0),  # TIGER 미국나스닥100
        "381180": (18000, 0.28, 0.22,  2.0),  # KODEX 미국나스닥100
        "133690": (15000, 0.22, 0.20,  2.5),  # TIGER 미국S&P500선물
        "261240": ( 9800, 0.30, 0.30,  1.5),  # KODEX 미국반도체MV
        "406970": (22000, 0.32, 0.30,  2.0),  # TIGER 필라델피아반도체나스닥
        "448290": (15000, 0.35, 0.32,  1.8),  # TIGER 미국AI반도체핵심기업
        # 해외주식 글로벌
        "195930": (12000, 0.15, 0.16,  1.0),  # TIGER 선진국MSCI
        "192090": ( 9500, 0.05, 0.25,  0.8),  # TIGER 차이나CSI300
        "241180": (16000, 0.12, 0.20,  0.9),  # TIGER 일본니케이225
        # 채권
        "114260": (105000, 0.03, 0.04, 1.5),  # KODEX 국채3년
        "148070": (103000, 0.04, 0.06, 1.2),  # KOSEF 국고채10년
        "214980": (102500, 0.04, 0.02, 1.8),  # KODEX 단기채권PLUS
        "273130": (110000, 0.04, 0.05, 1.5),  # KODEX 종합채권
        "385720": ( 97000, 0.06, 0.08, 1.0),  # TIGER 미국채10년선물
        "453850": ( 85000, 0.08, 0.15, 1.2),  # ACE 미국30년국채
        # 원자재
        "272560": (11500, 0.18, 0.15,  1.2),  # TIGER 골드선물
        "261220": ( 8500, 0.05, 0.35,  0.8),  # KODEX WTI원유선물
        "284430": ( 7800, 0.08, 0.28,  0.5),  # KODEX 구리선물
        # 통화
        "168580": (10200, 0.03, 0.10,  0.8),  # KODEX 미국달러선물
        "261270": ( 9000, 0.06, 0.20,  0.5),  # KODEX 달러선물레버리지
        # 부동산
        "352560": (15000, 0.08, 0.15,  0.7),  # TIGER 부동산인프라
        "432320": (12000, 0.07, 0.14,  0.5),  # KODEX 한국부동산리츠
        # 신규 상장
        "458640": (12000, 0.35, 0.38,  1.5),  # KODEX AI반도체핵심장비
        "462180": (11500, 0.28, 0.35,  1.5),  # TIGER 글로벌AI인프라
        "465900": (10800, 0.22, 0.30,  1.2),  # KODEX 원자력발전SMR
        "468330": (11200, 0.18, 0.28,  1.3),  # TIGER 미국방산
        "471020": (10500, 0.25, 0.35,  1.2),  # KODEX 로봇AI
    }

    def generate_sample_data(self, ticker: str, periods: int = 252) -> pd.DataFrame:
        """현실적인 GBM 기반 가격 시뮬레이션 (거래량 스케일 반영)"""
        if ticker not in self._PRICE_PARAMS:
            return pd.DataFrame()

        params = self._PRICE_PARAMS[ticker]
        sp, ar, av = params[0], params[1], params[2]
        vol_scale = params[3] if len(params) > 3 else 1.0

        meta = ETF_MASTER.loc[ticker] if ticker in ETF_MASTER.index else None
        end_date = datetime(2026, 5, 16)
        all_dates = pd.bdate_range(end=end_date, periods=periods)

        if meta is not None:
            listed_dt = datetime.strptime(meta["listed"], "%Y%m%d")
            dates = all_dates[all_dates >= listed_dt]
        else:
            dates = all_dates

        n = len(dates)
        if n == 0:
            return pd.DataFrame()

        dt = 1 / 252
        drift = (ar - 0.5 * av**2) * dt
        diffusion = av * np.sqrt(dt)
        log_returns = np.random.normal(drift, diffusion, n)
        prices = sp * np.exp(np.cumsum(log_returns))

        opens  = prices * np.random.uniform(0.997, 1.003, n)
        highs  = prices * np.random.uniform(1.001, 1.010, n)
        lows   = prices * np.random.uniform(0.990, 0.999, n)
        vol_lo = int(50_000  * vol_scale)
        vol_hi = int(2_000_000 * vol_scale)
        vols   = np.random.randint(vol_lo, vol_hi, n).astype(float)

        return pd.DataFrame({
            "open":   opens.round(0),
            "high":   highs.round(0),
            "low":    lows.round(0),
            "close":  prices.round(0),
            "volume": vols,
        }, index=dates)

    def get(self, ticker: str, periods: int = 252) -> pd.DataFrame:
        """캐싱 포함 데이터 반환"""
        if ticker not in self._cache:
            if self.mode == "sample":
                self._cache[ticker] = self.generate_sample_data(ticker, periods)
            elif self.mode == "pykrx":
                end   = datetime.now().strftime("%Y%m%d")
                start = (datetime.now() - timedelta(days=int(periods * 1.5))).strftime("%Y%m%d")
                self._cache[ticker] = self.fetch_pykrx(ticker, start, end)
        return self._cache.get(ticker, pd.DataFrame())

    def get_all(self, tickers: list[str] = None, periods: int = 252) -> dict[str, pd.DataFrame]:
        """전체 유니버스 데이터 수집"""
        if tickers is None:
            tickers = list(ETF_MASTER.index)
        return {tk: self.get(tk, periods) for tk in tickers if not self.get(tk, periods).empty}

    def get_close_matrix(self, tickers: list[str] = None, periods: int = 252) -> pd.DataFrame:
        """종가 행렬 반환 (날짜 × ETF)"""
        all_data = self.get_all(tickers, periods)
        closes = {tk: df["close"] for tk, df in all_data.items()}
        return pd.DataFrame(closes).sort_index()


if __name__ == "__main__":
    collector = ETFDataCollector(mode="sample")
    top50 = get_top_volume_etfs(50, collector)
    print(f"거래량 상위 50개 ETF:\n")
    print(top50[["name", "category", "aum", "avg_turnover_억"]].to_string())
