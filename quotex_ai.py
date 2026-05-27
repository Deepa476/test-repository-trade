"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           QUOTEX AI TRADING ANALYZER v2.0 — Complete Enhanced Script        ║
║   Multi-Timeframe + ML (XGBoost) + AI (Claude) + Ensemble + News Filter     ║
╚══════════════════════════════════════════════════════════════════════════════╝

INSTALL DEPENDENCIES:
    pip install requests pandas numpy anthropic colorama tabulate python-dotenv xgboost scikit-learn joblib matplotlib

USAGE:
    python quotex_ai_analyzer.py
    python quotex_ai_analyzer.py --pair EURUSD --interval 1m --candles 100
    python quotex_ai_analyzer.py --pair GBPUSD --interval 5m --live
    python quotex_ai_analyzer.py --pair EURUSD --train            (train ML model first)
    python quotex_ai_analyzer.py --train-all --intervals 1m,5m,15m
    python quotex_ai_analyzer.py --pair EURUSD --backtest
    python quotex_ai_analyzer.py --pair EURUSD --every 2m
    python quotex_ai_analyzer.py --pair EURUSD --chart
    python quotex_ai_analyzer.py --pair EURUSD --live-chart --refresh 60

ENVIRONMENT (.env file):
    ANTHROPIC_API_KEY=your_key_here
    ALPHA_VANTAGE_KEY=optional
"""

import os
import sys
import time
import json
import re
import argparse
import logging
import requests
import warnings
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ── Optional colorama ─────────────────────────────────────────────────────────
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    GREEN   = Fore.GREEN
    RED     = Fore.RED
    YELLOW  = Fore.YELLOW
    CYAN    = Fore.CYAN
    MAGENTA = Fore.MAGENTA
    WHITE   = Fore.WHITE
    BOLD    = Style.BRIGHT
    RESET   = Style.RESET_ALL
except ImportError:
    GREEN = RED = YELLOW = CYAN = MAGENTA = WHITE = BOLD = RESET = ""

# ── Optional tabulate ─────────────────────────────────────────────────────────
try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

# ── Optional anthropic SDK ────────────────────────────────────────────────────
try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

# ── Optional ML libraries ─────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score
    import joblib
    HAS_ML = True
except ImportError:
    HAS_ML = False

load_dotenv()

logger = logging.getLogger(__name__)
SESSION = requests.Session()
REQUEST_TIMEOUT = 10


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
CONFIG = {
    "anthropic_api_key":        os.getenv("ANTHROPIC_API_KEY", ""),
    "model":                    os.getenv("ANTHROPIC_MODEL", "claude-3-7-sonnet-latest"),
    "min_confidence_to_trade":  65,
    "risk_per_trade_pct":       2.0,
    "default_balance":          10000,
    "data_source":              "yahoo",
    "alpha_vantage_key":        os.getenv("ALPHA_VANTAGE_KEY", "demo"),
    "ml_model_path":            "quotex_xgb_model.pkl",
    "ml_scaler_path":           "quotex_scaler.pkl",
    "ml_forward_bars":          4,
    "ml_min_move_atr":          0.12,
    "ml_min_signal_prob":       0.56,
    "direction_only_output":    True,
    "prediction_only":          True,
    "chart_candles":            120,
    "adx_trend_threshold":      25,
    "low_atr_pct":              0.01,
    "high_atr_pct":             0.8,
    "yahoo_retry_attempts":      3,
    "yahoo_retry_delay_sec":     1,
}

PAIR_MAP = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "EURJPY": "EURJPY=X",
    "EURGBP": "EURGBP=X",
    "EURCHF": "EURCHF=X",
    "EURAUD": "EURAUD=X",
    "EURCAD": "EURCAD=X",
    "EURNZD": "EURNZD=X",
    "GBPJPY": "GBPJPY=X",
    "GBPCHF": "GBPCHF=X",
    "GBPAUD": "GBPAUD=X",
    "GBPCAD": "GBPCAD=X",
    "GBPNZD": "GBPNZD=X",
    "AUDUSD": "AUDUSD=X",
    "AUDJPY": "AUDJPY=X",
    "AUDNZD": "AUDNZD=X",
    "AUDCAD": "AUDCAD=X",
    "AUDCHF": "AUDCHF=X",
    "USDCAD": "USDCAD=X",
    "NZDUSD": "NZDUSD=X",
    "NZDJPY": "NZDJPY=X",
    "NZDCAD": "NZDCAD=X",
    "NZDCHF": "NZDCHF=X",
    "CADJPY": "CADJPY=X",
    "CADCHF": "CADCHF=X",
    "CHFJPY": "CHFJPY=X",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "BNBUSD": "BNB-USD",
    "SOLUSD": "SOL-USD",
    "XRPUSD": "XRP-USD",
    "ADAUSD": "ADA-USD",
    "DOGEUSD": "DOGE-USD",
    "LTCUSD": "LTC-USD",
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "USOIL": "CL=F",
    "UKOIL": "BZ=F",
    "US500": "^GSPC",
    "NAS100": "^IXIC",
    "US30": "^DJI",
    "GER40": "^GDAXI",
    "UK100": "^FTSE",
    "JP225": "^N225",
}

COMMODITY_SYMBOLS = {"XAUUSD", "XAGUSD", "USOIL", "UKOIL"}
INDEX_SYMBOLS = {"US500", "NAS100", "US30", "GER40", "UK100", "JP225"}
FOREX_SYMBOLS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD",
    "NZDUSD", "USDCAD", "EURJPY", "GBPJPY",
]
CRYPTO_SYMBOLS = ["BTCUSD", "ETHUSD", "BNBUSD", "SOLUSD", "XRPUSD", "ADAUSD", "DOGEUSD", "LTCUSD"]
MARKET_SYMBOLS = sorted(INDEX_SYMBOLS | COMMODITY_SYMBOLS)

CURRENCY_CODES = {
    "USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD",
}

CRYPTO_CODES = {
    "BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "LTC",
}

DEFAULT_TRAIN_SYMBOLS = list(PAIR_MAP.keys())

TRAINING_SYMBOL_GROUPS = {
    "all": DEFAULT_TRAIN_SYMBOLS,
    "forex": FOREX_SYMBOLS,
    "crypto": CRYPTO_SYMBOLS,
    "indices": sorted(INDEX_SYMBOLS),
    "commodities": sorted(COMMODITY_SYMBOLS),
    "markets": MARKET_SYMBOLS,
}


def resolve_training_symbols(explicit_symbols: Optional[Sequence[str]] = None,
                             asset_group: str = "all") -> List[str]:
    if explicit_symbols:
        cleaned = [normalize_pair(symbol) for symbol in explicit_symbols]
        return [symbol for symbol in cleaned if symbol]

    group = str(asset_group).strip().lower()
    return list(TRAINING_SYMBOL_GROUPS.get(group, DEFAULT_TRAIN_SYMBOLS))

INTERVAL_MAP = {
    "1m":  ("1m",  "1d"),
    "5m":  ("5m",  "1mo"),
    "15m": ("15m", "1mo"),
    "30m": ("30m", "3mo"),
    "1h":  ("60m", "3mo"),
    "4h":  ("1h",  "3mo"),
    "1d":  ("1d",  "1y"),
}

# MTF hierarchy: base_tf -> [short, medium, long]
MTF_HIERARCHY = {
    "1m":  ["1m",  "5m",  "15m"],
    "5m":  ["5m",  "15m", "1h"],
    "15m": ["15m", "1h",  "4h"],
    "30m": ["30m", "1h",  "4h"],
    "1h":  ["1h",  "4h",  "1d"],
}

# Recognised signal values — used to guard dict lookups
_VALID_SIGNALS = {"UP", "DOWN", "WAIT"}
_DIRECTION_SIGNALS = {"UP", "DOWN"}


def normalize_pair(pair: str) -> str:
    """Normalize user-entered symbols like EUR/USD, btc-usd, or BTC USDT."""
    return re.sub(r"[^A-Z0-9]", "", str(pair).upper())


def parse_csv_list(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def interval_to_minutes(interval: str) -> int:
    text = str(interval).lower().strip()
    aliases = {"60m": 60, "1h": 60, "4h": 240, "1d": 1440}
    if text in aliases:
        return aliases[text]
    match = re.fullmatch(r"(\d+)([mhd])", text)
    if not match:
        return 1
    value = int(match.group(1))
    unit = match.group(2)
    return value * {"m": 1, "h": 60, "d": 1440}[unit]


def resample_ohlcv(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Resample 1m OHLCV data into a custom minute-based timeframe."""
    minutes = interval_to_minutes(interval)
    if minutes <= 1 or df.empty or "timestamp" not in df.columns:
        return df.copy().reset_index(drop=True)

    rule = f"{minutes}min"
    indexed = df.copy()
    indexed["timestamp"] = pd.to_datetime(indexed["timestamp"], utc=True, errors="coerce")
    indexed = indexed.dropna(subset=["timestamp"]).set_index("timestamp")

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    available = {k: v for k, v in agg.items() if k in indexed.columns}
    if not available:
        return df.copy().reset_index(drop=True)

    resampled = indexed.resample(rule).agg(available).dropna().reset_index()
    return resampled.reset_index(drop=True)


def stable_symbol_code(pair: str) -> float:
    normalized = normalize_pair(pair)
    if not normalized:
        return 0.0
    total = sum((idx + 1) * ord(ch) for idx, ch in enumerate(normalized))
    return (total % 997) / 997.0


def asset_class_code(pair: str) -> int:
    normalized = normalize_pair(pair)
    if normalized in INDEX_SYMBOLS:
        return 4
    if normalized in COMMODITY_SYMBOLS or normalized.startswith(("XAU", "XAG")):
        return 2
    if normalized[:3] in CRYPTO_CODES or normalized.endswith("USDT"):
        return 3
    if (
        len(normalized) >= 6 and
        normalized[:3] in CURRENCY_CODES and
        normalized[3:6] in CURRENCY_CODES
    ):
        return 1
    return 0


def direction_from_probs(up_prob: float, down_prob: float) -> str:
    return "UP" if up_prob >= down_prob else "DOWN"


def directional_confidence(up_score: float, down_score: float,
                           floor: int = 51, ceiling: int = 96) -> int:
    total = abs(up_score) + abs(down_score)
    if total <= 0:
        return floor
    raw = max(up_score, down_score) / total
    return int(min(ceiling, max(floor, round(raw * 100))))


def direction_from_indicators(df: pd.DataFrame) -> str:
    if df.empty:
        return "UP"
    last = df.iloc[-1]
    score = 0.0
    close = float(last.get("close", 0))
    if close > float(last.get("ema_9", close)):
        score += 1
    else:
        score -= 1
    if float(last.get("macd_hist", 0)) >= 0:
        score += 1
    else:
        score -= 1
    if float(last.get("di_plus", 0)) >= float(last.get("di_minus", 0)):
        score += 1
    else:
        score -= 1
    if int(last.get("supertrend", 1)) == 1:
        score += 1
    else:
        score -= 1
    return "UP" if score >= 0 else "DOWN"


# ══════════════════════════════════════════════════════════════════════════════
#  1. DATA FETCHER
# ══════════════════════════════════════════════════════════════════════════════
class DataFetcher:
    """Fetches OHLCV price data from Yahoo Finance or Binance."""

    @staticmethod
    def fetch_yahoo(pair: str, interval: str = "1m", candles: int = 100) -> pd.DataFrame:
        normalized = normalize_pair(pair)
        symbol = PAIR_MAP.get(normalized, pair)
        yf_interval, yf_range = INTERVAL_MAP.get(interval, ("1m", "1d"))
        url    = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        params = {"interval": yf_interval, "range": yf_range, "includePrePost": "false"}
        headers = {"User-Agent": "Mozilla/5.0"}
        last_error = None
        for attempt in range(CONFIG["yahoo_retry_attempts"]):
            try:
                resp = SESSION.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
                resp.raise_for_status()
                data = resp.json()
                chart = data.get("chart", {})
                results = chart.get("result")
                if not results:
                    raise RuntimeError("No Yahoo Finance data returned")
                result = results[0]
                timestamps = result.get("timestamp")
                quote_list = result.get("indicators", {}).get("quote", [])
                if not timestamps or not quote_list:
                    raise RuntimeError("Incomplete Yahoo Finance data returned")
                quote = quote_list[0]
                df = pd.DataFrame({
                    "timestamp": pd.to_datetime(timestamps, unit="s", utc=True),
                    "open":   quote.get("open"),
                    "high":   quote.get("high"),
                    "low":    quote.get("low"),
                    "close":  quote.get("close"),
                    "volume": quote.get("volume", [0] * len(timestamps)),
                })
                df = df.replace([np.inf, -np.inf], np.nan).dropna().tail(candles).reset_index(drop=True)
                if df.empty:
                    raise RuntimeError("Yahoo Finance fetch returned empty dataframe")
                return df
            except Exception as e:
                last_error = e
                logger.warning(
                    "Yahoo fetch attempt %s/%s failed for %s [%s]: %s",
                    attempt + 1,
                    CONFIG["yahoo_retry_attempts"],
                    symbol,
                    yf_interval,
                    e,
                )
                if attempt < CONFIG["yahoo_retry_attempts"] - 1:
                    time.sleep(CONFIG["yahoo_retry_delay_sec"])
        raise RuntimeError(f"Yahoo Finance fetch failed: {last_error}")

    @staticmethod
    def fetch_binance(pair: str, interval: str = "1m", candles: int = 100) -> pd.DataFrame:
        raw_pair = normalize_pair(pair)
        if raw_pair.endswith("USDT"):
            symbol = raw_pair
        elif raw_pair.endswith("USD"):
            symbol = raw_pair[:-3] + "USDT"
        else:
            symbol = raw_pair + "USDT"
        url    = "https://api.binance.com/api/v3/klines"
        params = {"symbol": symbol, "interval": interval, "limit": candles}
        try:
            resp = SESSION.get(url, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            raw = resp.json()
            df = pd.DataFrame(raw, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_vol", "trades",
                "taker_buy_base", "taker_buy_quote", "ignore"
            ])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)
            return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
        except Exception as e:
            raise RuntimeError(f"Binance fetch failed: {e}")

    @classmethod
    def fetch(cls, pair: str, interval: str = "1m", candles: int = 100,
              source: str = "yahoo") -> pd.DataFrame:
        normalized = normalize_pair(pair)
        interval = str(interval).lower().strip()

        def _fetch_from(src: str) -> pd.DataFrame:
            if src == "binance" or normalized in CRYPTO_CODES or normalized[:3] in CRYPTO_CODES:
                if interval in INTERVAL_MAP:
                    return cls.fetch_binance(pair, interval, candles)
                base = cls.fetch_binance(pair, "1m", max(candles * interval_to_minutes(interval), candles))
                return resample_ohlcv(base, interval).tail(candles).reset_index(drop=True)

            if interval in INTERVAL_MAP:
                return cls.fetch_yahoo(pair, interval, candles)
            base = cls.fetch_yahoo(pair, "1m", max(candles * interval_to_minutes(interval), candles))
            return resample_ohlcv(base, interval).tail(candles).reset_index(drop=True)

        try:
            return _fetch_from(source)
        except Exception as e:
            print(f"{YELLOW}⚠ Primary source failed ({e}), trying fallback...{RESET}")
            fallback_source = "yahoo" if source == "binance" else "binance"
            try:
                return _fetch_from(fallback_source)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Data fetch failed on {source} and {fallback_source}: {fallback_error}"
                ) from fallback_error


# ══════════════════════════════════════════════════════════════════════════════
#  2. TECHNICAL INDICATOR ENGINE  (Extended with ADX, Supertrend, HA, VWAP)
# ══════════════════════════════════════════════════════════════════════════════
class IndicatorEngine:
    """Calculates 25+ technical indicators on OHLCV data."""

    @staticmethod
    def _ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def _sma(series: pd.Series, period: int) -> pd.Series:
        return series.rolling(window=period).mean()

    @staticmethod
    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        rs    = gain / loss.replace(0, 1e-9)
        return 100 - (100 / (1 + rs))

    @classmethod
    def _atr(cls, df: pd.DataFrame, period: int = 14) -> pd.Series:
        h, l, c = df["high"], df["low"], df["close"]
        tr = pd.concat(
            [h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
            axis=1
        ).max(axis=1)
        return tr.rolling(period).mean()

    @classmethod
    def _adx(cls, df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Returns (ADX, DI+, DI-)."""
        up_move   = df["high"].diff()
        down_move = -df["low"].diff()
        pos_dm    = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        neg_dm    = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
        atr14     = cls._atr(df, period)
        di_pos    = 100 * cls._ema(pos_dm, period) / atr14.replace(0, 1e-9)
        di_neg    = 100 * cls._ema(neg_dm, period) / atr14.replace(0, 1e-9)
        dx        = 100 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0, 1e-9)
        adx       = cls._ema(dx, period)
        return adx, di_pos, di_neg

    @classmethod
    def _supertrend(cls, df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.Series:
        """
        Returns a Series of 1 (uptrend) or -1 (downtrend) for each bar.

        FIX: Original code used .iloc[i] = value on pandas Series copies, which raises
        ChainedAssignmentError in pandas >= 2.0.  We now operate on raw numpy arrays
        and wrap the result in a pd.Series at the end. The ATR period is now used
        directly so the signature and behavior stay aligned.
        """
        n = len(df)
        close  = df["close"].to_numpy(dtype=float)
        high   = df["high"].to_numpy(dtype=float)
        low    = df["low"].to_numpy(dtype=float)
        atr    = cls._atr(df, period).to_numpy(dtype=float)

        hl2    = (high + low) / 2.0
        upper  = hl2 + multiplier * atr
        lower  = hl2 - multiplier * atr

        final_upper = upper.copy()
        final_lower = lower.copy()
        trend       = np.ones(n, dtype=int)

        for i in range(1, n):
            # Upper band
            if upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
                final_upper[i] = upper[i]
            else:
                final_upper[i] = final_upper[i - 1]

            # Lower band
            if lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
                final_lower[i] = lower[i]
            else:
                final_lower[i] = final_lower[i - 1]

            # Trend direction
            if trend[i - 1] == -1 and close[i] > final_upper[i - 1]:
                trend[i] = 1
            elif trend[i - 1] == 1 and close[i] < final_lower[i - 1]:
                trend[i] = -1
            else:
                trend[i] = trend[i - 1]

        return pd.Series(trend, index=df.index, dtype=int)

    @classmethod
    def compute(cls, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        c  = df["close"]
        h  = df["high"]
        l  = df["low"]

        # ── Trend ─────────────────────────────────────────────────────────────
        df["ema_9"]  = cls._ema(c, 9)
        df["ema_21"] = cls._ema(c, 21)
        df["ema_50"] = cls._ema(c, 50)
        df["ema_20"] = cls._ema(c, 20)
        df["sma_20"] = cls._sma(c, 20)
        df["ema_9_vs_21"]    = (df["ema_9"]  - df["ema_21"]) / df["ema_21"].replace(0, 1e-9)
        df["ema_21_vs_50"]   = (df["ema_21"] - df["ema_50"]) / df["ema_50"].replace(0, 1e-9)
        df["ema_trend"]      = (df["ema_20"] - df["ema_50"]) / c.replace(0, 1e-9)
        df["close_vs_sma20"] = (c - df["sma_20"]) / df["sma_20"].replace(0, 1e-9)

        # ── MACD ──────────────────────────────────────────────────────────────
        ema12 = cls._ema(c, 12)
        ema26 = cls._ema(c, 26)
        df["macd"]        = ema12 - ema26
        df["macd_signal"] = cls._ema(df["macd"], 9)
        df["macd_hist"]   = df["macd"] - df["macd_signal"]

        # ── RSI ───────────────────────────────────────────────────────────────
        df["rsi"]      = cls._rsi(c, 14)
        df["rsi_fast"] = cls._rsi(c, 7)

        # ── Bollinger Bands ───────────────────────────────────────────────────
        bb_mid = cls._sma(c, 20)
        bb_std = c.rolling(20).std()
        df["bb_upper"] = bb_mid + 2 * bb_std
        df["bb_lower"] = bb_mid - 2 * bb_std
        df["bb_mid"]   = bb_mid
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mid.replace(0, 1e-9)
        df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, 1e-9)

        # ── Stochastic ────────────────────────────────────────────────────────
        low14  = l.rolling(14).min()
        high14 = h.rolling(14).max()
        df["stoch_k"] = 100 * (c - low14) / (high14 - low14).replace(0, 1e-9)
        df["stoch_d"] = cls._sma(df["stoch_k"], 3)

        # ── ATR ───────────────────────────────────────────────────────────────
        # Must be computed BEFORE Supertrend (which reads df["atr"])
        df["atr"]     = cls._atr(df, 14)
        df["atr_pct"] = df["atr"] / c.replace(0, 1e-9) * 100
        df["atr_ratio"] = df["atr"] / c.replace(0, 1e-9)

        # ── Williams %R ───────────────────────────────────────────────────────
        df["willr"] = -100 * (high14 - c) / (high14 - low14).replace(0, 1e-9)

        # ── CCI ───────────────────────────────────────────────────────────────
        typical = (h + l + c) / 3
        df["cci"] = (typical - cls._sma(typical, 20)) / (0.015 * typical.rolling(20).std().replace(0, 1e-9))

        # ── ADX (trend strength) ──────────────────────────────────────────────
        df["adx"], df["di_plus"], df["di_minus"] = cls._adx(df, 14)
        df["adx_trending"] = (df["adx"] > CONFIG["adx_trend_threshold"]).astype(int)  # 1 = trending market

        # ── Supertrend (requires df["atr"] already set above) ─────────────────
        df["supertrend"] = cls._supertrend(df, 10, 3.0)   # 1=bull, -1=bear

        # ── Heikin-Ashi ───────────────────────────────────────────────────────
        df["ha_close"] = (df["open"] + h + l + c) / 4
        df["ha_open"]  = ((df["open"] + c) / 2).shift(1)
        df["ha_trend"] = (df["ha_close"] > df["ha_open"]).astype(int)

        # ── VWAP ──────────────────────────────────────────────────────────────
        if "volume" in df.columns and df["volume"].sum() > 0:
            cum_vol = df["volume"].cumsum()
            cum_tpv = (df["volume"] * typical).cumsum()
            df["vwap"]       = cum_tpv / cum_vol.replace(0, 1e-9)
            df["above_vwap"] = (c > df["vwap"]).astype(int)
            df["vol_sma"]    = cls._sma(df["volume"], 20)
            df["vol_ratio"]  = df["volume"] / df["vol_sma"].replace(0, 1e-9)
        else:
            df["vwap"]       = c
            df["above_vwap"] = 0
            df["vol_ratio"]  = 1.0

        # ── Candlestick features ──────────────────────────────────────────────
        df["body"]       = (c - df["open"]).abs()
        df["upper_wick"] = h - df[["close", "open"]].max(axis=1)
        df["lower_wick"] = df[["close", "open"]].min(axis=1) - l
        df["is_bullish"] = (c > df["open"]).astype(int)
        df["is_doji"]    = (df["body"] < df["atr"] * 0.1).astype(int)

        # ── Chart-shape / price-action features for ML ───────────────────────
        candle_range = (h - l).replace(0, 1e-9)
        df["range_pct"]        = (h - l) / c.replace(0, 1e-9)
        df["body_pct"]         = (c - df["open"]) / c.replace(0, 1e-9)
        df["body_to_range"]    = df["body"] / candle_range
        df["upper_wick_pct"]   = df["upper_wick"] / candle_range
        df["lower_wick_pct"]   = df["lower_wick"] / candle_range
        df["close_location"]   = (c - l) / candle_range
        df["wick_imbalance"]   = (df["lower_wick"] - df["upper_wick"]) / candle_range

        df["log_ret_1"] = np.log(c / c.shift(1).replace(0, 1e-9))
        for period in (2, 3, 5, 10):
            df[f"ret_{period}"] = c.pct_change(period)
        for period in (5, 10, 20):
            df[f"volatility_{period}"] = df["log_ret_1"].rolling(period).std()

        df["ema9_slope_3"]      = df["ema_9"].pct_change(3)
        df["ema21_slope_5"]     = df["ema_21"].pct_change(5)
        df["rsi_slope_3"]       = df["rsi"].diff(3) / 100
        df["macd_hist_slope_3"] = (df["macd_hist"] - df["macd_hist"].shift(3)) / c.replace(0, 1e-9)
        df["adx_slope_3"]       = df["adx"].diff(3) / 100

        high20 = h.rolling(20).max()
        low20  = l.rolling(20).min()
        range20 = (high20 - low20).replace(0, 1e-9)
        prev_high20 = h.shift(1).rolling(20).max()
        prev_low20  = l.shift(1).rolling(20).min()
        df["range_pos_20"]       = (c - low20) / range20
        df["dist_high_20"]       = (high20 - c) / c.replace(0, 1e-9)
        df["dist_low_20"]        = (c - low20) / c.replace(0, 1e-9)
        df["dist_resistance_20"] = (prev_high20 - c) / c.replace(0, 1e-9)
        df["dist_support_20"]    = (c - prev_low20) / c.replace(0, 1e-9)
        df["breakout_high_20"]   = (c > prev_high20).astype(int)
        df["breakout_low_20"]    = (c < prev_low20).astype(int)

        bb_width_mean = df["bb_width"].rolling(50).mean()
        bb_width_std  = df["bb_width"].rolling(50).std()
        df["bb_width_z"] = (df["bb_width"] - bb_width_mean) / bb_width_std.replace(0, 1e-9)

        if "volume" in df.columns and df["volume"].sum() > 0:
            vol_mean = df["volume"].rolling(20).mean()
            vol_std  = df["volume"].rolling(20).std()
            df["volume_z"] = (df["volume"] - vol_mean) / vol_std.replace(0, 1e-9)
        else:
            df["volume_z"] = 0.0

        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            hour = ts.dt.hour + ts.dt.minute / 60.0
            dow = ts.dt.dayofweek
            df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
            df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
            df["dow_sin"]  = np.sin(2 * np.pi * dow / 7.0)
            df["dow_cos"]  = np.cos(2 * np.pi * dow / 7.0)
        else:
            df["hour_sin"] = df["hour_cos"] = df["dow_sin"] = df["dow_cos"] = 0.0

        # ── EMA 200 and long-term trend features ──────────────────────────────
        df["ema_200"] = cls._ema(c, 200)
        df["close_vs_ema200"] = (c - df["ema_200"]) / df["ema_200"].replace(0, 1e-9)
        df["ema_50_vs_200"] = (df["ema_50"] - df["ema_200"]) / df["ema_200"].replace(0, 1e-9)

        # ── Slow RSI & ROC ───────────────────────────────────────────────────
        df["rsi_slow"] = cls._rsi(c, 21)
        df["roc_5"] = c.pct_change(5)
        df["roc_10"] = c.pct_change(10)

        # ── Candlestick Patterns ──────────────────────────────────────────────
        df["pattern_doji"] = df["is_doji"]
        df["pattern_hammer"] = ((df["lower_wick"] > df["body"] * 2) & (df["upper_wick"] < df["body"] * 0.5)).astype(int)
        df["pattern_shooting_star"] = ((df["upper_wick"] > df["body"] * 2) & (df["lower_wick"] < df["body"] * 0.5)).astype(int)
        
        prev_close = df["close"].shift(1)
        prev_open = df["open"].shift(1)
        df["pattern_bullish_engulfing"] = ((prev_close < prev_open) & (df["close"] > df["open"]) & (df["close"] > prev_open) & (df["open"] < prev_close)).astype(int)
        df["pattern_bearish_engulfing"] = ((prev_close > prev_open) & (df["close"] < df["open"]) & (df["close"] < prev_open) & (df["open"] > prev_close)).astype(int)
        
        prev2_close = df["close"].shift(2)
        prev2_open = df["open"].shift(2)
        df["pattern_morning_star"] = ((prev2_close < prev2_open) & (prev_close.diff().abs() < df["atr"] * 0.3) & (df["close"] > df["open"]) & (df["close"] > prev2_open)).astype(int)
        df["pattern_evening_star"] = ((prev2_close > prev2_open) & (prev_close.diff().abs() < df["atr"] * 0.3) & (df["close"] < df["open"]) & (df["close"] < prev2_open)).astype(int)

        # ── Pivot points (on last complete bar) ───────────────────────────────
        if len(df) >= 2:
            prev_h = df["high"].iloc[-2]
            prev_l = df["low"].iloc[-2]
            prev_c = df["close"].iloc[-2]
            pivot  = (prev_h + prev_l + prev_c) / 3
            df["pivot"] = pivot
            df["r1"]    = 2 * pivot - prev_l
            df["s1"]    = 2 * pivot - prev_h
            df["r2"]    = pivot + (prev_h - prev_l)
            df["s2"]    = pivot - (prev_h - prev_l)

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna().reset_index(drop=True)
        if df.empty:
            raise ValueError("Indicator computation returned empty dataframe")
        return df


# ══════════════════════════════════════════════════════════════════════════════
#  3. PATTERN DETECTOR
# ══════════════════════════════════════════════════════════════════════════════
class PatternDetector:

    @staticmethod
    def detect(df: pd.DataFrame) -> list:
        if len(df) < 5:
            return []

        patterns = []
        last  = df.iloc[-1]
        prev  = df.iloc[-2]
        prev2 = df.iloc[-3]

        atr        = last.get("atr", last["high"] - last["low"])
        body       = abs(last["close"] - last["open"])
        upper_wick = last["high"] - max(last["close"], last["open"])
        lower_wick = min(last["close"], last["open"]) - last["low"]

        # ── Single candle ─────────────────────────────────────────────────────
        if body < atr * 0.1:
            patterns.append("Doji")
        if lower_wick > body * 2 and upper_wick < body * 0.5:
            patterns.append("Hammer (bullish)" if last["close"] > last["open"] else "Hanging Man (bearish)")
        if upper_wick > body * 2 and lower_wick < body * 0.5:
            patterns.append("Shooting Star (bearish)" if last["close"] < last["open"] else "Inverted Hammer")
        if body > atr * 1.5:
            patterns.append("Marubozu (bullish)" if last["close"] > last["open"] else "Marubozu (bearish)")

        # ── Two candle ────────────────────────────────────────────────────────
        if (prev["close"] < prev["open"] and last["close"] > last["open"] and
                last["close"] > prev["open"] and last["open"] < prev["close"]):
            patterns.append("Bullish Engulfing")
        if (prev["close"] > prev["open"] and last["close"] < last["open"] and
                last["close"] < prev["open"] and last["open"] > prev["close"]):
            patterns.append("Bearish Engulfing")
        if (prev["close"] < prev["open"] and last["close"] > last["open"] and
                last["open"] < prev["low"] and last["close"] > (prev["open"] + prev["close"]) / 2):
            patterns.append("Piercing Line (bullish)")
        if (prev["close"] > prev["open"] and last["close"] < last["open"] and
                last["open"] > prev["high"] and last["close"] < (prev["open"] + prev["close"]) / 2):
            patterns.append("Dark Cloud Cover (bearish)")
        if last["high"] < prev["high"] and last["low"] > prev["low"]:
            patterns.append("Inside Bar")
        if last["high"] > prev["high"] and last["low"] < prev["low"]:
            patterns.append("Outside Bar")
        if abs(last["high"] - prev["high"]) <= atr * 0.15 and last["close"] < last["open"]:
            patterns.append("Tweezer Top (bearish)")
        if abs(last["low"] - prev["low"]) <= atr * 0.15 and last["close"] > last["open"]:
            patterns.append("Tweezer Bottom (bullish)")

        # ── Three candle ──────────────────────────────────────────────────────
        if (prev2["close"] < prev2["open"] and
                abs(prev["close"] - prev["open"]) < atr * 0.3 and
                last["close"] > last["open"] and last["close"] > prev2["open"]):
            patterns.append("Morning Star (bullish)")
        if (prev2["close"] > prev2["open"] and
                abs(prev["close"] - prev["open"]) < atr * 0.3 and
                last["close"] < last["open"] and last["close"] < prev2["open"]):
            patterns.append("Evening Star (bearish)")
        if (prev2["close"] > prev2["open"] and prev["close"] > prev["open"] and
                last["close"] > last["open"] and
                prev["close"] > prev2["close"] and last["close"] > prev["close"]):
            patterns.append("Three White Soldiers (bullish)")
        if (prev2["close"] < prev2["open"] and prev["close"] < prev["open"] and
                last["close"] < last["open"] and
                prev["close"] < prev2["close"] and last["close"] < prev["close"]):
            patterns.append("Three Black Crows (bearish)")

        # ── Trend patterns ────────────────────────────────────────────────────
        closes = df["close"].tail(10)
        if closes.is_monotonic_increasing:
            patterns.append("Strong Uptrend")
        elif closes.is_monotonic_decreasing:
            patterns.append("Strong Downtrend")

        highs = df["high"].tail(5).to_numpy()
        lows  = df["low"].tail(5).to_numpy()
        if len(highs) == 5 and np.all(np.diff(highs[-3:]) > 0) and np.all(np.diff(lows[-3:]) > 0):
            patterns.append("Higher Highs / Higher Lows (bullish)")
        if len(lows) == 5 and np.all(np.diff(highs[-3:]) < 0) and np.all(np.diff(lows[-3:]) < 0):
            patterns.append("Lower Highs / Lower Lows (bearish)")

        if len(df) >= 25:
            prior_high = df["high"].iloc[-21:-1].max()
            prior_low  = df["low"].iloc[-21:-1].min()
            if last["close"] > prior_high:
                patterns.append("20-bar Breakout (bullish)")
            if last["close"] < prior_low:
                patterns.append("20-bar Breakdown (bearish)")

        # ── Double top/bottom ─────────────────────────────────────────────────
        recent_highs = df["high"].tail(20)
        if len(recent_highs) >= 20:
            top1 = recent_highs.iloc[:10].max()
            top2 = recent_highs.iloc[10:].max()
            if abs(top1 - top2) / (top1 + 1e-10) < 0.002:
                patterns.append("Double Top (bearish)")
        recent_lows = df["low"].tail(20)
        if len(recent_lows) >= 20:
            bot1 = recent_lows.iloc[:10].min()
            bot2 = recent_lows.iloc[10:].min()
            if abs(bot1 - bot2) / (bot1 + 1e-10) < 0.002:
                patterns.append("Double Bottom (bullish)")

        return patterns[:12]


# ══════════════════════════════════════════════════════════════════════════════
#  4. SIGNAL GENERATOR (Rule-Based with ADX filter)
# ══════════════════════════════════════════════════════════════════════════════
class SignalGenerator:

    @staticmethod
    def generate(df: pd.DataFrame, patterns: list) -> dict:

        if len(df) < 2:
            return {
                "signal": "WAIT",
                "confidence": 0,
                "score": 0,
                "risk": "HIGH",
                "reasons": ["Insufficient data"],
                "support": 0,
                "resistance": 0,
                "atr": 0,
                "rsi": 0,
                "macd": 0,
                "adx": 0,
            }

        last = df.iloc[-1]
        prev = df.iloc[-2]

        # FIX: keep score as float throughout to avoid type inconsistency
        score: float = 0.0
        reasons      = []
        max_score    = 0

        # ── Basic values ──────────────────────────────────────────────────────
        adx     = float(last.get("adx", 25))
        rsi     = float(last.get("rsi", 50))
        atr_pct = float(last.get("atr_pct", 0.1))
        bb_width = float(last.get("bb_width", 0))

        # ── Market regime detection ───────────────────────────────────────────
        trending_market = adx > CONFIG["adx_trend_threshold"]

        if trending_market:
            reasons.append(f"Trending market detected (ADX {adx:.1f})")
        else:
            reasons.append(f"Ranging/choppy market detected (ADX {adx:.1f})")

        # ── Volatility filter ─────────────────────────────────────────────────
        if atr_pct < CONFIG["low_atr_pct"]:
            return {
                "signal": "WAIT", "confidence": 20, "score": 0.0,
                "risk": "LOW", "reasons": ["Market volatility too low"],
                "support": 0, "resistance": 0,
                "atr": round(float(last.get("atr", 0)), 5),
                "rsi": round(rsi, 1),
                "macd": round(float(last.get("macd", 0)), 6),
                "adx": round(adx, 1),
            }

        if atr_pct > CONFIG["high_atr_pct"]:
            return {
                "signal": "WAIT", "confidence": 20, "score": 0.0,
                "risk": "HIGH", "reasons": ["Market volatility too high"],
                "support": 0, "resistance": 0,
                "atr": round(float(last.get("atr", 0)), 5),
                "rsi": round(rsi, 1),
                "macd": round(float(last.get("macd", 0)), 6),
                "adx": round(adx, 1),
            }

        # ── RSI logic ─────────────────────────────────────────────────────────
        max_score += 2

        if trending_market:
            if rsi > 60:
                score += 2
                reasons.append(f"Trending RSI bullish ({rsi:.1f})")
            elif rsi < 40:
                score -= 2
                reasons.append(f"Trending RSI bearish ({rsi:.1f})")
        else:
            if rsi < 30:
                score += 2
                reasons.append(f"Range RSI oversold ({rsi:.1f})")
            elif rsi > 70:
                score -= 2
                reasons.append(f"Range RSI overbought ({rsi:.1f})")

        # ── MACD ──────────────────────────────────────────────────────────────
        macd      = float(last.get("macd", 0))
        macd_sig  = float(last.get("macd_signal", 0))
        macd_hist = float(last.get("macd_hist", 0))
        prev_hist = float(prev.get("macd_hist", 0))

        max_score += 2

        if macd > macd_sig and macd_hist > 0:
            score += 2
            reasons.append("MACD bullish crossover")
        elif macd < macd_sig and macd_hist < 0:
            score -= 2
            reasons.append("MACD bearish crossover")

        if macd_hist > 0 and prev_hist < 0:
            score += 1
            reasons.append("MACD histogram turning bullish")
        elif macd_hist < 0 and prev_hist > 0:
            score -= 1
            reasons.append("MACD histogram turning bearish")

        # ── EMA alignment ─────────────────────────────────────────────────────
        close = float(last["close"])
        ema9  = float(last.get("ema_9",  close))
        ema21 = float(last.get("ema_21", close))
        ema50 = float(last.get("ema_50", close))

        prev_ema9  = float(prev.get("ema_9",  ema9))
        prev_ema21 = float(prev.get("ema_21", ema21))

        max_score += 4

        ema_gap = abs(ema9 - ema21)

        if close > ema9 > ema21 > ema50:
            if ema9 > prev_ema9 and ema21 > prev_ema21:
                score += 4
                reasons.append("Strong EMA bullish trend")
        elif close < ema9 < ema21 < ema50:
            if ema9 < prev_ema9 and ema21 < prev_ema21:
                score -= 4
                reasons.append("Strong EMA bearish trend")
        elif close > ema9 and ema9 > ema21:
            score += 1
            reasons.append("Weak EMA bullish structure")
        elif close < ema9 and ema9 < ema21:
            score -= 1
            reasons.append("Weak EMA bearish structure")

        if ema_gap < close * 0.0005:
            score *= 0.8          # FIX: no int() cast — score stays float
            reasons.append("EMAs too close → sideways market")

        # ── Bollinger Bands ───────────────────────────────────────────────────
        bb_pct = float(last.get("bb_pct", 0.5))

        max_score += 2

        if not trending_market:
            if bb_pct < 0.1:
                score += 2
                reasons.append("Price near lower Bollinger Band")
            elif bb_pct > 0.9:
                score -= 2
                reasons.append("Price near upper Bollinger Band")

        # ── Stochastic ────────────────────────────────────────────────────────
        stoch_k = float(last.get("stoch_k", 50))
        stoch_d = float(last.get("stoch_d", 50))

        max_score += 1

        if not trending_market:
            if stoch_k < 20 and stoch_k > stoch_d:
                score += 1
                reasons.append("Stochastic bullish reversal")
            elif stoch_k > 80 and stoch_k < stoch_d:
                score -= 1
                reasons.append("Stochastic bearish reversal")

        # ── Supertrend ────────────────────────────────────────────────────────
        st = int(last.get("supertrend", 0))

        max_score += 2

        if st == 1:
            score += 2
            reasons.append("Supertrend bullish")
        elif st == -1:
            score -= 2
            reasons.append("Supertrend bearish")

        # ── ADX direction ─────────────────────────────────────────────────────
        di_plus  = float(last.get("di_plus",  25))
        di_minus = float(last.get("di_minus", 25))

        max_score += 2

        if trending_market:
            if di_plus > di_minus:
                score += 2
                reasons.append("ADX confirms bullish trend")
            else:
                score -= 2
                reasons.append("ADX confirms bearish trend")

        # ── Heikin Ashi ───────────────────────────────────────────────────────
        ha_trend = int(last.get("ha_trend", 0))

        max_score += 1

        if ha_trend == 1:
            score += 1
            reasons.append("Heikin Ashi bullish")
        else:
            score -= 1
            reasons.append("Heikin Ashi bearish")

        # ── VWAP ──────────────────────────────────────────────────────────────
        above_vwap = int(last.get("above_vwap", 0))

        max_score += 1

        if above_vwap == 1:
            score += 1
            reasons.append("Price above VWAP")
        else:
            score -= 1
            reasons.append("Price below VWAP")

        # ── Wick filter ───────────────────────────────────────────────────────
        body = abs(float(last["close"]) - float(last["open"]))

        if body > 0:
            upper_wick = float(last["high"]) - max(float(last["close"]), float(last["open"]))
            lower_wick = min(float(last["close"]), float(last["open"])) - float(last["low"])
            wick_ratio = (upper_wick + lower_wick) / body
            if wick_ratio > 3:
                score *= 0.7
                reasons.append("High wick volatility detected")

        # ── Candle patterns ───────────────────────────────────────────────────
        max_score += 2

        bullish_p = ["bullish", "morning star", "hammer", "bottom", "piercing",
                     "soldiers", "higher highs", "breakout"]
        bearish_p = ["bearish", "evening star", "shooting star", "hanging", "top",
                     "dark cloud", "crows", "lower highs", "breakdown"]

        for p in patterns:
            pl = p.lower()
            if any(b in pl for b in bullish_p):
                score += 1
            if any(b in pl for b in bearish_p):
                score -= 1

        # ── Volume confirmation ───────────────────────────────────────────────
        volume     = float(last.get("volume", 0))
        avg_volume = float(df["volume"].tail(20).mean())

        max_score += 2

        if avg_volume > 0:
            volume_ratio = volume / avg_volume
            if close > ema9 and volume_ratio > 1.5:
                score += 2
                reasons.append(f"High bullish volume ({volume_ratio:.2f}x)")
            elif close < ema9 and volume_ratio > 1.5:
                score -= 2
                reasons.append(f"High bearish volume ({volume_ratio:.2f}x)")
            elif volume_ratio < 0.7:
                score *= 0.85
                reasons.append(f"Low volume market ({volume_ratio:.2f}x)")

        # ── Confidence ────────────────────────────────────────────────────────
        normalized = score / max_score if max_score else 0.0

        confidence = min(92, max(35, int(abs(normalized) * 100)))

        if not trending_market:
            confidence = int(confidence * 0.85)

        # ── Final signal ──────────────────────────────────────────────────────
        if score > 1:
            signal = "UP"
        elif score < -1:
            signal = "DOWN"
        else:
            signal = "WAIT"
            confidence = 30

        # ── Risk level ────────────────────────────────────────────────────────
        if atr_pct > 0.5 or bb_width > 0.02:
            risk = "HIGH"
        elif atr_pct > 0.15:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        # ── Support / resistance ──────────────────────────────────────────────
        recent     = df.tail(30)
        support    = round(float(recent["low"].min()),  5)
        resistance = round(float(recent["high"].max()), 5)

        return {
            "signal":     signal,
            "confidence": confidence,
            "score":      round(normalized, 3),
            "risk":       risk,
            "reasons":    reasons[:7],
            "support":    support,
            "resistance": resistance,
            "atr":        round(float(last.get("atr", 0)), 5),
            "rsi":        round(rsi, 1),
            "macd":       round(macd, 6),
            "adx":        round(adx, 1),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  5. MULTI-TIMEFRAME ANALYZER
# ══════════════════════════════════════════════════════════════════════════════
class MultiTimeframeAnalyzer:
    """Confirms or rejects signals across 3 timeframes."""

    def __init__(self):
        self.fetcher   = DataFetcher()
        self.indicator = IndicatorEngine()
        self.detector  = PatternDetector()
        self.sig_gen   = SignalGenerator()

    def analyze(self, pair: str, base_interval: str, candles: int = 100,
                source: Optional[str] = None) -> dict:
        base_interval = str(base_interval).lower().strip()
        timeframes = MTF_HIERARCHY.get(base_interval)
        if not timeframes:
            base_minutes = interval_to_minutes(base_interval)
            if base_minutes < 5:
                timeframes = [base_interval, "5m", "15m"]
            elif base_minutes < 15:
                timeframes = [base_interval, "15m", "1h"]
            elif base_minutes < 60:
                timeframes = [base_interval, "1h", "4h"]
            else:
                timeframes = [base_interval, "4h", "1d"]
        signals    = {}
        details    = {}
        source     = source or CONFIG["data_source"]

        for tf in timeframes:
            try:
                df   = self.fetcher.fetch(pair, tf, candles, source)
                df   = df.iloc[:-1].copy()
                df   = self.indicator.compute(df)
                pats = self.detector.detect(df)
                sig  = self.sig_gen.generate(df, pats)
                signals[tf] = sig["signal"]
                details[tf] = {
                    "signal":     sig["signal"],
                    "confidence": sig["confidence"],
                    "adx":        sig["adx"],
                }
            except Exception as e:
                signals[tf] = "WAIT"
                details[tf] = {"signal": "WAIT", "confidence": 0, "adx": 0, "error": str(e)}

        up_count   = sum(1 for s in signals.values() if s == "UP")
        down_count = sum(1 for s in signals.values() if s == "DOWN")
        total      = len(timeframes)

        if up_count == total:
            final = "UP";   confluence = 100
        elif down_count == total:
            final = "DOWN"; confluence = 100
        elif up_count > down_count:
            final = "UP";   confluence = int(up_count / total * 100)
        elif down_count > up_count:
            final = "DOWN"; confluence = int(down_count / total * 100)
        else:
            final = "WAIT"; confluence = 0

        return {
            "mtf_signal":   final,
            "confluence":   confluence,
            "tf_breakdown": details,
            "timeframes":   timeframes,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  6. ML PREDICTOR (XGBoost)
# ══════════════════════════════════════════════════════════════════════════════
class MLPredictor:
    """Trains and runs an XGBoost model on indicator and chart-shape features."""

    FEATURES = [
        "rsi", "rsi_fast", "macd_hist", "bb_pct", "bb_width",
        "stoch_k", "stoch_d", "atr_pct", "atr_ratio", "willr", "cci",
        "vol_ratio", "body", "upper_wick", "lower_wick",
        "ema_9_vs_21", "ema_21_vs_50", "ema_20", "ema_trend", "close_vs_sma20",
        "adx", "supertrend", "ha_trend", "above_vwap",
        "di_plus", "di_minus", "is_bullish", "is_doji",
        "range_pct", "body_pct", "body_to_range",
        "upper_wick_pct", "lower_wick_pct", "close_location",
        "wick_imbalance", "log_ret_1", "ret_2", "ret_3",
        "ret_5", "ret_10", "volatility_5", "volatility_10",
        "volatility_20", "ema9_slope_3", "ema21_slope_5",
        "rsi_slope_3", "macd_hist_slope_3", "adx_slope_3",
        "range_pos_20", "dist_high_20", "dist_low_20",
        "dist_resistance_20", "dist_support_20",
        "breakout_high_20", "breakout_low_20", "bb_width_z",
        "volume_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "ema_200", "close_vs_ema200", "ema_50_vs_200",
        "rsi_slow", "roc_5", "roc_10",
        "pattern_doji", "pattern_hammer", "pattern_shooting_star",
        "pattern_bullish_engulfing", "pattern_bearish_engulfing",
        "pattern_morning_star", "pattern_evening_star",
        "symbol_code", "asset_class", "interval_minutes",
    ]

    def __init__(self):
        self.model         = None
        self.model_path    = CONFIG["ml_model_path"]
        self.feature_names = list(self.FEATURES)
        self.metadata: Dict[str, Any] = {}

    @staticmethod
    def _add_context_features(df: pd.DataFrame, pair: str = "",
                              interval: str = "1m") -> pd.DataFrame:
        enriched = df.copy()
        enriched["symbol_code"] = stable_symbol_code(pair)
        enriched["asset_class"] = asset_class_code(pair)
        enriched["interval_minutes"] = interval_to_minutes(interval)
        return enriched

    def _safe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return training-aligned features, filling missing values safely."""
        X = df.reindex(columns=self.feature_names, fill_value=0)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        return X.astype(float)

    @staticmethod
    def _make_model(y_train: pd.Series) -> Any:
        positives = int((y_train == 1).sum())
        negatives = int((y_train == 0).sum())
        scale_pos_weight = negatives / positives if positives else 1.0
        return XGBClassifier(
            n_estimators=1200,
            max_depth=7,
            learning_rate=0.01,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=4,
            reg_alpha=0.3,
            gamma=0.2,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            tree_method="hist",
            verbosity=0,
        )

    def _prepare_training_data(self, df_full: pd.DataFrame, pair: str = "",
                               interval: str = "1m", forward_bars: int = 1,
                               min_move_atr: Optional[float] = None) -> Tuple[pd.DataFrame, pd.Series]:
        min_move_atr = CONFIG["ml_min_move_atr"] if min_move_atr is None else min_move_atr
        df_full = self._add_context_features(df_full, pair, interval)

        future_close = df_full["close"].shift(-forward_bars)
        move = future_close - df_full["close"]
        labels = (move > 0).astype(int)

        valid = future_close.notna()
        if min_move_atr and "atr" in df_full.columns:
            valid &= move.abs() >= (df_full["atr"].fillna(0) * min_move_atr)

        X = self._safe_features(df_full.loc[valid])
        y = labels.loc[valid].astype(int)
        return X, y

    def _fit_and_score(self, X: pd.DataFrame, y: pd.Series,
                       label: str = "ML") -> float:
        if not HAS_ML:
            print(f"{RED}XGBoost / scikit-learn not installed. "
                  f"Run: pip install xgboost scikit-learn joblib{RESET}")
            return 0.0

        if len(X) < 100:
            print(f"{RED}Not enough data for training (need >= 100 rows, got {len(X)}).{RESET}")
            return 0.0
        if y.nunique() < 2:
            print(f"{RED}Training data has only one class after filtering; lower --min-move-atr or fetch more candles.{RESET}")
            return 0.0

        n_splits = min(5, max(2, len(X) // 120))
        tscv   = TimeSeriesSplit(n_splits=n_splits)
        scores = []

        for train_idx, val_idx in tscv.split(X):
            if y.iloc[train_idx].nunique() < 2:
                continue
            fold_model = self._make_model(y.iloc[train_idx])
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = fold_model.predict(X.iloc[val_idx])
            scores.append(accuracy_score(y.iloc[val_idx], preds))

        if not scores:
            print(f"{RED}Unable to validate: each early time split had only one class.{RESET}")
            return 0.0

        mean_acc = float(np.mean(scores))
        print(f"  {label} CV Accuracy: "
              f"{GREEN if mean_acc > 0.55 else RED}{mean_acc*100:.1f}%{RESET} "
              f"± {np.std(scores)*100:.1f}%")

        # Final fit on all data
        self.model = self._make_model(y)
        self.model.fit(X, y)
        self.metadata.update({
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "rows": int(len(X)),
            "cv_accuracy": round(mean_acc, 4),
            "class_balance": {
                "down": int((y == 0).sum()),
                "up": int((y == 1).sum()),
            },
        })
        artifact = {
            "model": self.model,
            "feature_names": self.feature_names,
            "metadata": self.metadata,
        }
        joblib.dump(artifact, self.model_path)
        print(f"  Model saved → {self.model_path}")
        self.print_top_features()
        return mean_acc

    def train(self, df_full: pd.DataFrame, forward_bars: int = 1,
              pair: str = "", interval: str = "1m",
              min_move_atr: Optional[float] = None) -> float:
        X, y = self._prepare_training_data(df_full, pair, interval, forward_bars, min_move_atr)
        self.metadata = {
            "symbols": [normalize_pair(pair)] if pair else [],
            "intervals": [interval],
            "forward_bars": int(forward_bars),
            "min_move_atr": CONFIG["ml_min_move_atr"] if min_move_atr is None else min_move_atr,
            "mode": "single",
        }
        return self._fit_and_score(X, y, "ML")

    def train_many(self, datasets: Sequence[Tuple[str, str, pd.DataFrame]],
                   forward_bars: int = 1,
                   min_move_atr: Optional[float] = None) -> float:
        frames = []
        labels = []
        used_symbols = []
        used_intervals = []

        for pair, interval, df_full in datasets:
            X_part, y_part = self._prepare_training_data(
                df_full, pair, interval, forward_bars, min_move_atr
            )
            if len(X_part) == 0:
                continue
            frames.append(X_part)
            labels.append(y_part)
            used_symbols.append(normalize_pair(pair))
            used_intervals.append(interval)

        if not frames:
            print(f"{RED}No usable training datasets were collected.{RESET}")
            return 0.0

        X = pd.concat(frames, ignore_index=True)
        y = pd.concat(labels, ignore_index=True)
        self.metadata = {
            "symbols": sorted(set(used_symbols)),
            "intervals": sorted(set(used_intervals), key=interval_to_minutes),
            "forward_bars": int(forward_bars),
            "min_move_atr": CONFIG["ml_min_move_atr"] if min_move_atr is None else min_move_atr,
            "mode": "multi-symbol",
        }
        print(f"  Training rows after filtering: {len(X):,} "
              f"({len(set(used_symbols))} symbols, {len(set(used_intervals))} intervals)")
        return self._fit_and_score(X, y, "Multi-symbol ML")

    def _load_model(self) -> bool:
        try:
            loaded = joblib.load(self.model_path)
        except FileNotFoundError:
            return False
        except Exception as e:
            print(f"Failed to load model: {e}")
            return False

        if isinstance(loaded, dict) and "model" in loaded:
            self.model = loaded["model"]
            self.feature_names = list(loaded.get("feature_names", self.feature_names))
            self.metadata = loaded.get("metadata", {})
        else:
            self.model = loaded
            model_features = getattr(loaded, "feature_names_in_", None)
            if model_features is None and hasattr(loaded, "get_booster"):
                booster = loaded.get_booster()
                model_features = getattr(booster, "feature_names", None)
            self.feature_names = list(model_features) if model_features is not None else self.feature_names
            self.metadata = {"mode": "legacy"}
        return True

    def print_top_features(self, limit: int = 12) -> None:
        if self.model is None or not hasattr(self.model, "feature_importances_"):
            return
        importances = np.asarray(self.model.feature_importances_, dtype=float)
        if importances.size == 0 or importances.sum() == 0:
            return
        ranked = sorted(
            zip(self.feature_names, importances),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]
        pretty = ", ".join(f"{name}:{score:.3f}" for name, score in ranked)
        print(f"  Top learned features → {pretty}")

    def predict(self, df: pd.DataFrame, pair: str = "", interval: str = "1m") -> dict:
        if not HAS_ML:
            return {
                "ml_signal": "UNAVAILABLE", "ml_confidence": 0,
                "ml_up_prob": 0.5, "ml_down_prob": 0.5,
            }

        if self.model is None:
            if not self._load_model():
                return {
                    "ml_signal": "UNTRAINED", "ml_confidence": 0,
                    "ml_up_prob": 0.5, "ml_down_prob": 0.5,
                }

        enriched = self._add_context_features(df, pair, interval)
        X     = self._safe_features(enriched).iloc[[-1]]
        proba = self.model.predict_proba(X)[0]
        up_prob = float(proba[1])
        down_prob = float(proba[0])
        max_prob = max(up_prob, down_prob)
        edge = abs(up_prob - down_prob)

        sig = direction_from_probs(up_prob, down_prob)
        conf = int(max_prob * 100)

        return {
            "ml_signal":     sig,
            "ml_confidence": conf,
            "ml_up_prob":    round(up_prob, 3),
            "ml_down_prob":  round(down_prob, 3),
            "ml_edge":       round(edge, 3),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  7. MARKET FILTER (Session + News)
# ══════════════════════════════════════════════════════════════════════════════
class MarketFilter:
    """Filters trades based on market session and upcoming high-impact news."""

    @staticmethod
    def get_active_session() -> str:
        hour = datetime.now(timezone.utc).hour
        if 12 <= hour < 16:
            return "London/NY Overlap ★ (Best)"
        elif 7 <= hour < 12:
            return "London"
        elif 16 <= hour < 21:
            return "New York"
        elif 0 <= hour < 7:
            return "Tokyo/Asian"
        return "Low Liquidity (Avoid)"

    @staticmethod
    def is_good_session(pair: str) -> Tuple[bool, str]:
        session = MarketFilter.get_active_session()
        hour    = datetime.now(timezone.utc).hour

        if 21 <= hour or hour < 2:
            return False, f"Low liquidity period — {session}"
        if any(x in pair.upper() for x in ["EUR", "GBP"]) and not (7 <= hour < 21):
            return False, f"EUR/GBP best during London/NY sessions (current: {session})"
        return True, session

    @staticmethod
    def fetch_news(pair: str) -> list:
        """Fetch high-impact Forex Factory news near current time."""
        last_error = None
        try:
            for _ in range(3):
                try:
                    resp = SESSION.get(
                        "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
                        timeout=REQUEST_TIMEOUT,
                    )
                    resp.raise_for_status()
                    events = resp.json()
                    break
                except Exception as e:
                    last_error = e
                    time.sleep(1)
            else:
                raise RuntimeError(last_error)

            currencies = [pair[:3].upper(), pair[3:6].upper()]
            now        = datetime.now(timezone.utc)
            hits       = []

            for ev in events:
                if ev.get("impact") not in ("High", "Medium"):
                    continue
                if ev.get("currency") not in currencies:
                    continue
                try:
                    et   = datetime.strptime(ev["date"], "%Y-%m-%dT%H:%M:%S%z")
                    diff = (et - now).total_seconds() / 60
                    if -5 < diff < 30:
                        hits.append({
                            "title":        ev.get("title", "Unknown"),
                            "currency":     ev.get("currency", "?"),
                            "impact":       ev.get("impact", "?"),
                            "minutes_away": round(diff),
                        })
                except Exception:
                    pass
            return hits
        except Exception:
            return []

    @staticmethod
    def news_blocks_trade(pair: str) -> Tuple[bool, list]:
        """Returns (True if news blocks trade, list of upcoming events)."""
        news        = MarketFilter.fetch_news(pair)
        high_impact = [n for n in news if n["impact"] == "High" and abs(n["minutes_away"]) < 15]
        return bool(high_impact), news


# ══════════════════════════════════════════════════════════════════════════════
#  8. ENSEMBLE VOTER
# ══════════════════════════════════════════════════════════════════════════════
class EnsembleVoter:
    """Combines rule-based, ML, AI, and MTF signals into a single weighted vote."""

    WEIGHTS = {
        "rule": 0.20,
        "ml":   0.55,
        "ai":   0.05,
        "mtf":  0.20,
    }

    @staticmethod
    def vote(rule_sig: dict, ml_sig: dict, ai_result: dict, mtf_sig: dict) -> dict:
        scores: dict = {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 0.0}
        support_weights: dict = {"UP": 0.0, "DOWN": 0.0}

        def add(d: dict, sig_key: str, conf_key: str, weight: float) -> None:
            s = d.get(sig_key, "WAIT")
            # FIX: guard against unexpected signal strings (e.g. UNTRAINED / UNAVAILABLE)
            if s not in _VALID_SIGNALS:
                return
            c = d.get(conf_key, 50) / 100.0
            if s in _DIRECTION_SIGNALS:
                scores[s] += weight * c
                support_weights[s] += weight
            else:
                scores["NEUTRAL"] += weight * c

        add(rule_sig,  "signal",     "confidence",    EnsembleVoter.WEIGHTS["rule"])
        add(ml_sig,    "ml_signal",  "ml_confidence", EnsembleVoter.WEIGHTS["ml"])
        add(ai_result, "ai_signal",  "ai_confidence", EnsembleVoter.WEIGHTS["ai"])
        add(mtf_sig,   "mtf_signal", "confluence",    EnsembleVoter.WEIGHTS["mtf"])

        best = "UP" if scores["UP"] >= scores["DOWN"] else "DOWN"
        directional_total = scores["UP"] + scores["DOWN"]
        conf = directional_confidence(scores["UP"], scores["DOWN"])

        if directional_total <= 0:
            up_prob = float(ml_sig.get("ml_up_prob", 0.5))
            down_prob = float(ml_sig.get("ml_down_prob", 0.5))
            best = direction_from_probs(up_prob, down_prob)
            conf = int(max(up_prob, down_prob) * 100)
        elif support_weights[best] > 0:
            avg_support_conf = scores[best] / support_weights[best]
            other = "DOWN" if best == "UP" else "UP"
            opposition = scores[other] / directional_total if directional_total else 0.0
            agreement_bonus = 6 if support_weights[best] >= 0.75 and opposition < 0.15 else 0
            conf = int(min(94, max(51, round(avg_support_conf * 100) + agreement_bonus)))

        return {
            "ensemble_signal":     best,
            "ensemble_confidence": conf,
            "vote_breakdown":      {k: round(v, 3) for k, v in scores.items()},
        }


# ══════════════════════════════════════════════════════════════════════════════
#  9. AI ENHANCER (Claude)
# ══════════════════════════════════════════════════════════════════════════════
class AIEnhancer:

    def __init__(self, api_key: str):
        self.client = None
        if not HAS_ANTHROPIC:
            return
        if not api_key:
            if not CONFIG.get("prediction_only", False):
                print(f"{YELLOW}⚠ No Anthropic API key — AI enhancement disabled.{RESET}")
            return
        self.client = anthropic.Anthropic(api_key=api_key)

    def enhance(self, df: pd.DataFrame, rule_sig: dict, ml_sig: dict,
                mtf_sig: dict, pair: str, interval: str,
                patterns: list, session: str) -> dict:

        if not self.client:
            return {
                "ai_signal":        "UNAVAILABLE",
                "ai_confidence":    0,
                "ai_commentary":    "AI enhancement unavailable (no API key).",
                "key_factor":       "N/A",
                "risk_note":        "N/A",
                "final_signal":     "UNAVAILABLE",
                "final_confidence": 0,
            }

        last = df.iloc[-1]

        # FIX: explicitly cast numpy int types to Python int/float for json.dumps
        summary = {
            "pair":           pair,
            "timeframe":      interval,
            "session":        session,
            "close":          round(float(last["close"]),                     5),
            "rsi":            round(float(last.get("rsi",      50)),          1),
            "rsi_fast":       round(float(last.get("rsi_fast", 50)),          1),
            "macd_hist":      round(float(last.get("macd_hist", 0)),          6),
            "bb_pct":         round(float(last.get("bb_pct",  0.5)),          3),
            "stoch_k":        round(float(last.get("stoch_k", 50)),           1),
            "adx":            round(float(last.get("adx",     25)),           1),
            "supertrend":     int(last.get("supertrend", 0)),
            "above_vwap":     int(last.get("above_vwap", 0)),
            "atr_pct":        round(float(last.get("atr_pct", 0.1)),          4),
            "patterns":       patterns,
            "rule_signal":    rule_sig["signal"],
            "rule_confidence": rule_sig["confidence"],
            "rule_score":     rule_sig.get("score", 0),
            "rule_reasons":   rule_sig.get("reasons", []),
            "ml_signal":      ml_sig.get("ml_signal",     "N/A"),
            "ml_confidence":  ml_sig.get("ml_confidence", 0),
            "ml_up_prob":     ml_sig.get("ml_up_prob",    0.5),
            "mtf_signal":     mtf_sig.get("mtf_signal",   "N/A"),
            "mtf_confluence": mtf_sig.get("confluence",   0),
            "mtf_breakdown":  mtf_sig.get("tf_breakdown", {}),
        }

        prompt = f"""You are a professional binary options trader specializing in short-term scalping.

## Current Market Analysis
{json.dumps(summary, indent=2)}

## Your Task
Evaluate these 5 criteria and assign a score of -2 to +2 to each:
1. TREND      — Are EMAs, Supertrend, and ADX aligned?
2. MOMENTUM   — Do RSI, MACD, and Stochastic confirm direction?
3. CONFLUENCE — Do ML model, MTF analysis, and rule engine agree?
4. PATTERN    — Do candlestick patterns support the direction?
5. RISK       — Is this a clean setup (low noise, good session, no news)?

Then respond ONLY with valid JSON (no markdown, no extra text):
{{
  "scores": {{"trend": 0, "momentum": 0, "confluence": 0, "pattern": 0, "risk": 0}},
  "total_score": 0,
  "ai_signal": "UP or DOWN",
  "ai_confidence": 0,
  "ai_commentary": "2-3 sentence professional analysis",
  "key_factor": "single most important indicator right now",
  "risk_note": "1 sentence on biggest risk to this trade",
  "final_signal": "UP or DOWN",
  "final_confidence": 0
}}"""

        try:
            response = self.client.messages.create(
                model=CONFIG["model"],
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}]
            )
            raw    = response.content[0].text
            raw    = re.sub(r"```(?:json)?", "", raw).strip()
            result = json.loads(raw)
            if result.get("ai_signal") not in _DIRECTION_SIGNALS:
                result["ai_signal"] = direction_from_probs(
                    float(ml_sig.get("ml_up_prob", 0.5)),
                    float(ml_sig.get("ml_down_prob", 0.5)),
                )
            if result.get("final_signal") not in _DIRECTION_SIGNALS:
                result["final_signal"] = result["ai_signal"]
            return result
        except Exception as e:
            fallback = direction_from_probs(
                float(ml_sig.get("ml_up_prob", 0.5)),
                float(ml_sig.get("ml_down_prob", 0.5)),
            )
            return {
                "ai_signal":        fallback,
                "ai_confidence":    max(int(ml_sig.get("ml_confidence", 51)), 51),
                "ai_commentary":    f"AI analysis error: {e}",
                "key_factor":       "N/A",
                "risk_note":        "N/A",
                "final_signal":     fallback,
                "final_confidence": max(int(ml_sig.get("ml_confidence", 51)), 51),
            }


# ══════════════════════════════════════════════════════════════════════════════
#  10. RISK MANAGER
# ══════════════════════════════════════════════════════════════════════════════
class RiskManager:

    def __init__(self, balance: float, risk_pct: float = 2.0, max_trades: int = 10):
        self.initial_balance  = balance
        self.balance          = balance
        self.risk_pct         = risk_pct
        self.max_daily_trades = max_trades
        self.trades: list     = []

    @property
    def trade_amount(self) -> float:
        return round(self.balance * self.risk_pct / 100, 2)

    @property
    def daily_trades(self) -> int:
        today = datetime.now(timezone.utc).date()
        return sum(1 for t in self.trades if t["date"] == today)

    def can_trade(self, confidence: int) -> Tuple[bool, str]:
        if self.balance <= self.initial_balance * 0.70:
            return False, "Drawdown limit reached (30% loss)"
        if self.daily_trades >= self.max_daily_trades:
            return False, "Daily trade limit reached"
        if confidence < CONFIG["min_confidence_to_trade"]:
            return False, f"Confidence {confidence}% < minimum {CONFIG['min_confidence_to_trade']}%"
        return True, "OK"

    def record(self, signal: str, amount: float,
               result: Optional[str] = None, payout_pct: float = 87.0):
        pnl = 0.0
        if result == "WIN":
            pnl = amount * payout_pct / 100
            self.balance += pnl
        elif result == "LOSS":
            pnl = -amount
            self.balance += pnl
        self.trades.append({
            "date":   datetime.now(timezone.utc).date(),
            "time":   datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "signal": signal,
            "amount": amount,
            "result": result or "PENDING",
            "pnl":    pnl,
        })

    def stats(self) -> dict:
        closed = [t for t in self.trades if t["result"] in ("WIN", "LOSS")]
        wins   = sum(1 for t in closed if t["result"] == "WIN")
        total  = len(closed)
        return {
            "total_trades":    total,
            "wins":            wins,
            "losses":          total - wins,
            "win_rate":        f"{wins/total*100:.1f}%" if total else "N/A",
            "total_pnl":       round(self.balance - self.initial_balance, 2),
            "current_balance": round(self.balance, 2),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  11. DISPLAY ENGINE
# ══════════════════════════════════════════════════════════════════════════════
class Display:

    @staticmethod
    def banner():
        print(f"\n{BOLD}{CYAN}{'═'*65}")
        print(f"   QUOTEX AI ANALYZER v2.0  |  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"{'═'*65}{RESET}")

    @staticmethod
    def data_info(df: pd.DataFrame, pair: str, interval: str, session: str):
        print(f"\n{BOLD}📊 Market Data{RESET}")
        print(f"   Pair      : {CYAN}{pair}{RESET}")
        print(f"   Timeframe : {interval}")
        print(f"   Session   : {YELLOW}{session}{RESET}")
        print(f"   Candles   : {len(df)}")
        print(f"   Latest    : {df['timestamp'].iloc[-1].strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"   Close     : {BOLD}{df['close'].iloc[-1]:.5f}{RESET}")
        print(f"   High/Low  : {df['high'].iloc[-1]:.5f} / {df['low'].iloc[-1]:.5f}")

    @staticmethod
    def indicators(df: pd.DataFrame):
        last = df.iloc[-1]
        print(f"\n{BOLD}📈 Technical Indicators{RESET}")

        def v(key, default=0.0):
            val = last.get(key, default)
            return float(val) if val is not None else default

        rows = [
            ["RSI (14)",     f"{v('rsi'):.1f}",
             "Oversold" if v("rsi", 50) < 30 else "Overbought" if v("rsi", 50) > 70 else "Neutral"],
            ["RSI Fast (7)", f"{v('rsi_fast'):.1f}",
             "Oversold" if v("rsi_fast", 50) < 30 else "Overbought" if v("rsi_fast", 50) > 70 else "Neutral"],
            ["MACD Hist",    f"{v('macd_hist'):.6f}",
             "Bullish" if v("macd_hist") > 0 else "Bearish"],
            ["EMA 9/21",     f"{v('ema_9'):.5f} / {v('ema_21'):.5f}",
             "Bullish" if v("ema_9") > v("ema_21") else "Bearish"],
            ["BB %",         f"{v('bb_pct', 0.5)*100:.1f}%",
             "Oversold" if v("bb_pct", 0.5) < 0.2 else "Overbought" if v("bb_pct", 0.5) > 0.8 else "Mid"],
            ["Stoch K/D",    f"{v('stoch_k'):.1f} / {v('stoch_d'):.1f}",
             "Oversold" if v("stoch_k", 50) < 20 else "Overbought" if v("stoch_k", 50) > 80 else "Neutral"],
            ["ADX",          f"{v('adx'):.1f}",
             "Trending ✓" if v("adx") > CONFIG["adx_trend_threshold"] else "Choppy ✗"],
            ["DI+ / DI-",    f"{v('di_plus'):.1f} / {v('di_minus'):.1f}",
             "Bullish" if v("di_plus") > v("di_minus") else "Bearish"],
            ["Supertrend",   f"{'UP' if int(v('supertrend')) == 1 else 'DOWN'}",
             "Bullish" if int(v("supertrend")) == 1 else "Bearish"],
            ["Heikin-Ashi",  f"{'Bullish' if int(v('ha_trend')) == 1 else 'Bearish'}",
             "Bullish" if int(v("ha_trend")) == 1 else "Bearish"],
            ["VWAP",         f"{'Above' if int(v('above_vwap')) == 1 else 'Below'}",
             "Bullish" if int(v("above_vwap")) == 1 else "Bearish"],
            ["ATR %",        f"{v('atr_pct')*100:.3f}%", "Volatility"],
            ["Williams %R",  f"{v('willr', -50):.1f}",
             "Oversold" if v("willr", -50) < -80 else "Overbought" if v("willr", -50) > -20 else "Neutral"],
            ["CCI",          f"{v('cci'):.1f}",
             "Bullish" if v("cci") > 100 else "Bearish" if v("cci") < -100 else "Neutral"],
        ]
        if HAS_TABULATE:
            print(tabulate(rows, headers=["Indicator", "Value", "Signal"],
                           tablefmt="simple", colalign=("left", "right", "left")))
        else:
            for row in rows:
                print(f"   {row[0]:<18} {row[1]:<22} {row[2]}")

    @staticmethod
    def patterns(patterns: list):
        if not patterns:
            return
        print(f"\n{BOLD}🕯 Detected Patterns{RESET}")
        for p in patterns:
            icon  = ("↑" if any(x in p.lower() for x in ["bullish", "morning", "hammer", "bottom"])
                     else "↓" if any(x in p.lower() for x in ["bearish", "evening", "shooting", "hanging", "top"])
            else "→")
            color = GREEN if icon == "↑" else RED if icon == "↓" else YELLOW
            print(f"   {color}{icon} {p}{RESET}")

    @staticmethod
    def mtf(mtf_result: dict):
        print(f"\n{BOLD}🔭 Multi-Timeframe Analysis{RESET}")
        sig   = mtf_result.get("mtf_signal", "WAIT")
        conf  = mtf_result.get("confluence", 0)
        color = GREEN if sig == "UP" else RED if sig == "DOWN" else YELLOW
        sig_text = "NEUTRAL" if sig == "WAIT" else sig
        print(f"   MTF Signal   : {color}{BOLD}{sig_text}{RESET}  (confluence {conf}%)")
        for tf, detail in mtf_result.get("tf_breakdown", {}).items():
            s     = detail.get("signal", "?")
            c     = detail.get("confidence", 0)
            adx_v = detail.get("adx", 0)
            col   = GREEN if s == "UP" else RED if s == "DOWN" else YELLOW
            s_text = "NEUTRAL" if s == "WAIT" else s
            print(f"   {tf:<6}  →  {col}{s_text:<7}{RESET}  conf:{c}%  ADX:{adx_v:.1f}")

    @staticmethod
    def ml(ml_result: dict):
        sig   = ml_result.get("ml_signal", "N/A")
        conf  = ml_result.get("ml_confidence", 0)
        up_p  = ml_result.get("ml_up_prob",   0.5)
        dn_p  = ml_result.get("ml_down_prob", 0.5)
        color = GREEN if sig == "UP" else RED if sig == "DOWN" else YELLOW
        print(f"\n{BOLD}🤖 ML Model (XGBoost){RESET}")
        print(f"   Signal     : {color}{BOLD}{sig}{RESET}  ({conf}% confidence)")
        print(f"   UP prob    : {up_p:.1%}   DOWN prob: {dn_p:.1%}")
        if "ml_edge" in ml_result:
            print(f"   Edge       : {ml_result['ml_edge']:.1%}")

    @staticmethod
    def ensemble(ens: dict):
        sig   = ens.get("ensemble_signal", "WAIT")
        conf  = ens.get("ensemble_confidence", 0)
        color = GREEN if sig == "UP" else RED if sig == "DOWN" else YELLOW
        print(f"\n{BOLD}{'═'*65}")
        print(f"  ⚡ ENSEMBLE SIGNAL: {color}{BOLD}{sig}{RESET}  ({conf}% confidence)")
        breakdown = ens.get("vote_breakdown", {})
        up_s  = breakdown.get("UP",   0)
        dn_s  = breakdown.get("DOWN", 0)
        neutral_s = breakdown.get("NEUTRAL", breakdown.get("WAIT", 0))
        print(f"  Vote weights →  UP:{up_s:.3f}  DOWN:{dn_s:.3f}  NEUTRAL:{neutral_s:.3f}")
        print(f"{'═'*65}{RESET}")

    @staticmethod
    def signal(rule_result: dict):
        sig   = rule_result.get("signal", "WAIT")
        conf  = rule_result.get("confidence", 0)
        risk  = rule_result.get("risk", "MEDIUM")
        color = GREEN if sig == "UP" else RED if sig == "DOWN" else YELLOW
        rcolor = GREEN if risk == "LOW" else YELLOW if risk == "MEDIUM" else RED
        sig_text = "NEUTRAL" if sig == "WAIT" else sig
        print(f"\n{BOLD}📉 Rule-Based Signal{RESET}")
        print(f"   Signal     : {color}{BOLD}{sig_text}{RESET}  ({conf}%)")
        print(f"   Risk       : {rcolor}{risk}{RESET}")
        print(f"   ADX        : {rule_result.get('adx', 0):.1f}")
        print(f"   Support    : {rule_result.get('support', 'N/A')}   "
              f"Resistance: {rule_result.get('resistance', 'N/A')}")
        print(f"\n{BOLD}   Reasons:{RESET}")
        for r in rule_result.get("reasons", []):
            print(f"   • {r}")

    @staticmethod
    def ai_result(ai_res: dict):
        print(f"\n{BOLD}🧠 AI Commentary (Claude){RESET}")
        print(f"   Signal     : {ai_res.get('ai_signal','?')}  ({ai_res.get('ai_confidence',0)}%)")
        print(f"   {CYAN}{ai_res.get('ai_commentary','')}{RESET}")
        if ai_res.get("key_factor"):
            print(f"   ⚡ Key Factor : {ai_res['key_factor']}")
        if ai_res.get("risk_note"):
            print(f"   ⚠  Risk Note  : {ai_res['risk_note']}")

    @staticmethod
    def news(news_list: list, blocked: bool):
        if not news_list:
            return
        print(f"\n{BOLD}📰 Upcoming News{RESET}")
        for n in news_list:
            impact_color = RED if n["impact"] == "High" else YELLOW
            print(f"   {impact_color}[{n['impact']}]{RESET} {n['currency']} — {n['title']} "
                  f"({n['minutes_away']:+.0f} min)")
        if blocked:
            print(f"   {RED}⛔ HIGH-IMPACT NEWS IMMINENT — Trade blocked!{RESET}")

    @staticmethod
    def trade_advice(can_trade: bool, reason: str, amount: float,
                     sig: str, ensemble_conf: int):
        print(f"\n{BOLD}💰 Trade Advice{RESET}")
        if can_trade:
            color = GREEN if sig == "UP" else RED
            print(f"   {GREEN}✅ TRADE APPROVED{RESET}")
            print(f"   Direction        : {color}{BOLD}{sig}{RESET}")
            print(f"   Amount           : ₹{amount:,.2f}")
            print(f"   Ensemble Conf    : {ensemble_conf}%")
            print(f"   Expiry           : 1 minute (recommended)")
        else:
            print(f"   {RED}🚫 NO TRADE — {reason}{RESET}")

    @staticmethod
    def prediction(result: dict):
        sig = result.get("ensemble_signal", "UP")
        conf = int(result.get("ensemble_confidence", 51))
        color = GREEN if sig == "UP" else RED
        print(f"{BOLD}{color}{sig}{RESET}  {conf}% confidence")

    @staticmethod
    def footer():
        print(f"\n{YELLOW}⚠  WARNING: Educational purposes only.")
        print(f"   Binary options carry significant risk of loss.")
        print(f"   Never risk money you cannot afford to lose.{RESET}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  12. CHART RENDERER
# ══════════════════════════════════════════════════════════════════════════════
class ChartRenderer:
    """Draws a candle chart with the current prediction and detected patterns."""

    @staticmethod
    def _load_matplotlib(show: bool, save_path: Optional[str]):
        try:
            import matplotlib
            if save_path and not show:
                matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            return plt, Rectangle
        except ImportError as e:
            raise RuntimeError(
                "matplotlib is required for chart mode. Run: pip install matplotlib"
            ) from e

    @staticmethod
    def _pattern_text(patterns: Sequence[str], limit: int = 5) -> str:
        if not patterns:
            return "Patterns: none detected"
        return "Patterns: " + " | ".join(str(p) for p in patterns[:limit])

    @classmethod
    def render(cls, df: pd.DataFrame, result: dict,
               save_path: Optional[str] = None, show: bool = True,
               fig=None, ax=None, pause_seconds: Optional[float] = None):
        plt, Rectangle = cls._load_matplotlib(show, save_path)

        plot_df = df.tail(CONFIG["chart_candles"]).copy().reset_index(drop=True)
        if plot_df.empty:
            raise RuntimeError("No chart data available.")

        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=(13, 7))
        else:
            ax.clear()

        up_color = "#16a34a"
        down_color = "#dc2626"
        neutral_color = "#64748b"
        grid_color = "#d9e2ec"
        width = 0.62
        x_values = np.arange(len(plot_df))

        for i, row in plot_df.iterrows():
            open_price = float(row["open"])
            close_price = float(row["close"])
            high_price = float(row["high"])
            low_price = float(row["low"])
            color = up_color if close_price >= open_price else down_color

            ax.vlines(i, low_price, high_price, color=color, linewidth=1.1, alpha=0.95)
            body_bottom = min(open_price, close_price)
            body_height = abs(close_price - open_price)
            min_body = max(float(row.get("atr", 0)) * 0.015, close_price * 0.00001)
            if body_height < min_body:
                body_height = min_body
                body_bottom -= min_body / 2
            rect = Rectangle(
                (i - width / 2, body_bottom),
                width,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.8,
                alpha=0.88,
            )
            ax.add_patch(rect)

        for col, color, label in [
            ("ema_9", "#2563eb", "EMA 9"),
            ("ema_21", "#f59e0b", "EMA 21"),
            ("ema_50", "#7c3aed", "EMA 50"),
        ]:
            if col in plot_df.columns:
                ax.plot(x_values, plot_df[col], color=color, linewidth=1.2, label=label)

        support = result.get("support") or float(plot_df["low"].tail(30).min())
        resistance = result.get("resistance") or float(plot_df["high"].tail(30).max())
        ax.axhline(float(support), color="#0f766e", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axhline(float(resistance), color="#b45309", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.text(len(plot_df) - 1, float(support), " support", color="#0f766e", va="bottom", fontsize=9)
        ax.text(len(plot_df) - 1, float(resistance), " resistance", color="#b45309", va="top", fontsize=9)

        last = plot_df.iloc[-1]
        sig = result.get("ensemble_signal", "UP")
        conf = int(result.get("ensemble_confidence", 51))
        pred_color = up_color if sig == "UP" else down_color
        marker = "^" if sig == "UP" else "v"
        marker_y = float(last["low"]) if sig == "UP" else float(last["high"])
        offset = max(float(last.get("atr", 0)), float(plot_df["high"].max() - plot_df["low"].min()) * 0.02)
        marker_y = marker_y - offset * 0.35 if sig == "UP" else marker_y + offset * 0.35

        ax.scatter([len(plot_df) - 1], [marker_y], marker=marker, s=180,
                   color=pred_color, edgecolor="black", linewidth=0.8, zorder=6)
        ax.annotate(
            f"{sig} {conf}%",
            xy=(len(plot_df) - 1, marker_y),
            xytext=(-92, 30 if sig == "UP" else -42),
            textcoords="offset points",
            color="white",
            fontsize=12,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc=pred_color, ec="none", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=pred_color, linewidth=1.2),
        )

        pair = result.get("pair", "SYMBOL")
        interval = result.get("interval", "")
        latest_ts = plot_df.iloc[-1].get("timestamp", "")
        latest_text = str(latest_ts)
        if hasattr(latest_ts, "strftime"):
            latest_text = latest_ts.strftime("%Y-%m-%d %H:%M UTC")

        ax.set_title(
            f"{pair} {interval} real-time prediction: {sig} {conf}% | {latest_text}",
            fontsize=14,
            fontweight="bold",
            color=pred_color,
            pad=14,
        )
        ax.text(
            0.012, 0.985,
            cls._pattern_text(result.get("patterns", [])),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=neutral_color, alpha=0.88),
        )
        ax.text(
            0.012, 0.02,
            f"ML: {result.get('ml_signal', 'N/A')} {result.get('ml_confidence', 0)}%  |  "
            f"MTF: {result.get('mtf_signal', 'NEUTRAL')} {result.get('mtf_confluence', 0)}%",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=grid_color, alpha=0.86),
        )

        tick_count = min(8, len(plot_df))
        tick_positions = np.linspace(0, len(plot_df) - 1, tick_count, dtype=int)
        tick_labels = []
        for pos in tick_positions:
            ts = plot_df.iloc[pos].get("timestamp", pos)
            tick_labels.append(ts.strftime("%H:%M") if hasattr(ts, "strftime") else str(pos))
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=0)
        ax.set_ylabel("Price")
        ax.grid(True, color=grid_color, linestyle="-", linewidth=0.6, alpha=0.7)
        ax.legend(loc="upper right", frameon=True, fontsize=9)
        ax.margins(x=0.02, y=0.10)
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=140, bbox_inches="tight")
            print(f"Chart saved: {save_path}")

        if show:
            plt.show(block=pause_seconds is None)
            if pause_seconds is not None:
                plt.pause(pause_seconds)
        return fig, ax


# ══════════════════════════════════════════════════════════════════════════════
#  13. MAIN ANALYZER (Orchestrator)
# ══════════════════════════════════════════════════════════════════════════════
class QuotexAnalyzer:

    def __init__(self):
        self.fetcher   = DataFetcher()
        self.indicator = IndicatorEngine()
        self.detector  = PatternDetector()
        self.sig_gen   = SignalGenerator()
        self.mtf       = MultiTimeframeAnalyzer()
        self.ml        = MLPredictor()
        self.market    = MarketFilter()
        self.ai        = AIEnhancer(CONFIG["anthropic_api_key"])
        self.ensemble  = EnsembleVoter()
        self.risk      = RiskManager(CONFIG["default_balance"], CONFIG["risk_per_trade_pct"])
        self.display   = Display()

    # ── Train ML model ────────────────────────────────────────────────────────
    def train_ml(self, pair: str = "EURUSD", interval: str = "1m", candles: int = 1000,
                 forward_bars: int = 1, min_move_atr: Optional[float] = None):
        print(f"\n{BOLD}🔬 Training ML model on {pair} [{interval}] — {candles} candles...{RESET}")
        df  = self.fetcher.fetch(pair, interval, candles, CONFIG["data_source"])
        df  = df.iloc[:-1].copy()
        # Indicators are computed before any label construction or splitting to avoid leakage.
        df  = self.indicator.compute(df)
        acc = self.ml.train(df, forward_bars, pair, interval, min_move_atr)
        if acc > 0:
            print(f"{GREEN}✅ Training complete. Accuracy: {acc*100:.1f}%{RESET}")
        return acc

    # ── Train on multiple symbols / intervals ────────────────────────────────
    def train_ml_all(self, pairs: Sequence[str], intervals: Sequence[str],
                     candles: int = 1000, forward_bars: int = 1,
                     min_move_atr: Optional[float] = None) -> float:
        print(f"\n{BOLD}🔬 Training ML model across {len(pairs)} symbols "
              f"and {len(intervals)} interval(s)...{RESET}")
        datasets: List[Tuple[str, str, pd.DataFrame]] = []

        for pair in pairs:
            for interval in intervals:
                try:
                    print(f"  Fetching {pair:<8} [{interval}]...")
                    df = self.fetcher.fetch(pair, interval, candles, CONFIG["data_source"])
                    df = df.iloc[:-1].copy()
                    # Indicators are computed before any label construction or splitting to avoid leakage.
                    df = self.indicator.compute(df)
                    if len(df) < 100:
                        print(f"    skipped: only {len(df)} usable rows after indicators")
                        continue
                    datasets.append((pair, interval, df))
                    print(f"    usable rows: {len(df)}")
                except Exception as e:
                    print(f"    skipped: {e}")

        acc = self.ml.train_many(datasets, forward_bars, min_move_atr)
        if acc > 0:
            print(f"{GREEN}✅ Multi-symbol training complete. Accuracy: {acc*100:.1f}%{RESET}")
        return acc

    # ── Single analysis run ───────────────────────────────────────────────────
    def run_once(self, pair: str = "EURUSD", interval: str = "1m",
                 candles: int = 100, verbose: bool = True,
                 include_frame: bool = False) -> dict:

        show_details = verbose and not CONFIG["prediction_only"]

        if show_details:
            self.display.banner()

        # ── Session & news check ──────────────────────────────────────────────
        session_ok, session = self.market.is_good_session(pair)
        news_blocked, news  = self.market.news_blocks_trade(pair)

        if show_details:
            print(f"\n  📡 Fetching data for {pair} [{interval}]...")

        # ── Fetch & compute ───────────────────────────────────────────────────
        df       = self.fetcher.fetch(pair, interval, candles, CONFIG["data_source"])
        df       = df.iloc[:-1].copy()
        df       = self.indicator.compute(df)
        patterns = self.detector.detect(df)

        if show_details:
            self.display.data_info(df, pair, interval, session)
            self.display.indicators(df)
            self.display.patterns(patterns)
            self.display.news(news, news_blocked)

        # ── Rule-based signal ─────────────────────────────────────────────────
        rule_sig = self.sig_gen.generate(df, patterns)
        if show_details:
            self.display.signal(rule_sig)

        # ── Multi-timeframe analysis ──────────────────────────────────────────
        if show_details:
            print(f"\n  🔭 Running multi-timeframe analysis...")
        mtf_result = self.mtf.analyze(pair, interval, candles, CONFIG["data_source"])
        if show_details:
            self.display.mtf(mtf_result)

        # ── ML prediction ─────────────────────────────────────────────────────
        ml_result = self.ml.predict(df, pair, interval)
        if show_details:
            self.display.ml(ml_result)

        # ── AI enhancement ────────────────────────────────────────────────────
        if show_details:
            print(f"\n  🧠 Consulting Claude AI...")
        ai_result = self.ai.enhance(df, rule_sig, ml_result, mtf_result,
                                    pair, interval, patterns, session)
        if show_details:
            self.display.ai_result(ai_result)

        # ── Ensemble vote ─────────────────────────────────────────────────────
        ens = self.ensemble.vote(rule_sig, ml_result, ai_result, mtf_result)
        if show_details:
            self.display.ensemble(ens)

        # ── Final signal (ensemble wins) ──────────────────────────────────────
        final_sig  = ens["ensemble_signal"]
        final_conf = ens["ensemble_confidence"]

        if final_sig not in _DIRECTION_SIGNALS:
            final_sig = direction_from_indicators(df)
            final_conf = max(51, final_conf)

        prediction_conf = max(51, int(final_conf))
        trade_conf = prediction_conf

        # Session penalty
        if not session_ok:
            trade_conf = int(trade_conf * 0.80)

        # ── Risk check ────────────────────────────────────────────────────────
        can_trade, reason = self.risk.can_trade(trade_conf)
        if news_blocked:
            can_trade = False
            reason = "High-impact news nearby"

        if show_details:
            self.display.trade_advice(can_trade, reason, self.risk.trade_amount,
                                      final_sig, trade_conf)
            self.display.footer()

        result = {
            "pair":                pair,
            "interval":            interval,
            "timestamp":           datetime.now(timezone.utc).isoformat(),
            "session":             session,
            "rule_signal":         rule_sig["signal"],
            "rule_confidence":     rule_sig["confidence"],
            "ml_signal":           ml_result.get("ml_signal",     "N/A"),
            "ml_confidence":       ml_result.get("ml_confidence", 0),
            "ai_signal":           ai_result.get("ai_signal",     "N/A"),
            "ai_confidence":       ai_result.get("ai_confidence", 0),
            "mtf_signal":          mtf_result["mtf_signal"],
            "mtf_confluence":      mtf_result["confluence"],
            "ensemble_signal":     final_sig,
            "ensemble_confidence": prediction_conf,
            "trade_confidence":    trade_conf,
            "can_trade":           can_trade,
            "trade_amount":        self.risk.trade_amount,
            "patterns":            patterns,
            "vote_breakdown":      ens.get("vote_breakdown", {}),
            "news":                news,
            "news_blocked":        news_blocked,
            "adx":                 rule_sig.get("adx", 0),
            "support":             rule_sig.get("support", 0),
            "resistance":          rule_sig.get("resistance", 0),
        }
        if verbose and not show_details:
            self.display.prediction(result)
        if include_frame:
            result["_chart_df"] = df

        return result

    # ── Live mode ─────────────────────────────────────────────────────────────
    def run_live(self, pair: str = "EURUSD", interval: str = "1m",
                 candles: int = 100, refresh_sec: int = 60):
        print(f"{BOLD}{GREEN}🚀 Live mode — {pair} [{interval}] — refresh every {refresh_sec}s")
        print(f"   Press Ctrl+C to stop.{RESET}\n")
        try:
            while True:
                result = self.run_once(pair, interval, candles)
                stats  = self.risk.stats()
                print(f"\n{BOLD}📋 Session Stats:{RESET} "
                      f"Trades: {stats['total_trades']} | "
                      f"Win Rate: {stats['win_rate']} | "
                      f"P&L: ₹{stats['total_pnl']:+,.2f}")
                print(f"\n{'─'*65}")
                print(f"  Next refresh in {refresh_sec}s... (Ctrl+C to stop)")
                time.sleep(refresh_sec)
        except KeyboardInterrupt:
            print(f"\n{YELLOW}Bot stopped.{RESET}")
            stats = self.risk.stats()
            print(f"\n{BOLD}Final Session Stats:{RESET}")
            for k, v in stats.items():
                print(f"   {k:<22}: {v}")

    # ── Live chart mode ──────────────────────────────────────────────────────
    def run_live_chart(self, pair: str = "EURUSD", interval: str = "1m",
                       candles: int = 150, refresh_sec: int = 60,
                       save_path: Optional[str] = None):
        print(f"{BOLD}{GREEN}📈 Live chart — {pair} [{interval}] — refresh every {refresh_sec}s")
        print(f"   Close the chart window or press Ctrl+C to stop.{RESET}\n")
        fig = None
        ax = None
        try:
            while True:
                result = self.run_once(pair, interval, candles, verbose=True, include_frame=True)
                df = result.pop("_chart_df")
                fig, ax = ChartRenderer.render(
                    df,
                    result,
                    save_path=save_path,
                    show=True,
                    fig=fig,
                    ax=ax,
                    pause_seconds=refresh_sec,
                )
                try:
                    import matplotlib.pyplot as plt
                    if fig is not None and not plt.fignum_exists(fig.number):
                        break
                except Exception:
                    pass
        except KeyboardInterrupt:
            print(f"\n{YELLOW}Live chart stopped.{RESET}")

    # ── Backtest ──────────────────────────────────────────────────────────────
    def backtest(self, pair: str = "EURUSD", interval: str = "1m",
                 candles: int = 500, payout: float = 87.0) -> dict:
        print(f"\n{BOLD}🔬 Backtest: {pair} [{interval}] — {candles} candles...{RESET}")

        df_full = self.fetcher.fetch(pair, interval, candles, CONFIG["data_source"])
        df_full = df_full.iloc[:-1].copy()
        df_full = self.indicator.compute(df_full)

        results = []
        window  = 60

        for i in range(window, len(df_full) - 1):
            df_slice = df_full.iloc[:i + 1]
            pats     = self.detector.detect(df_slice)
            sig      = self.sig_gen.generate(df_slice, pats)
            ml_sig   = self.ml.predict(df_slice, pair, interval)

            # FIX: clamp ml_signal to known values before dict lookup to prevent KeyError
            raw_ml_signal = ml_sig.get("ml_signal", "WAIT")
            safe_ml_signal = raw_ml_signal if raw_ml_signal in _VALID_SIGNALS else "WAIT"

            votes: dict = {"UP": 0.0, "DOWN": 0.0, "WAIT": 0.0}
            votes[sig["signal"]] += 0.5 * sig["confidence"] / 100
            votes[safe_ml_signal] += 0.5 * ml_sig.get("ml_confidence", 50) / 100

            best_sig  = max(votes, key=votes.get)
            best_conf = int(votes[best_sig] * 100)

            if best_conf < CONFIG["min_confidence_to_trade"] or sig["adx"] < 20:
                continue

            curr_close = float(df_full.iloc[i]["close"])
            next_close = float(df_full.iloc[i + 1]["close"])
            actual     = "UP" if next_close > curr_close else "DOWN"
            won        = (best_sig == actual)

            results.append({
                "timestamp":  df_full.iloc[i]["timestamp"],
                "signal":     best_sig,
                "actual":     actual,
                "confidence": best_conf,
                "adx":        sig["adx"],
                "won":        won,
            })

        if not results:
            print("Not enough qualifying signals.")
            return {}

        wins     = sum(1 for r in results if r["won"])
        total    = len(results)
        win_rate = wins / total * 100
        profit   = sum((payout / 100 if r["won"] else -1) for r in results)

        print(f"\n{BOLD}Backtest Results:{RESET}")
        print(f"   Signals tested  : {total}")
        print(f"   Win rate        : {GREEN if win_rate > 55 else RED}{win_rate:.1f}%{RESET}")
        print(f"   Net profit      : {GREEN if profit > 0 else RED}{profit:+.2f} units{RESET}")
        print(f"   Avg confidence  : {np.mean([r['confidence'] for r in results]):.1f}%")
        print(f"   Avg ADX         : {np.mean([r['adx'] for r in results]):.1f}")

        return {
            "total":            total,
            "wins":             wins,
            "win_rate":         win_rate,
            "net_profit_units": round(profit, 2),
            "results":          results,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  13. CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def parse_interval_str(s: str) -> int:
    total = 0
    for val, unit in re.findall(r"(\d+)([smh])", s.lower()):
        m = {"s": 1, "m": 60, "h": 3600}
        total += int(val) * m[unit]
    if total == 0:
        try:
            return int(s)
        except ValueError:
            raise ValueError(f"Invalid interval: {s}. Use '2m', '120s', '1m30s'")
    return total


def main():
    parser = argparse.ArgumentParser(
        description="Quotex AI Trading Analyzer v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quotex_ai.py
  python quotex_ai.py --pair GBPUSD --interval 5m
  python quotex_ai.py --pair EURUSD --train
  python quotex_ai.py --train-all --asset-group forex --intervals 5m,15m --candles 2000
  python quotex_ai.py --train-all --symbols EURUSD,GBPUSD --intervals 5m,15m --candles 2000
  python quotex_ai.py --pair EURUSD --chart
  python quotex_ai.py --pair EURUSD --live-chart --refresh 60
  python quotex_ai.py --pair EURUSD --live --refresh 60
  python quotex_ai.py --pair EURUSD --backtest --candles 500
  python quotex_ai.py --pair EURUSD --every 2m
        """
    )
    parser.add_argument("--pair",     default="EURUSD",        help="Trading pair (default: EURUSD)")
    parser.add_argument("--interval", default="1m",            help="Timeframe: 1m 5m 15m 1h (default: 1m)")
    parser.add_argument("--candles",  default=100, type=int,   help="Candles to fetch (default: 100)")
    parser.add_argument("--live",     action="store_true",     help="Run in live loop mode")
    parser.add_argument("--live-chart", action="store_true",
                        help="Open a real-time candle chart that refreshes continuously")
    parser.add_argument("--refresh",  default=60,  type=int,   help="Live refresh seconds (default: 60)")
    parser.add_argument("--every",    default=None,            help="Run every N seconds (e.g. 2m, 120s)")
    parser.add_argument("--backtest", action="store_true",     help="Backtest on historical data")
    parser.add_argument("--train",    action="store_true",     help="Train ML model first")
    parser.add_argument("--train-all", action="store_true",
                        help="Train ML on all mapped symbols, or symbols from --symbols")
    parser.add_argument("--asset-group", default="all",
                        choices=["all", "forex", "crypto", "indices", "commodities", "markets"],
                        help="Symbol group to use when --train-all has no --symbols override")
    parser.add_argument("--model-path", default=CONFIG["ml_model_path"],
                        help="Where to save/load the trained XGBoost model")
    parser.add_argument("--symbols",  default=None,
                        help="Comma-separated symbols for --train-all (default: based on --asset-group)")
    parser.add_argument("--intervals", default=None,
                        help="Comma-separated intervals for --train-all (default: --interval)")
    parser.add_argument("--forward-bars", default=4, type=int,
                        help="Prediction horizon in candles for ML labels (default: 4)")
    parser.add_argument("--min-move-atr", default=0.12, type=float,
                        help="Ignore tiny training moves below this ATR fraction (default: 0.12)")
    parser.add_argument("--ml-threshold", default=0.56, type=float,
                        help="Reserved ML confidence threshold setting (default: 0.56)")
    parser.add_argument("--full", action="store_true",
                        help="Show full indicator/rule/ML details instead of compact prediction")
    parser.add_argument("--chart", action="store_true",
                        help="Open a candle graph with prediction and detected patterns")
    parser.add_argument("--chart-save", default=None,
                        help="Save the prediction chart to a PNG path")
    parser.add_argument("--chart-candles", default=120, type=int,
                        help="Candles to display on graph (default: 120)")
    parser.add_argument("--list-symbols", action="store_true",
                        help="Print mapped symbols and exit")
    parser.add_argument("--balance",  default=10000, type=float, help="Starting balance (default: 10000)")
    parser.add_argument("--source",   default="yahoo", choices=["yahoo", "binance"], help="Data source")
    parser.add_argument("--min-conf", default=65, type=int,    help="Min confidence to trade (default: 65)")

    args = parser.parse_args()

    CONFIG["default_balance"]         = args.balance
    CONFIG["data_source"]             = args.source
    CONFIG["min_confidence_to_trade"] = args.min_conf
    CONFIG["ml_model_path"]           = args.model_path
    CONFIG["ml_forward_bars"]         = max(1, args.forward_bars)
    CONFIG["ml_min_move_atr"]         = max(0.0, args.min_move_atr)
    CONFIG["ml_min_signal_prob"]      = min(0.99, max(0.50, args.ml_threshold))
    CONFIG["prediction_only"]         = not args.full
    CONFIG["chart_candles"]           = max(30, args.chart_candles)

    if args.list_symbols:
        for group_name, group_symbols in TRAINING_SYMBOL_GROUPS.items():
            print(f"{group_name:>11}: {', '.join(group_symbols)}")
        return

    analyzer = QuotexAnalyzer()

    if args.train_all:
        symbols = resolve_training_symbols(parse_csv_list(args.symbols), args.asset_group)
        intervals = [i.lower() for i in parse_csv_list(args.intervals)] or [args.interval]
        training_candles = max(args.candles, 2000)
        analyzer.train_ml_all(
            symbols,
            intervals,
            training_candles,
            CONFIG["ml_forward_bars"],
            CONFIG["ml_min_move_atr"],
        )
        print(f"\n{BOLD}Now run without --train-all to use the trained multi-symbol model.{RESET}")

    elif args.train:
        training_candles = max(args.candles, 2000)
        analyzer.train_ml(
            args.pair,
            args.interval,
            training_candles,
            CONFIG["ml_forward_bars"],
            CONFIG["ml_min_move_atr"],
        )
        print(f"\n{BOLD}Now run without --train to use the trained model.{RESET}")

    elif args.backtest:
        analyzer.backtest(args.pair, args.interval, max(args.candles, 2000))

    elif args.live_chart:
        analyzer.run_live_chart(
            args.pair,
            args.interval,
            args.candles,
            args.refresh,
            args.chart_save,
        )

    elif args.every:
        secs = parse_interval_str(args.every)
        print(f"{BOLD}{GREEN}⏰ Running every {args.every} ({secs}s){RESET}\n")
        analyzer.run_live(args.pair, args.interval, args.candles, secs)

    elif args.live:
        analyzer.run_live(args.pair, args.interval, args.candles, args.refresh)

    else:
        result = analyzer.run_once(
            args.pair,
            args.interval,
            args.candles,
            verbose=True,
            include_frame=bool(args.chart or args.chart_save),
        )
        if args.chart or args.chart_save:
            df = result.pop("_chart_df")
            ChartRenderer.render(
                df,
                result,
                save_path=args.chart_save,
                show=args.chart,
            )


if __name__ == "__main__":
    main()

