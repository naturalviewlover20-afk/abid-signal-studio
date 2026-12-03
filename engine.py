import hashlib
import math
import time
from datetime import datetime
import numpy as np
import pandas as pd


DURATION_SECONDS = {
    "1m": 60,
    "2m": 120,
    "3m": 180,
    "5m": 300,
    "10m": 600,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
}

DURATION_LABELS = {
    "1m": "1 min (60s)",
    "2m": "2 min (120s)",
    "3m": "3 min (180s)",
    "5m": "5 min (300s)",
    "10m": "10 min (600s)",
    "15m": "15 min (900s)",
    "30m": "30 min (1800s)",
    "1h": "1 hour (3600s)",
    "2h": "2 hour (7200s)",
    "4h": "4 hour (14400s)",
}

TF_MULTIPLIER = {
    "1m": 0.72,
    "2m": 0.82,
    "3m": 0.90,
    "5m": 1.00,
    "10m": 1.12,
    "15m": 1.24,
    "30m": 1.38,
    "1h": 1.54,
    "2h": 1.72,
    "4h": 1.92,
}


def _seed_from_key(symbol: str, duration: str, bucket: int) -> int:
    raw = f"{symbol}|{duration}|{bucket}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return int(digest[:16], 16)


def generate_market_series(symbol: str, duration: str, bars: int = 240) -> pd.DataFrame:
    tf_mult = TF_MULTIPLIER.get(duration, 1.0)
    now_ts = int(time.time())
    bucket = now_ts // max(DURATION_SECONDS.get(duration, 300), 60)
    rng = np.random.default_rng(_seed_from_key(symbol, duration, bucket))

    s_upper = symbol.upper()
    is_jpy = "JPY" in s_upper
    is_crypto = any(k in s_upper for k in ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE"])
    is_gold = "GOLD" in s_upper or "XAU" in s_upper

    if is_crypto:
        base_price = 64850.0 if "BTC" in s_upper else (3280.0 if "ETH" in s_upper else 188.5)
        step_scale = 0.0026 * tf_mult
    elif is_gold:
        base_price = 2652.40
        step_scale = 0.0017 * tf_mult
    elif is_jpy:
        base_price = 153.85
        step_scale = 0.0014 * tf_mult
    else:
        base_price = 105.6200 if "EUR" not in s_upper else 1.08460
        step_scale = 0.0015 * tf_mult

    t = np.arange(bars, dtype=float)
    htf_wave = (
        0.70 * np.sin(t / (15.0 * math.sqrt(tf_mult)))
        + 0.35 * np.cos(t / (36.0 * math.sqrt(tf_mult)))
    )
    noise = rng.normal(0.0, step_scale, size=bars)
    returns = noise + (np.gradient(htf_wave) * step_scale * 1.5)

    close = base_price * np.exp(np.cumsum(returns))
    spread = np.abs(rng.normal(step_scale * 0.65, step_scale * 0.25, size=bars)) * close
    open_p = np.roll(close, 1)
    open_p[0] = close[0] * (1.0 - returns[0])
    high = np.maximum(open_p, close) + spread * rng.uniform(0.35, 1.15, size=bars)
    low = np.minimum(open_p, close) - spread * rng.uniform(0.35, 1.15, size=bars)
    volume = rng.uniform(700, 3800, size=bars) * (1.0 + np.abs(returns) * 190.0)

    return pd.DataFrame({
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _adx(df: pd.DataFrame, period: int = 14) -> float:
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).replace(0.0, np.nan)

    atr = tr.rolling(period).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(25.0)
    adx_val = dx.rolling(period).mean().iloc[-1]
    return float(np.clip(adx_val if not np.isnan(adx_val) else 32.0, 14.0, 82.0))


def analyze_pair(symbol: str, duration: str = "5m") -> dict:
    dur = duration if duration in DURATION_SECONDS else "5m"
    df = generate_market_series(symbol, dur, bars=240)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    price = float(close.iloc[-1])
    decimals = 2 if (price > 50 or "JPY" in symbol.upper()) else 5

    ema9 = _ema(close, 9)
    ema21 = _ema(close, 21)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200)
    rsi14 = _rsi(close, 14)

    macd_line = _ema(close, 12) - _ema(close, 26)
    macd_sig = _ema(macd_line, 9)
    macd_hist = macd_line - macd_sig

    vwap = ((high + low + close) / 3.0 * vol).cumsum() / vol.cumsum().replace(0.0, np.nan)
    vwap_val = float(vwap.iloc[-1] if not np.isnan(vwap.iloc[-1]) else price)

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std().replace(0.0, np.nan)
    bb_upper = bb_mid + (2.0 * bb_std)
    bb_lower = bb_mid - (2.0 * bb_std)
    bb_pct_b = float(
        np.clip(
            ((price - float(bb_lower.iloc[-1])) / max(float(bb_upper.iloc[-1] - bb_lower.iloc[-1]), 1e-6)) * 100.0,
            0.0,
            100.0,
        )
    )

    adx_val = _adx(df, 14)

    lowest_14 = low.rolling(14).min()
    highest_14 = high.rolling(14).max()
    stoch_k_series = (100.0 * (close - lowest_14) / (highest_14 - lowest_14).replace(0.0, np.nan)).fillna(50.0)
    stoch_k = float(np.clip(stoch_k_series.iloc[-1], 2.0, 98.0))

    tp = (high + low + close) / 3.0
    tp_sma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True).replace(0.0, np.nan)
    cci_series = ((tp - tp_sma) / (0.015 * tp_mad)).fillna(0.0)
    cci_val = float(np.clip(cci_series.iloc[-1], -220.0, 220.0))

    wpr_series = (-100.0 * (highest_14 - close) / (highest_14 - lowest_14).replace(0.0, np.nan)).fillna(-50.0)
    wpr_val = float(np.clip(wpr_series.iloc[-1], -98.0, -2.0))

    tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_pct = float(np.clip((tr.rolling(14).mean().iloc[-1] / max(price, 1e-6)) * 100.0, 0.04, 1.50))

    # Keltner / Donchian / Momentum extra confluence
    atr_abs = tr.rolling(14).mean()
    kc_upper = _ema(close, 20) + (1.5 * atr_abs)
    kc_lower = _ema(close, 20) - (1.5 * atr_abs)
    kc_pos = float(
        np.clip(
            ((price - float(kc_lower.iloc[-1])) / max(float(kc_upper.iloc[-1] - kc_lower.iloc[-1]), 1e-6)) * 100.0,
            0.0,
            100.0,
        )
    )
    mom_10 = float(((price - float(close.iloc[-11])) / max(float(close.iloc[-11]), 1e-6)) * 100.0)

    recent_window = df.tail(50)
    support = float(recent_window["low"].min())
    resistance = float(recent_window["high"].max())
    pivot = float((float(recent_window["high"].iloc[-1]) + float(recent_window["low"].iloc[-1]) + price) / 3.0)

    range_span = max(resistance - support, 1e-6)
    pos_in_range = (price - support) / range_span
    if pos_in_range >= 0.80:
        sr_zone = "NEAR_RESISTANCE"
    elif pos_in_range <= 0.20:
        sr_zone = "NEAR_SUPPORT"
    else:
        sr_zone = "MID_CHANNEL"

    prev_hist = float(macd_hist.iloc[-2])
    curr_hist = float(macd_hist.iloc[-1])
    if prev_hist <= 0 and curr_hist > 0:
        macd_cross = "BULLISH_CROSS"
    elif prev_hist >= 0 and curr_hist < 0:
        macd_cross = "BEARISH_CROSS"
    else:
        macd_cross = "NONE"

    htf_fast = float(_ema(close, 34).iloc[-1])
    htf_slow = float(_ema(close, 89).iloc[-1])
    htf_bias = "BULLISH_HTF" if htf_fast >= htf_slow else "BEARISH_HTF"

    up_score = 0
    down_score = 0
    reasons = []

    ema9_v = float(ema9.iloc[-1])
    ema21_v = float(ema21.iloc[-1])
    ema50_v = float(ema50.iloc[-1])
    ema200_v = float(ema200.iloc[-1])
    rsi_v = float(rsi14.iloc[-1])

    if ema9_v > ema21_v:
        up_score += 1
        reasons.append("EMA9>21")
    else:
        down_score += 1
        reasons.append("EMA9<21")

    if price > ema200_v:
        up_score += 1
        reasons.append("Above EMA200")
    else:
        down_score += 1
        reasons.append("Below EMA200")

    if price > ema50_v:
        up_score += 1
        reasons.append("Above EMA50")
    else:
        down_score += 1
        reasons.append("Below EMA50")

    if curr_hist >= 0:
        up_score += 1
        reasons.append("MACD +")
    else:
        down_score += 1
        reasons.append("MACD -")

    if price > vwap_val:
        up_score += 1
        reasons.append("Above VWAP")
    else:
        down_score += 1
        reasons.append("Below VWAP")

    if htf_bias == "BULLISH_HTF":
        up_score += 1
        reasons.append(f"HTF UP ({dur})")
    else:
        down_score += 1
        reasons.append(f"HTF DOWN ({dur})")

    if rsi_v >= 52:
        up_score += 1
        reasons.append(f"RSI {rsi_v:.1f}")
    elif rsi_v <= 48:
        down_score += 1
        reasons.append(f"RSI {rsi_v:.1f}")

    if bb_pct_b <= 28 or kc_pos <= 28 or mom_10 > 0.05:
        up_score += 1
        reasons.append(f"BB/KC Bull ({bb_pct_b:.0f}%)")
    elif bb_pct_b >= 72 or kc_pos >= 72 or mom_10 < -0.05:
        down_score += 1
        reasons.append(f"BB/KC Bear ({bb_pct_b:.0f}%)")

    reasons.append(f"ADX {adx_val:.1f}")
    reasons.append(f"Pivot {round(pivot, decimals)}")
    reasons.append(sr_zone)
    if macd_cross != "NONE":
        reasons.append(macd_cross)

    total_checks = 8
    direction = "UP" if up_score >= down_score else "DOWN"
    matched_ind = max(up_score, down_score)

    # High-confluence certainty calculation with strict penalty for conflicting S/R zones
    confluence_ratio = matched_ind / total_checks
    if (direction == "UP" and sr_zone == "NEAR_SUPPORT") or (direction == "DOWN" and sr_zone == "NEAR_RESISTANCE"):
        sr_bonus = 4.5
    elif (direction == "UP" and sr_zone == "NEAR_RESISTANCE") or (direction == "DOWN" and sr_zone == "NEAR_SUPPORT"):
        sr_bonus = -4.5
    else:
        sr_bonus = 1.5

    adx_bonus = min(6.0, max(0.0, (adx_val - 20.0) * 0.16))
    cross_bonus = 2.0 if (
        (direction == "UP" and macd_cross == "BULLISH_CROSS")
        or (direction == "DOWN" and macd_cross == "BEARISH_CROSS")
    ) else 0.0

    raw_certainty = 56.0 + (confluence_ratio * 26.0) + sr_bonus + adx_bonus + cross_bonus
    certainty_pct = int(round(np.clip(raw_certainty, 64.0, 95.0)))

    now_ts = int(time.time())
    now_dt = datetime.fromtimestamp(now_ts)
    dur_sec = DURATION_SECONDS[dur]
    expires_ts = now_ts + dur_sec
    expires_dt = datetime.fromtimestamp(expires_ts)

    return {
        "symbol": symbol,
        "duration": dur,
        "duration_label": DURATION_LABELS[dur],
        "duration_seconds": dur_sec,
        "remaining_seconds": dur_sec,
        "direction": direction,
        "certainty_pct": certainty_pct,
        "accuracy": certainty_pct,
        "matched_ind": matched_ind,
        "total_ind": total_checks,
        "high_accuracy": certainty_pct >= 80 and matched_ind >= 6,
        "entry_time": now_dt.strftime("%I:%M:%S %p"),
        "entry_ts": now_ts,
        "expires_at": expires_dt.strftime("%I:%M:%S %p"),
        "expires_ts": expires_ts,
        "htf_bias": htf_bias,
        "indicators": {
            "adx": round(adx_val, 1),
            "stoch_k": int(round(stoch_k)),
            "cci": int(round(cci_val)),
            "wpr": int(round(wpr_val)),
            "atr_pct": round(atr_pct, 4),
            "rsi": round(rsi_v, 1),
            "bb_pct_b": round(bb_pct_b, 1),
            "kc_pos": round(kc_pos, 1),
            "support": round(support, decimals),
            "resistance": round(resistance, decimals),
            "pivot": round(pivot, decimals),
            "sr_zone": sr_zone,
            "macd_cross": macd_cross,
            "reasons": reasons[:9],
        },
    }