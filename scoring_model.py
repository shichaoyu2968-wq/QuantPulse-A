"""Five-factor quantitative equity scoring model (0-100 bullish/bearish rating)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import math
from typing import Any, Sequence

import akshare as ak
import numpy as np
import pandas as pd
import streamlit as st

import data_loader
from data_loader import (
    _attach_streamlit_ctx,
    fetch_stock_daily,
    get_current_streamlit_ctx,
    normalize_a_share_code,
    to_market_prefixed_symbol,
)
from scanner import (
    MacdGoldenCrossRule,
    VolatilityBreakoutRule,
    VolumeBreakoutRule,
    evaluate_stock_events,
)
from technical import add_technical_indicators, calculate_risk_metrics

FACTOR_SPECS: list[dict[str, Any]] = [
    {
        "key": "trend_breakout",
        "name": "趋势与突破",
        "default_weight": 25.0,
        "theory": "Jegadeesh & Titman (1993) 价格动量效应 + 均线多头排列与 20 日通道突破",
    },
    {
        "key": "volume_flow",
        "name": "量价与资金流",
        "default_weight": 25.0,
        "theory": "MFI 资金流量指标 + OBV 能量潮斜率 + Llorente et al. (2002) 量价方向配合（可选融合主力资金流）",
    },
    {
        "key": "anomaly_signal",
        "name": "异动信号",
        "default_weight": 20.0,
        "theory": "复用 scanner 异动规则：近 5 日正向突破/MACD 金叉加分，放量长阴/破位死叉扣分",
    },
    {
        "key": "timeseries_vol",
        "name": "时间序列与波动率",
        "default_weight": 15.0,
        "theory": "Ang et al. (2006) 低波动率异象 + Peters (1994) Hurst 趋势持续性与 GARCH(1,1) 预测波动率",
    },
    {
        "key": "risk_quality",
        "name": "风险收益质量",
        "default_weight": 15.0,
        "theory": "Sharpe (1966) 风险调整超额收益 + 最大回撤控制与 95% VaR 尾部抗压能力",
    },
]

DEFAULT_FACTOR_WEIGHTS: dict[str, float] = {
    spec["key"]: float(spec["default_weight"]) for spec in FACTOR_SPECS
}
FACTOR_NAME_MAP: dict[str, str] = {spec["key"]: str(spec["name"]) for spec in FACTOR_SPECS}


def _clip_score(val: float) -> float:
    if not math.isfinite(val):
        return 50.0
    return float(np.clip(val, 0.0, 100.0))


def _tanh_score(x: float, scale: float, center: float = 50.0, span: float = 50.0) -> float:
    if not math.isfinite(x) or scale <= 0:
        return center
    return _clip_score(center + span * math.tanh(x / scale))


def normalize_factor_weights(raw_weights: dict[str, float] | None = None) -> dict[str, float]:
    """Normalize arbitrary non-negative user slider weights so they strictly sum to 1.0."""
    if not raw_weights:
        total_def = sum(DEFAULT_FACTOR_WEIGHTS.values())
        return {k: v / total_def for k, v in DEFAULT_FACTOR_WEIGHTS.items()}

    cleaned = {
        spec["key"]: max(0.0, float(raw_weights.get(spec["key"], spec["default_weight"])))
        for spec in FACTOR_SPECS
    }
    total = sum(cleaned.values())
    if total <= 1e-9:
        total_def = sum(DEFAULT_FACTOR_WEIGHTS.values())
        return {k: v / total_def for k, v in DEFAULT_FACTOR_WEIGHTS.items()}
    return {k: v / total for k, v in cleaned.items()}


def classify_total_score(score: float) -> dict[str, str]:
    """Map 0-100 composite score to Chinese bullish/bearish rating and display tone."""
    if not math.isfinite(score):
        return {"rating": "中性观望", "tone": "neutral", "color": "#94A3B8"}
    if score >= 80.0:
        return {"rating": "强烈看涨", "tone": "strong_bull", "color": "#EF4444"}
    if score >= 65.0:
        return {"rating": "偏多看涨", "tone": "bull", "color": "#F59E0B"}
    if score >= 45.0:
        return {"rating": "中性观望", "tone": "neutral", "color": "#38BDF8"}
    if score >= 30.0:
        return {"rating": "偏空谨慎", "tone": "bear", "color": "#34D399"}
    return {"rating": "明显看跌", "tone": "strong_bear", "color": "#10B981"}


# ---------------------------------------------------------------------------
# Factor 1: Trend & Breakout (25%) — Jegadeesh & Titman (1993) + MA / 20D High
# ---------------------------------------------------------------------------

def _score_trend_breakout(df: pd.DataFrame) -> dict[str, Any]:
    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    n = len(df)
    last_close = float(close.iloc[-1])

    # 1A) Multi-horizon momentum (20D & 60D)
    ret_20d = float(last_close / close.iloc[-21] - 1.0) if n >= 21 and close.iloc[-21] > 0 else float(last_close / close.iloc[0] - 1.0)
    ret_60d = float(last_close / close.iloc[-61] - 1.0) if n >= 61 and close.iloc[-61] > 0 else ret_20d
    mom_score = 0.60 * _tanh_score(ret_20d, scale=0.12) + 0.40 * _tanh_score(ret_60d, scale=0.22)

    # 1B) MA5 / MA20 / MA60 bullish alignment & MA20 slope
    ma5 = float(df["ma5"].iloc[-1]) if pd.notna(df["ma5"].iloc[-1]) else last_close
    ma20 = float(df["ma20"].iloc[-1]) if pd.notna(df["ma20"].iloc[-1]) else last_close
    ma60 = float(df["ma60"].iloc[-1]) if pd.notna(df["ma60"].iloc[-1]) else ma20

    align_pts = 0.0
    if last_close > ma5:
        align_pts += 22.0
    if last_close > ma20:
        align_pts += 24.0
    if ma5 > ma20:
        align_pts += 22.0
    if ma20 > ma60:
        align_pts += 22.0

    if n >= 26 and pd.notna(df["ma20"].iloc[-6]) and float(df["ma20"].iloc[-6]) > 0:
        ma20_slope = float(ma20 / float(df["ma20"].iloc[-6]) - 1.0)
    else:
        ma20_slope = 0.0
    slope_bonus = 10.0 * math.tanh(ma20_slope / 0.025)
    ma_score = _clip_score(align_pts + slope_bonus)

    # 1C) 20-day Donchian channel position & active breakout bonus
    win = min(20, n)
    hi_20 = float(high.iloc[-win:].max())
    lo_20 = float(low.iloc[-win:].min())
    prev_hi_20 = float(high.iloc[-win - 1 : -1].max()) if n > win else hi_20
    channel_pos = (last_close - lo_20) / (hi_20 - lo_20) if hi_20 > lo_20 else 0.5
    channel_pos = float(np.clip(channel_pos, 0.0, 1.0))
    breakout_bonus = 10.0 if last_close >= prev_hi_20 else 0.0
    channel_score = _clip_score(channel_pos * 90.0 + breakout_bonus)

    score = _clip_score(0.40 * mom_score + 0.35 * ma_score + 0.25 * channel_score)

    if ma5 > ma20 > ma60 and last_close > ma5:
        ma_desc = "均线呈多头排列"
    elif ma5 < ma20 < ma60 and last_close < ma5:
        ma_desc = "均线呈空头压制"
    else:
        ma_desc = "均线处于震荡交织"

    breakout_desc = "突破前20日高点" if last_close >= prev_hi_20 else f"位于20日区间 {channel_pos * 100:.0f}% 分位"
    reason = f"20日动量 {ret_20d * 100:+.1f}% / 60日 {ret_60d * 100:+.1f}%，{ma_desc}，{breakout_desc}"

    return {
        "score": round(score, 2),
        "metrics": {
            "20日涨幅": f"{ret_20d * 100:+.2f}%",
            "60日涨幅": f"{ret_60d * 100:+.2f}%",
            "20日通道分位": f"{channel_pos * 100:.1f}%",
        },
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Factor 2: Volume & Capital Flow (25%) — MFI + OBV Slope + Volume-Return Dir
# ---------------------------------------------------------------------------

def _fetch_individual_fund_flow_optional(code: str) -> tuple[float, str]:
    """Best-effort 5-day main net inflow ratio (%) via AkShare; returns (nan, '') on failure."""
    if not data_loader._is_em_available():
        return float("nan"), ""

    prefixed = to_market_prefixed_symbol(code)
    market = prefixed[:2]
    ak_cfg = None
    old_timeout = None
    try:
        from akshare.utils.context import config as ak_cfg  # type: ignore

        old_timeout = ak_cfg.timeout
        ak_cfg.timeout = 3
    except Exception:
        ak_cfg = None

    try:
        ff_df = None
        if hasattr(ak, "stock_fund_flow_individual_hist_em"):
            ff_df = ak.stock_fund_flow_individual_hist_em(symbol=code, market=market)
        elif hasattr(ak, "stock_individual_fund_flow"):
            ff_df = ak.stock_individual_fund_flow(stock=code, market=market)

        if ff_df is not None and not ff_df.empty:
            pct_col = next((c for c in ff_df.columns if "主力净流入" in str(c) and "占比" in str(c)), None)
            if pct_col is not None:
                recent_vals = pd.to_numeric(ff_df[pct_col].tail(5), errors="coerce").dropna()
                if not recent_vals.empty:
                    return float(recent_vals.mean()), "AkShare 主力资金流 + MFI/OBV"
    except Exception:
        data_loader._mark_em_cooldown()
    finally:
        if ak_cfg is not None and old_timeout is not None:
            ak_cfg.timeout = old_timeout

    return float("nan"), ""


def _score_volume_flow(df: pd.DataFrame, code: str) -> dict[str, Any]:
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    volume = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    pct_chg = (
        pd.to_numeric(df["pct_chg"], errors="coerce")
        if "pct_chg" in df.columns
        else close.pct_change() * 100.0
    ).fillna(0.0)
    n = len(df)

    # 2A) Money Flow Index (MFI-14)
    tp = (high + low + close) / 3.0
    raw_mf = tp * volume
    tp_diff = tp.diff()
    pos_mf = raw_mf.where(tp_diff > 0, 0.0)
    neg_mf = raw_mf.where(tp_diff < 0, 0.0)
    mfi_win = min(14, max(5, n - 1))
    pos_sum = float(pos_mf.iloc[-mfi_win:].sum())
    neg_sum = float(neg_mf.iloc[-mfi_win:].sum())
    if pos_sum + neg_sum <= 1e-9:
        mfi = 50.0
    elif neg_sum <= 1e-9:
        mfi = 100.0
    else:
        mfr = pos_sum / neg_sum
        mfi = 100.0 - 100.0 / (1.0 + mfr)

    # Mildly temper extreme overbought MFI > 85 while rewarding 55-82 accumulation
    if mfi <= 82.0:
        mfi_score = _clip_score(10.0 + (mfi / 82.0) * 82.0)
    else:
        mfi_score = _clip_score(92.0 - (mfi - 82.0) * 0.7)

    # 2B) OBV 20-day normalized slope
    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()
    obv_win = min(20, max(5, n - 1))
    vol_ma20_series = volume.rolling(window=obv_win, min_periods=5).mean()
    avg_vol = float(vol_ma20_series.iloc[-1]) if pd.notna(vol_ma20_series.iloc[-1]) else float(volume.mean())
    obv_delta = float(obv.iloc[-1] - obv.iloc[-obv_win])
    obv_slope_norm = obv_delta / (obv_win * avg_vol) if avg_vol > 0 else 0.0
    obv_score = _tanh_score(obv_slope_norm, scale=0.25)

    # 2C) Recent 5-day volume-price directional impulse (放量上涨加分、放量下跌扣分)
    recent_k = min(5, n)
    vol_ratio_series = (volume / vol_ma20_series.replace(0, np.nan)).fillna(1.0).clip(0.2, 3.5)
    signed_impulses: list[float] = []
    for i in range(n - recent_k, n):
        vr = float(vol_ratio_series.iloc[i])
        pc = float(pct_chg.iloc[i])
        mag = min(abs(pc) / 2.0, 2.2)
        signed_impulses.append(math.copysign(vr * mag, pc) if abs(pc) > 1e-6 else 0.0)
    avg_impulse = float(np.mean(signed_impulses)) if signed_impulses else 0.0
    latest_vol_ratio = float(vol_ratio_series.iloc[-1])
    vp_score = _tanh_score(avg_impulse, scale=1.25)

    ohlcv_score = _clip_score(0.35 * mfi_score + 0.35 * obv_score + 0.30 * vp_score)

    # Optional blend with live AkShare individual fund flow when Eastmoney is responsive
    main_inflow_5d, flow_src = _fetch_individual_fund_flow_optional(code)
    if math.isfinite(main_inflow_5d):
        flow_api_score = _tanh_score(main_inflow_5d, scale=6.0)
        score = _clip_score(0.75 * ohlcv_score + 0.25 * flow_api_score)
        source_note = flow_src
        flow_extra = f"，5日主力净流入均值 {main_inflow_5d:+.1f}%"
    else:
        score = ohlcv_score
        source_note = "日线量价代理 (MFI+OBV)"
        flow_extra = ""

    if avg_impulse > 0.35:
        vp_desc = "近期呈放量上涨配合"
    elif avg_impulse < -0.35:
        vp_desc = "近期出现放量下跌抛压"
    else:
        vp_desc = "近期量价配合中性"

    reason = (
        f"MFI(14)={mfi:.1f}，OBV 20日斜率 {obv_slope_norm:+.2f}，"
        f"最新量比 {latest_vol_ratio:.2f}x，{vp_desc}{flow_extra}"
    )

    metrics = {
        "MFI(14)": f"{mfi:.1f}",
        "OBV斜率": f"{obv_slope_norm:+.2f}",
        "最新量比": f"{latest_vol_ratio:.2f}x",
        "资金流口径": source_note,
    }
    if math.isfinite(main_inflow_5d):
        metrics["5日主力占比"] = f"{main_inflow_5d:+.2f}%"

    return {
        "score": round(score, 2),
        "metrics": metrics,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Factor 3: Anomaly Signals (20%) — Reusing scanner.py Rules
# ---------------------------------------------------------------------------

def _score_anomaly_signal(df: pd.DataFrame, code: str) -> dict[str, Any]:
    rules = [
        VolumeBreakoutRule(lookback_window=20, volume_ratio_threshold=1.5),
        MacdGoldenCrossRule(fast_span=12, slow_span=26, signal_span=9),
        VolatilityBreakoutRule(vol_window=20, std_multiplier=2.0),
    ]
    events_df = evaluate_stock_events(df=df, rules=rules, symbol=code, stock_name=code)
    recent_events = events_df.loc[events_df["days_ago"] <= 4] if not events_df.empty else events_df

    score = 50.0
    notes: list[str] = []

    volume = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    vol_ma20 = volume.shift(1).rolling(window=20, min_periods=5).mean()
    close = pd.to_numeric(df["close"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    n = len(df)

    # Evaluate triggers from scanner.py rules in the last 5 trading days
    for row in recent_events.itertuples(index=False):
        decay = max(0.45, 1.0 - 0.12 * int(row.days_ago))
        rid = str(row.rule_id)
        pct = float(row.trigger_pct_chg) if pd.notna(row.trigger_pct_chg) else 0.0
        pos = (n - 1) - int(row.days_ago)
        vr = (
            float(volume.iloc[pos] / vol_ma20.iloc[pos])
            if 0 <= pos < n and pd.notna(vol_ma20.iloc[pos]) and float(vol_ma20.iloc[pos]) > 0
            else 1.0
        )

        if rid == "volume_breakout":
            delta = 26.0 * decay
            score += delta
            notes.append(f"放量突破20日新高(+{delta:.0f})")
        elif rid == "macd_golden_cross":
            delta = 20.0 * decay
            score += delta
            notes.append(f"MACD金叉(+{delta:.0f})")
        elif rid == "volatility_spike":
            if pct >= 0:
                delta = 12.0 * decay
                score += delta
                notes.append(f"正向波动突破(+{delta:.0f})")
            else:
                # Heavy penalty for high-volume long bearish candle (放量长阴)
                penalty = (28.0 if vr >= 1.3 else 20.0) * decay
                score -= penalty
                tag = "放量长阴异动" if vr >= 1.3 else "负向波动异常"
                notes.append(f"{tag}(-{penalty:.0f})")

    # Symmetric bearish structural checks in last 5 trading days: MACD death cross & 20D low breakdown
    if {"macd_dif", "macd_dea"}.issubset(df.columns) and n >= 28:
        dif = df["macd_dif"]
        dea = df["macd_dea"]
        death_cross = (dif.shift(1) >= dea.shift(1)) & (dif < dea)
        recent_dc = np.flatnonzero(death_cross.iloc[-5:].to_numpy(dtype=bool))
        if len(recent_dc) > 0:
            days_ago = 4 - int(recent_dc[-1])
            decay = max(0.45, 1.0 - 0.12 * days_ago)
            penalty = 16.0 * decay
            score -= penalty
            notes.append(f"MACD死叉(-{penalty:.0f})")

    if n >= 22:
        prev_low_20 = low.shift(1).rolling(window=20, min_periods=20).min()
        breakdown = (close < prev_low_20) & (vol_ma20 > 0) & (volume >= vol_ma20 * 1.3)
        recent_bd = np.flatnonzero(breakdown.iloc[-5:].fillna(False).to_numpy(dtype=bool))
        if len(recent_bd) > 0:
            days_ago = 4 - int(recent_bd[-1])
            decay = max(0.45, 1.0 - 0.12 * days_ago)
            penalty = 22.0 * decay
            score -= penalty
            notes.append(f"放量跌破20日新低(-{penalty:.0f})")

    # Subtle continuous MACD histogram momentum tilt when close to neutral
    if "macd_hist" in df.columns and n >= 4:
        h_now = float(df["macd_hist"].iloc[-1]) if pd.notna(df["macd_hist"].iloc[-1]) else 0.0
        h_prev = float(df["macd_hist"].iloc[-4]) if pd.notna(df["macd_hist"].iloc[-4]) else 0.0
        price_scale = max(float(close.iloc[-1]) * 0.015, 1e-4)
        score += 6.0 * math.tanh((h_now - h_prev) / price_scale)

    score = _clip_score(score)
    reason = "近5日触发：" + "、".join(notes) if notes else "近5个交易日未触发极端异动，信号面整体平稳"

    return {
        "score": round(score, 2),
        "metrics": {
            "近5日异动数": f"{len(notes)} 项",
            "触发明细": " / ".join(notes[:2]) if notes else "无离散异动",
        },
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Factor 4: Time-Series & Volatility (15%) — Hurst + GARCH(1,1) (Ang et al. 2006)
# ---------------------------------------------------------------------------

def _score_timeseries_vol(df: pd.DataFrame) -> dict[str, Any]:
    # Lazy import heavy econometrics libraries (statsmodels, arch, scipy) only when needed
    from timeseries import analyze_time_series

    ts = analyze_time_series(df, forecast_horizon=5, garch_dist="normal")
    hurst_val = float(ts["hurst"]["hurst"])
    hurst_regime = str(ts["hurst"]["regime"])
    garch = ts["garch"]
    dist = ts["dist"]

    close = pd.to_numeric(df["close"], errors="coerce")
    ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1.0) if len(close) >= 21 and close.iloc[-21] > 0 else 0.0

    # 4A) GARCH(1,1) predicted volatility level + convergence (Low-Volatility Anomaly)
    if garch.get("converged"):
        fc_df = garch["forecast_df"]
        fc_ann_vol = float(fc_df["vol_ann_pct"].mean())  # in %
        fc_daily_vol = float(fc_df["vol_daily_pct"].mean())
        curr_daily_vol = float(garch["hist_daily_vol_pct"].iloc[-1])
        vol_converging = fc_daily_vol <= curr_daily_vol
        # Low/moderate annualized vol (~12%-28%) rewarded; >50% penalized sharply
        vol_level_score = _clip_score(96.0 - max(0.0, fc_ann_vol - 14.0) * 1.65)
        conv_adj = 6.0 if vol_converging else -5.0
        vol_score = _clip_score(vol_level_score + conv_adj)
        vol_desc = f"GARCH 预测年化波动 {fc_ann_vol:.1f}%（{'收敛' if vol_converging else '抬升'}）"
    else:
        realized_ann = float(dist["std"] * math.sqrt(252) * 100.0)
        fc_ann_vol = realized_ann
        vol_score = _clip_score(94.0 - max(0.0, realized_ann - 14.0) * 1.65)
        vol_desc = f"实现年化波动 {realized_ann:.1f}%"

    # 4B) Directional Hurst persistence (bullish when persistent uptrend; bearish when persistent downtrend)
    if math.isfinite(hurst_val):
        trend_dir = math.tanh(ret_20d / 0.06)
        hurst_signal = (hurst_val - 0.50) * 2.0 * trend_dir
        hurst_score = _tanh_score(hurst_signal, scale=0.22, center=52.0, span=42.0)
    else:
        hurst_score = 50.0

    # 4C) Tail risk penalty from Skewness & Excess Kurtosis
    skew = float(dist["skewness"])
    kurt = float(dist["excess_kurtosis"])
    tail_score = _clip_score(55.0 + 18.0 * math.tanh(skew / 1.0) - max(0.0, kurt - 3.0) * 4.0)

    score = _clip_score(0.50 * vol_score + 0.30 * hurst_score + 0.20 * tail_score)
    hurst_txt = f"Hurst={hurst_val:.2f}（{hurst_regime}）" if math.isfinite(hurst_val) else "Hurst=--"
    reason = f"{vol_desc}，{hurst_txt}，偏度 {skew:+.2f} / 超额峰度 {kurt:+.2f}"

    return {
        "score": round(score, 2),
        "metrics": {
            "Hurst指数": f"{hurst_val:.3f}" if math.isfinite(hurst_val) else "--",
            "预测年化波动": f"{fc_ann_vol:.1f}%",
            "偏度/超额峰度": f"{skew:+.2f} / {kurt:+.2f}",
        },
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Factor 5: Risk-Return Quality (15%) — Reusing technical.py Sharpe & MDD
# ---------------------------------------------------------------------------

def _score_risk_quality(df: pd.DataFrame) -> dict[str, Any]:
    metrics = calculate_risk_metrics(df)
    sharpe = float(metrics["sharpe_ratio"])
    mdd = float(metrics["max_drawdown"])  # <= 0
    var95 = float(metrics["var_95"])      # <= 0

    sharpe_score = _tanh_score(sharpe, scale=1.4)
    mdd_score = _clip_score(100.0 - abs(mdd) * 185.0)
    var_score = _clip_score(100.0 - abs(var95) * 1650.0)

    score = _clip_score(0.55 * sharpe_score + 0.30 * mdd_score + 0.15 * var_score)
    reason = (
        f"夏普比率 {sharpe:.2f}，近1年最大回撤 {mdd * 100:.1f}%，"
        f"单日 95% VaR {var95 * 100:.2f}%"
    )

    return {
        "score": round(score, 2),
        "metrics": {
            "夏普比率": f"{sharpe:.2f}" if math.isfinite(sharpe) else "--",
            "最大回撤": f"{mdd * 100:.2f}%",
            "95% VaR": f"{var95 * 100:.2f}%",
        },
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Daily In-Memory Cached Factor Profile + Fast Re-Weighting Aggregator
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def _compute_daily_factor_profile_cached(code: str, trade_day_key: str) -> dict[str, Any]:
    """Compute and cache all 5 raw factor scores for one stock for the current day."""
    _ = trade_day_key  # Part of Streamlit cache key to enforce daily refresh
    raw_df = fetch_stock_daily(symbol=code, days=365, adjust="qfq")
    ind_df = add_technical_indicators(raw_df)
    base_metrics = calculate_risk_metrics(ind_df)

    factors = {
        "trend_breakout": _score_trend_breakout(ind_df),
        "volume_flow": _score_volume_flow(ind_df, code),
        "anomaly_signal": _score_anomaly_signal(ind_df, code),
        "timeseries_vol": _score_timeseries_vol(ind_df),
        "risk_quality": _score_risk_quality(ind_df),
    }

    return {
        "code": code,
        "trade_day_key": trade_day_key,
        "latest_date": pd.Timestamp(ind_df["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "latest_close": float(base_metrics["latest_close"]),
        "latest_pct_chg": float(base_metrics["latest_pct_chg"]),
        "data_source": str(raw_df.attrs.get("source", "AkShare 在线行情")),
        "factors": factors,
    }


def aggregate_multifactor_score(
    profile: dict[str, Any],
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Combine cached 5-factor profile with normalized user weights into final 0-100 score."""
    norm_w = normalize_factor_weights(weights)
    factors: dict[str, dict[str, Any]] = profile["factors"]

    total_score = 0.0
    factor_scores: dict[str, float] = {}
    weighted_contrib: dict[str, float] = {}

    for spec in FACTOR_SPECS:
        k = spec["key"]
        s = float(factors[k]["score"])
        w = norm_w[k]
        factor_scores[k] = round(s, 2)
        weighted_contrib[k] = round(s * w, 2)
        total_score += s * w

    total_score = round(_clip_score(total_score), 2)
    rating_info = classify_total_score(total_score)

    # Identify top bullish driver & weakest drag factor for concise rationale
    ranked_keys = sorted(factor_scores.keys(), key=lambda k: factor_scores[k], reverse=True)
    top_key = ranked_keys[0]
    second_key = ranked_keys[1]
    weak_key = ranked_keys[-1]

    top_driver = f"{FACTOR_NAME_MAP[top_key]}({factor_scores[top_key]:.0f})"
    if factor_scores[second_key] >= 65.0:
        core_driver_short = f"{top_driver} · {FACTOR_NAME_MAP[second_key]}({factor_scores[second_key]:.0f})"
    elif factor_scores[weak_key] <= 40.0:
        core_driver_short = f"优势:{top_driver} / 拖累:{FACTOR_NAME_MAP[weak_key]}({factor_scores[weak_key]:.0f})"
    else:
        core_driver_short = f"主导:{top_driver} · 最弱:{FACTOR_NAME_MAP[weak_key]}({factor_scores[weak_key]:.0f})"

    summary_cn = (
        f"综合多因子得分 {total_score:.1f} 分，评级「{rating_info['rating']}」。"
        f"最强支撑来自「{FACTOR_NAME_MAP[top_key]}」（{factor_scores[top_key]:.1f} 分：{factors[top_key]['reason']}）；"
        f"相对短板为「{FACTOR_NAME_MAP[weak_key]}」（{factor_scores[weak_key]:.1f} 分：{factors[weak_key]['reason']}）。"
    )

    return {
        "code": profile["code"],
        "latest_date": profile["latest_date"],
        "latest_close": profile["latest_close"],
        "latest_pct_chg": profile["latest_pct_chg"],
        "data_source": profile["data_source"],
        "total_score": total_score,
        "rating": rating_info["rating"],
        "rating_tone": rating_info["tone"],
        "rating_color": rating_info["color"],
        "weights": norm_w,
        "factor_scores": factor_scores,
        "weighted_contrib": weighted_contrib,
        "factors": factors,
        "top_driver_key": top_key,
        "weak_factor_key": weak_key,
        "core_driver_short": core_driver_short,
        "summary_cn": summary_cn,
    }


def evaluate_stock_multifactor(
    symbol: str,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Public entrypoint: evaluate any 6-digit A-share stock with daily 1-hour memory cache."""
    code = normalize_a_share_code(symbol)
    today_key = datetime.date.today().isoformat()
    profile = _compute_daily_factor_profile_cached(code=code, trade_day_key=today_key)
    return aggregate_multifactor_score(profile=profile, weights=weights)


def evaluate_stocks_multifactor_concurrent(
    symbols: Sequence[str],
    weights: dict[str, float] | None = None,
    max_workers: int = 5,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Evaluate multiple stocks in parallel via ThreadPoolExecutor (daily cached per stock)."""
    codes = data_loader._clean_code_list(symbols)
    if not codes:
        return [], []

    ctx = get_current_streamlit_ctx()

    def _worker(stock_code: str) -> tuple[str, dict[str, Any] | None]:
        _attach_streamlit_ctx(ctx)
        try:
            return stock_code, evaluate_stock_multifactor(stock_code, weights=weights)
        except Exception:
            return stock_code, None

    results_by_code: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    worker_cnt = min(max(1, int(max_workers)), len(codes))

    with ThreadPoolExecutor(max_workers=worker_cnt) as executor:
        futures = [executor.submit(_worker, c) for c in codes]
        for fut in as_completed(futures):
            c_code, res = fut.result()
            if res is not None:
                results_by_code[c_code] = res
            else:
                failed.append(c_code)

    ordered = [results_by_code[c] for c in codes if c in results_by_code]
    return ordered, failed


def clear_scoring_cache() -> None:
    """Clear daily multi-factor scoring cache on manual refresh."""
    _compute_daily_factor_profile_cached.clear()
