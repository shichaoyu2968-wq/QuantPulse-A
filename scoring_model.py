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
        "key": "volume_flow",
        "name": "量能与资金流",
        "default_weight": 35.0,
        "theory": "Leippold, Wang & Zhou (2022, JFE) + Liu, Stambaugh & Yuan (2019, JFE CH-4 PMO) + Lee & Swaminathan (2000, JF)：A 股流动性/量能结构预测力居首，重视温和放量吸筹、缩量回调抛压枯竭与 OBV/MFI 超卖修复，规避天量过热",
    },
    {
        "key": "risk_quality",
        "name": "风险收益质量",
        "default_weight": 20.0,
        "theory": "Sharpe (1966) 风险调整收益 + 回撤韧性与 95% VaR 尾部抗压能力，避免以单一涨跌替代质量评估",
    },
    {
        "key": "timeseries_vol",
        "name": "时间序列与波动率",
        "default_weight": 20.0,
        "theory": "Ang et al. (2006, JF) 低波动率异象 + GARCH(1,1) 波动收敛 + Peters (1994) Hurst 均值回归识别（超跌低 Hurst 具修复弹性）",
    },
    {
        "key": "anomaly_signal",
        "name": "量价异动信号",
        "default_weight": 15.0,
        "theory": "复用 scanner 异动规则并结合 Llorente et al. (2002, RFS) 量价动态关系：放量突破/金叉/地量企稳加分，仅对放量恐慌破位严厉扣分",
    },
    {
        "key": "trend_breakout",
        "name": "价格结构与反转",
        "default_weight": 10.0,
        "theory": "Jegadeesh (1990) & Liu et al. (2019) A 股短期反转效应（量 > 价）：奖励温和健康趋势与深跌通道下沿修复性价比，对短期暴涨追高适度衰减",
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
# Factor 1 (10%): Price Structure & Reversal — A-Share Non-Monotonic Price Signal
# ---------------------------------------------------------------------------

def _score_trend_breakout(df: pd.DataFrame) -> dict[str, Any]:
    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    n = len(df)
    last_close = float(close.iloc[-1])

    # 1A) Non-monotonic A-share return profile:
    #     - Mild healthy 20D trend (+2% ~ +15%) scores well
    #     - Overheated short-term spikes (> +22%) decay to avoid chasing tops
    #     - Oversold pullbacks (-8% ~ -25%) receive mean-reversion credit (Jegadeesh 1990 / LSY 2019)
    ret_20d = (
        float(last_close / close.iloc[-21] - 1.0)
        if n >= 21 and close.iloc[-21] > 0
        else float(last_close / close.iloc[0] - 1.0)
    )
    ret_60d = float(last_close / close.iloc[-61] - 1.0) if n >= 61 and close.iloc[-61] > 0 else ret_20d

    if ret_20d >= 0.0:
        # Reward gentle gains up to +12%, then gradually temper chasing risk
        r20_score = _clip_score(62.0 + 22.0 * math.tanh(ret_20d / 0.08) - max(0.0, ret_20d - 0.18) * 110.0)
    elif ret_20d >= -0.22:
        # Moderate pullback / oversold zone carries contrarian rebound potential in A-shares
        oversold_rebound = 14.0 * math.sin(min(abs(ret_20d) / 0.22, 1.0) * math.pi)
        r20_score = _clip_score(52.0 + oversold_rebound)
    else:
        # Deep structural crash (> -22% in 20D): cautious, but still floors above panic zero
        r20_score = _clip_score(48.0 - (abs(ret_20d) - 0.22) * 75.0)

    # 60D medium horizon: balanced healthy trend + oversold mean-reversion guard
    if ret_60d >= 0.0:
        r60_score = _clip_score(58.0 + 24.0 * math.tanh(ret_60d / 0.18) - max(0.0, ret_60d - 0.40) * 45.0)
    else:
        r60_score = _clip_score(55.0 - max(0.0, abs(ret_60d) - 0.15) * 45.0)

    mom_rev_score = _clip_score(0.55 * r20_score + 0.45 * r60_score)

    # 1B) MA deviation & structural balance (reward healthy alignment without extreme overextension)
    ma5 = float(df["ma5"].iloc[-1]) if pd.notna(df["ma5"].iloc[-1]) else last_close
    ma20 = float(df["ma20"].iloc[-1]) if pd.notna(df["ma20"].iloc[-1]) else last_close
    ma60 = float(df["ma60"].iloc[-1]) if pd.notna(df["ma60"].iloc[-1]) else ma20

    bias_20 = (last_close / ma20 - 1.0) if ma20 > 0 else 0.0
    if -0.10 <= bias_20 <= 0.06:
        # Near MA20 or mild pullback below MA20 = strong entry/reversion zone
        ma_score = _clip_score(72.0 - abs(bias_20 + 0.01) * 140.0)
    elif bias_20 > 0.06:
        # Extended far above MA20 -> mean-reversion pullback risk
        ma_score = _clip_score(62.0 - (bias_20 - 0.06) * 160.0)
    else:
        # Deeply oversold below MA20 (-10% ~ -20%) retains contrarian bounce floor
        ma_score = _clip_score(58.0 - max(0.0, abs(bias_20) - 0.14) * 110.0)

    if ma20 > ma60:
        ma_score = _clip_score(ma_score + 8.0)

    # 1C) 20-day channel position: middle/lower value zones beat chasing top-edge spikes
    win = min(20, n)
    hi_20 = float(high.iloc[-win:].max())
    lo_20 = float(low.iloc[-win:].min())
    channel_pos = (last_close - lo_20) / (hi_20 - lo_20) if hi_20 > lo_20 else 0.5
    channel_pos = float(np.clip(channel_pos, 0.0, 1.0))
    # Peak comfort around 0.30-0.65 (lower-mid support to steady climb); slightly temper >0.92 overbought
    channel_score = _clip_score(78.0 - abs(channel_pos - 0.45) * 48.0)

    score = _clip_score(0.45 * mom_rev_score + 0.35 * ma_score + 0.20 * channel_score)

    if ret_20d > 0.20:
        pos_desc = "短期涨幅偏高需防追高回吐"
    elif ret_20d < -0.08 and bias_20 < -0.03:
        pos_desc = "处于超跌回调区具备均值回归修复弹性"
    elif ma5 > ma20 > ma60:
        pos_desc = "中期均线稳健多头"
    else:
        pos_desc = "价格结构处于均衡震荡区"

    reason = f"20日 {ret_20d * 100:+.1f}% / 60日 {ret_60d * 100:+.1f}%，MA20 乖离 {bias_20 * 100:+.1f}%，{pos_desc}"

    return {
        "score": round(score, 2),
        "metrics": {
            "20日涨跌": f"{ret_20d * 100:+.2f}%",
            "60日涨跌": f"{ret_60d * 100:+.2f}%",
            "MA20乖离": f"{bias_20 * 100:+.1f}%",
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

    # 2A) Money Flow Index (MFI-14) with contrarian oversold-rebound & overbought tempering
    #     - MFI < 28 indicates selling exhaustion (oversold rebound opportunity in A-shares)
    #     - MFI 45-78 indicates healthy institutional accumulation
    #     - MFI > 82 signals overheated crowding -> temper score
    if mfi < 28.0:
        mfi_score = _clip_score(68.0 + (28.0 - mfi) * 0.65)
    elif mfi <= 78.0:
        mfi_score = _clip_score(52.0 + ((mfi - 28.0) / 50.0) * 34.0)
    else:
        mfi_score = _clip_score(86.0 - (mfi - 78.0) * 1.45)

    # 2B) OBV accumulation + volume-price divergence bonus
    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()
    obv_win = min(20, max(5, n - 1))
    vol_ma20_series = volume.rolling(window=obv_win, min_periods=5).mean()
    avg_vol = float(vol_ma20_series.iloc[-1]) if pd.notna(vol_ma20_series.iloc[-1]) else float(volume.mean())
    obv_delta = float(obv.iloc[-1] - obv.iloc[-obv_win])
    obv_slope_norm = obv_delta / (obv_win * avg_vol) if avg_vol > 0 else 0.0
    obv_score = _tanh_score(obv_slope_norm, scale=0.28)

    # 2C) PMO Abnormal Volume Structure (Liu-Stambaugh-Yuan CH-4 & Lee-Swaminathan MLC)
    #     Compare 20D avg volume vs 120D avg volume: low/moderate abnormal turnover beats speculative churn
    long_win = min(120, n)
    vol_ma_long = float(volume.iloc[-long_win:].mean()) if long_win > 0 else avg_vol
    abn_vol_ratio = (avg_vol / vol_ma_long) if vol_ma_long > 0 else 1.0
    if 0.65 <= abn_vol_ratio <= 1.35:
        pmo_vol_score = _clip_score(84.0 - abs(abn_vol_ratio - 0.95) * 30.0)
    elif abn_vol_ratio < 0.65:
        # Shrunken-volume consolidation / selling exhaustion (地量企稳)
        pmo_vol_score = _clip_score(78.0 - (0.65 - abn_vol_ratio) * 35.0)
    else:
        # Overheated speculative turnover spike (>1.35x long-term volume) penalized per LSY PMO
        pmo_vol_score = _clip_score(72.0 - (abn_vol_ratio - 1.35) * 32.0)

    # 2D) Llorente et al. (2002) Volume-Conditioned Direction (量 > 价):
    #     - Gentle high-volume up = accumulation (+)
    #     - Low-volume pullback (vr < 0.85 on down days) = non-informational selling exhaustion (+)
    #     - High-volume panic dump (vr > 1.4 on down days) = informed distribution (-)
    recent_k = min(5, n)
    vol_ratio_series = (volume / vol_ma20_series.replace(0, np.nan)).fillna(1.0).clip(0.2, 3.5)
    vp_signals: list[float] = []
    for i in range(n - recent_k, n):
        vr = float(vol_ratio_series.iloc[i])
        pc = float(pct_chg.iloc[i])
        if pc > 0.15:
            # Healthy volume up (capped to avoid chasing blow-off spikes)
            vp_signals.append(min(vr, 2.0) * min(pc / 2.5, 1.4))
        elif pc < -0.15:
            if vr < 0.85:
                # Shrunken-volume pullback: low selling pressure -> slight positive reversal credit
                vp_signals.append(0.35 * (0.85 - vr))
            else:
                # Heavy-volume decline -> negative signal scaled by excess volume
                vp_signals.append(-(vr - 0.75) * min(abs(pc) / 2.5, 1.6))
        else:
            vp_signals.append(0.15 if vr < 0.9 else 0.0)

    avg_vp_sig = float(np.mean(vp_signals)) if vp_signals else 0.0
    latest_vol_ratio = float(vol_ratio_series.iloc[-1])
    vp_score = _tanh_score(avg_vp_sig, scale=1.1, center=54.0, span=40.0)

    # Volume structure (PMO + Llorente VP) dominates over price-linked MFI/OBV
    ohlcv_score = _clip_score(0.35 * pmo_vol_score + 0.30 * vp_score + 0.20 * obv_score + 0.15 * mfi_score)

    # Optional blend with live AkShare individual fund flow when Eastmoney is responsive
    main_inflow_5d, flow_src = _fetch_individual_fund_flow_optional(code)
    if math.isfinite(main_inflow_5d):
        flow_api_score = _tanh_score(main_inflow_5d, scale=6.0)
        score = _clip_score(0.75 * ohlcv_score + 0.25 * flow_api_score)
        source_note = flow_src
        flow_extra = f"，5日主力净流入均值 {main_inflow_5d:+.1f}%"
    else:
        score = ohlcv_score
        source_note = "量能结构代理 (PMO异常量比+OBV+MFI)"
        flow_extra = ""

    if abn_vol_ratio > 1.6:
        vp_desc = "近期换手/量能偏热需防筹码派发"
    elif avg_vp_sig > 0.30:
        vp_desc = "近期呈温和放量吸筹或缩量止跌特征"
    elif avg_vp_sig < -0.35:
        vp_desc = "近期出现放量抛压"
    else:
        vp_desc = "量能结构整体温和均衡"

    reason = (
        f"异常量比(20/120日)={abn_vol_ratio:.2f}x，最新量比 {latest_vol_ratio:.2f}x，"
        f"MFI(14)={mfi:.1f}，OBV 斜率 {obv_slope_norm:+.2f}，{vp_desc}{flow_extra}"
    )

    metrics = {
        "异常量比(20/120日)": f"{abn_vol_ratio:.2f}x",
        "最新量比": f"{latest_vol_ratio:.2f}x",
        "MFI(14)": f"{mfi:.1f}",
        "OBV斜率": f"{obv_slope_norm:+.2f}",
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

    # 4B) Regime-aware Hurst score (Peters 1994):
    #     - Hurst > 0.50 (persistent): supports healthy uptrend, cautious on persistent plunge
    #     - Hurst < 0.50 (mean-reverting): oversold pullback -> positive rebound expectation,
    #       overextended rally -> pullback caution (breaks naive "down means stay down" bias!)
    if math.isfinite(hurst_val):
        trend_dir = math.tanh(ret_20d / 0.08)
        hurst_signal = (hurst_val - 0.50) * 2.0 * trend_dir
        hurst_score = _tanh_score(hurst_signal, scale=0.26, center=54.0, span=34.0)
    else:
        hurst_score = 52.0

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
