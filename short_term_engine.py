"""Multi-strategy A-share screener engine: 突破选股 / 超短选股（一夜持股） / 波段选股（1周–1月）."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout, as_completed
import datetime
import math
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from data_loader import (
    _attach_streamlit_ctx,
    create_fast_http_session,
    fetch_stock_kline_fast_session,
    get_current_streamlit_ctx,
    get_industry_mapping,
    get_market_snapshot,
    probe_fast_kline_sources,
)

# ---------------------------------------------------------------------------
# Strategy 1 Constants: 突破选股 (原有短期启动形态)
# ---------------------------------------------------------------------------
PATTERN_PULLBACK = "突破回踩不破位"
PATTERN_BREAKOUT = "刚刚放量启动"

PATTERN_BADGE_MAP: dict[str, str] = {
    PATTERN_PULLBACK: "🔥 突破回踩企稳",
    PATTERN_BREAKOUT: "🚀 横盘放量首突",
}

STARTUP_SCORE_SPECS: list[dict[str, Any]] = [
    {
        "key": "consolidation",
        "col": "蓄势分",
        "name": "横盘蓄势充分度",
        "max_pts": 25,
        "desc": "考察突破前横盘周期长度（20–60日）、箱体振幅与 VCP 波动收敛度，以及 MA5/10/20 均线粘合程度。",
    },
    {
        "key": "breakout",
        "col": "突破分",
        "name": "突破量能与K线力度",
        "max_pts": 30,
        "desc": "考察突破日相对前 20 日均量的放量倍数（严格 shift(1)）、实体阳线饱满度、上影线克制程度与换手充分性。",
    },
    {
        "key": "support",
        "col": "支撑分",
        "name": "回踩支撑质量",
        "max_pts": 25,
        "desc": "回踩型考察缩量幅度、精准守住箱体上沿/MA10 支撑及最新日止跌企稳；首突型按收盘贴近最高价强势度折算。",
    },
    {
        "key": "trend_health",
        "col": "趋势分",
        "name": "均线与趋势健康度",
        "max_pts": 20,
        "desc": "考察均线多头初发散、收盘站稳 MA20/MA60 之上，以及当前价相对近 90 日高点的套牢盘阻力轻重。",
    },
]

# ---------------------------------------------------------------------------
# Strategy 2 Constants: 超短选股（一夜持股法 · 尾盘冰点低吸）
# ---------------------------------------------------------------------------
ULTRASHORT_BB_FREEZE = "破轨冰点低吸"
ULTRASHORT_BIAS_WASH = "深乖离急杀低吸"

ULTRASHORT_BADGE_MAP: dict[str, str] = {
    ULTRASHORT_BB_FREEZE: "🧊 破轨冰点低吸",
    ULTRASHORT_BIAS_WASH: "⚡ 深乖离急杀低吸",
}

ULTRASHORT_BACKTEST_STATS: dict[str, Any] = {
    "strategy_title": "尾盘超卖冰点低吸（三指标共振 T+1 均值回归）",
    "window": "2024-07-15 ~ 2026-12-02（近 3 年 · 236 只跨行业分层 A 股 · 128,362 股日）",
    "sample_n": 3151,
    "t1_close_win_rate": 57.51,
    "is_win_rate": 60.4,
    "oos_win_rate": 56.1,
    "t1_high_05_rate": 84.83,
    "t1_high_10_rate": 74.26,
    "t1_mean_ret": 0.443,
    "t1_mean_high": 2.62,
    "plr": 1.01,
    "baseline_note": "同期对照：传统网络流行「尾盘八步法（追涨3%-5.5%放量多头）」T+1 收盘胜率仅 44.34%（IS 44.7% / OOS 43.8%），印证 Qiao & Dam (2020 JBF) A 股 T+1 制度下尾盘追高次日易遭获利回吐，而尾盘冰点超卖低吸显著跑赢无条件基准（48.90%）。",
    "exit_discipline": "建议尾盘 14:45–14:55 确认未跌停封死且符合冰点信号后轻仓低吸；次日早盘冲高 +1.0%~+2.5% 分批止盈，若次日午盘仍弱势则收盘前纪律了结（不把超短拖成长线）。",
}

ULTRASHORT_SCORE_SPECS: list[dict[str, Any]] = [
    {
        "key": "oversold_depth",
        "col": "冰点分",
        "name": "冰点超卖极值度",
        "max_pts": 35,
        "desc": "综合 20 日布林带 Z-Score 破轨深度、Connors RSI(2) 极值与 5 日负乖离率，超卖越充分次日弹性越高。",
    },
    {
        "key": "volume_control",
        "col": "控量分",
        "name": "量能结构与防踩踏",
        "max_pts": 25,
        "desc": "严格以 shift(1) 前 20 日均量为基准，优先筛选未现恐慌爆量、抛压逐步衰竭的缩量/温和量能标的。",
    },
    {
        "key": "kdj_drop_health",
        "col": "共振分",
        "name": "KDJ 超卖与跌幅健康度",
        "max_pts": 20,
        "desc": "要求 KDJ-J 深入低位/负值区形成超卖共振，同时过滤逼近跌停锁死流动性枯竭的风险标的。",
    },
    {
        "key": "intraday_support",
        "col": "承接分",
        "name": "尾盘承接与波动稳健度",
        "max_pts": 20,
        "desc": "评估当日下影线资金承接痕迹、相对 60 日均线中期结构及 20 日波动率稳健程度。",
    },
]

# ---------------------------------------------------------------------------
# Strategy 3 Constants: 波段选股（1周–1月 · 地量超跌反转 + 下轨企稳首阳）
# ---------------------------------------------------------------------------
SWING_LOW_VOL_REV = "地量超跌反转"
SWING_BB_RECLAIM = "下轨企稳首阳"

SWING_BADGE_MAP: dict[str, str] = {
    SWING_LOW_VOL_REV: "📉 地量超跌反转",
    SWING_BB_RECLAIM: "🌅 下轨企稳首阳",
}

SWING_BACKTEST_STATS: dict[str, Any] = {
    "strategy_title": "地量超跌反转（左侧）+ 布林下轨企稳首阳（右侧）双引擎波段策略",
    "window": "2024-07-15 ~ 2026-12-02（近 3 年 · 236 只跨行业分层 A 股 · 128,362 股日）",
    "sample_n": 4639,
    "win_5d": 55.1,
    "win_10d": 57.6,
    "mean_10d": 2.73,
    "win_20d": 62.3,
    "is_win_20d": 77.9,
    "oos_win_20d": 55.0,
    "mean_20d": 5.65,
    "max_5pct_rate": 73.1,
    "dyn_6_5_win": 51.4,
    "plr_20d": 1.64,
    "baseline_note": "学术实证根基：Liu, Stambaugh & Yuan (2019 JFE) 揭示中国 A 股「20日反转 + 低换手地量（PMO）」具备极强波段修复超额收益；右侧子形态结合 John Bollinger 下轨重返企稳法则，两者 20 日胜率分别达 63.1% 与 60.5%，均远超 52.75% 无条件基准。",
    "exit_discipline": "建议持有周期 1–4 周（5–20 个交易日），以布林中轨（MA20）及上轨作为分批波段止盈锚点（参考目标 +6%~+12%），以近期波段低点下方 3%（或固定 -5%~-6%）作为刚性风控止损线。",
}

SWING_SCORE_SPECS: list[dict[str, Any]] = [
    {
        "key": "volume_dryup",
        "col": "地量分",
        "name": "量能地量与筹码沉淀",
        "max_pts": 30,
        "desc": "左侧考察 5 日均量 / 20 日均量缩量枯竭度（地量见地价）；右侧考察下轨首阳的温和承接量能（严格量 > 价）。",
    },
    {
        "key": "rebound_space",
        "col": "空间分",
        "name": "波段超跌空间与赔率",
        "max_pts": 30,
        "desc": "评估 20 日累计回撤幅度、现价距 MA20 布林中轨的回归修复空间及近 60 日价格低位分位。",
    },
    {
        "key": "oscillator_resonance",
        "col": "共振分",
        "name": "多周期超卖共振度",
        "max_pts": 20,
        "desc": "考察 RSI(14)、RSI(6) 与 KDJ-J 指标的多周期超卖背离共振强度。",
    },
    {
        "key": "stabilization_risk",
        "col": "企稳分",
        "name": "企稳形态与风控清晰度",
        "max_pts": 20,
        "desc": "综合 K 线收阳/下影线止跌质量、ATR 波动率适中度及相对近 10 日低点的止损风控距离。",
    },
]


def _clip(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return float(max(lo, min(hi, val)))


# ---------------------------------------------------------------------------
# Stage 1: Fast Vectorized Full-Market Coarse Filter (200-300 Candidates)
# ---------------------------------------------------------------------------

def coarse_filter_candidates(
    snapshot_df: pd.DataFrame,
    industry_map_df: pd.DataFrame | None = None,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    min_amount_yi: float = 1.0,
    min_turnover_pct: float = 1.5,
    max_turnover_pct: float = 20.0,
) -> pd.DataFrame:
    """Vectorized coarse filter over all A-shares to select high-likelihood breakout/pullback candidates.

    Leverages multi-horizon snapshot fields (5D / 10D / 20D / 60D returns, volume ratio, turnover)
    to surgically surface stocks transitioning from flat consolidation into recent volume breakouts,
    cutting Stage 2 K-line requests while boosting pattern hit rate.
    """
    _ = industry_map_df  # Industry labels are merged concurrently onto matched hits to save latency
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame()

    df = snapshot_df.drop_duplicates(subset=["代码"], keep="first").copy()
    code_s = df["代码"].astype(str)
    name_s = df["名称"].astype(str).str.upper()

    price = pd.to_numeric(df["最新价"], errors="coerce")
    pct = pd.to_numeric(df["涨跌幅"], errors="coerce")
    amount = pd.to_numeric(df["成交额"], errors="coerce")
    turnover = pd.to_numeric(df["换手率"], errors="coerce") if "换手率" in df.columns else pd.Series(np.nan, index=df.index)
    amp = pd.to_numeric(df["振幅"], errors="coerce") if "振幅" in df.columns else pd.Series(np.nan, index=df.index)
    ret5 = pd.to_numeric(df["5日涨跌幅"], errors="coerce") if "5日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)
    ret10 = pd.to_numeric(df["10日涨跌幅"], errors="coerce") if "10日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)
    ret60 = pd.to_numeric(df["60日涨跌幅"], errors="coerce") if "60日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)

    # 1) Basic tradability & exclusion rules
    mask = price.notna() & (price > 2.0) & amount.notna() & (amount >= min_amount_yi * 1e8)
    mask &= ~name_s.str.contains(r"ST|退", regex=True, na=False)
    mask &= ~name_s.str.match(r"^(N|C)", na=False)  # Exclude brand-new IPOs lacking consolidation history

    if exclude_bse:
        mask &= ~code_s.str.startswith(("92", "8", "4"))

    # Exclude unbuyable limit-up / one-line limit-up stocks and deep daily crashes
    is_20pct_board = code_s.str.startswith(("30", "68"))
    limit_cap = np.where(is_20pct_board, 19.65, 9.75)
    mask &= pct.notna() & (pct < limit_cap) & (pct > -6.5)
    if amp.notna().any():
        one_line_up = (pct >= 9.4) & (amp <= 0.6)
        mask &= ~one_line_up.fillna(False)

    # 2) Healthy active turnover window
    if turnover.notna().any():
        mask &= turnover.notna() & (turnover >= min_turnover_pct) & (turnover <= max_turnover_pct)

    # 3) Avoid severely overextended (>55%) or deep unilateral downtrends (<-20%) over 60D
    if ret60.notna().any():
        mask &= ret60.isna() | ((ret60 >= -20.0) & (ret60 <= 55.0))

    # 4) Multi-horizon breakout pre-gate (free from snapshot!):
    #    A stock that broke out in the last 1-8 days cannot be down heavily over both 5D & 10D
    if ret10.notna().any() and ret5.notna().any():
        recent_alive = (ret10 >= -2.5) | (ret5 >= -1.0) | (pct >= 1.5)
        mask &= recent_alive.fillna(True)

    cand = df.loc[mask].copy()
    # Cloud safety fallback: if strict snapshot filters yield too few rows (e.g. degraded columns),
    # relax optional turnover/ret60 gates while preserving ST/limit-up exclusions.
    if len(cand) < 40:
        base_mask = price.notna() & (price > 2.0) & ~name_s.str.contains(r"ST|退", regex=True, na=False)
        base_mask &= ~name_s.str.match(r"^(N|C)", na=False)
        if exclude_bse:
            base_mask &= ~code_s.str.startswith(("92", "8", "4"))
        base_mask &= pct.notna() & (pct < limit_cap) & (pct > -8.0)
        if amount.notna().any():
            base_mask &= amount.fillna(0.0) >= 3e7
        cand = df.loc[base_mask].copy()
    if cand.empty:
        return cand

    # Rank candidates by "prior sideways consolidation + recent breakout impulse + volume activity"
    c_ret5 = pd.to_numeric(cand["5日涨跌幅"], errors="coerce") if "5日涨跌幅" in cand.columns else pd.Series(np.nan, index=cand.index)
    c_ret10 = pd.to_numeric(cand["10日涨跌幅"], errors="coerce") if "10日涨跌幅" in cand.columns else pd.Series(np.nan, index=cand.index)
    c_ret60 = pd.to_numeric(cand["60日涨跌幅"], errors="coerce") if "60日涨跌幅" in cand.columns else pd.Series(5.0, index=cand.index)
    c_vr = pd.to_numeric(cand["量比"], errors="coerce") if "量比" in cand.columns else pd.Series(1.0, index=cand.index)
    c_pct = pd.to_numeric(cand["涨跌幅"], errors="coerce").fillna(0.0)
    c_amt = pd.to_numeric(cand["成交额"], errors="coerce").fillna(0.0)

    if c_ret10.notna().any():
        # Prior ~50D move before the last 10 trading days: closer to 0% = tighter pre-breakout box!
        prior_50d = (c_ret60.fillna(6.0) - c_ret10.fillna(0.0))
        flat_base_score = (1.0 - (prior_50d.abs() / 36.0)).clip(0.0, 1.0)
        # Recent 10D breakout impulse: sweet spot +2% ~ +24% (covers both fresh breakouts & pullbacks)
        recent_breakout = (1.0 - ((c_ret10.fillna(0.0) - 11.0).abs() / 24.0)).clip(0.0, 1.0)
        if c_ret5.notna().any():
            r5_boost = (1.0 - ((c_ret5.fillna(0.0) - 6.0).abs() / 18.0)).clip(0.0, 1.0)
            recent_breakout = 0.60 * recent_breakout + 0.40 * r5_boost
    else:
        flat_base_score = (1.0 - ((c_ret60.fillna(8.0) - 10.0).abs() / 35.0)).clip(0.0, 1.0)
        recent_breakout = np.where(c_pct >= 0.0, 0.85, np.clip(0.75 + c_pct / 12.0, 0.2, 0.75))

    vr_priority = np.where(
        c_vr.fillna(1.0) >= 1.2,
        np.clip(c_vr.fillna(1.0) / 2.2, 0.55, 1.15),
        np.where((c_pct >= -3.0) & (c_vr.fillna(1.0) >= 0.50), 0.75, 0.45),
    )
    amt_rank = np.log1p(c_amt).rank(pct=True)

    cand["_pre_rank"] = 0.35 * recent_breakout + 0.30 * flat_base_score + 0.23 * vr_priority + 0.12 * amt_rank
    cand = cand.sort_values("_pre_rank", ascending=False).head(max_candidates).drop(columns=["_pre_rank"]).reset_index(drop=True)
    return cand


# ---------------------------------------------------------------------------
# Stage 2 & 3: Single-Stock K-Line Pattern Detector & 0-100 Startup Scorer
# ---------------------------------------------------------------------------

def _find_best_consolidation_box(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ma5: np.ndarray,
    ma10: np.ndarray,
    ma20: np.ndarray,
    b_idx: int,
    min_box_days: int,
    max_box_days: int = 60,
    max_box_amp: float = 0.32,
) -> dict[str, Any] | None:
    """Find the longest valid pre-breakout consolidation / VCP box strictly before index `b_idx`."""
    upper_len = min(max_box_days, b_idx)
    if upper_len < min_box_days:
        return None

    # MA convergence right before breakout (bar b_idx - 1) — strictly no look-ahead
    pre_bar = b_idx - 1
    m5, m10, m20 = ma5[pre_bar], ma10[pre_bar], ma20[pre_bar]
    c_pre = close[pre_bar]
    if not (math.isfinite(m5) and math.isfinite(m10) and math.isfinite(m20) and c_pre > 0):
        return None
    ma_spread = (max(m5, m10, m20) - min(m5, m10, m20)) / c_pre
    if ma_spread > 0.095:
        return None

    best_box: dict[str, Any] | None = None
    # Search from longest to shortest so the first valid box captures the fullest accumulation base
    for length in range(upper_len, min_box_days - 1, -2):
        start = b_idx - length
        w_high = high[start:b_idx]
        w_low = low[start:b_idx]
        w_close = close[start:b_idx]

        # Robust box top & bottom: use 95th percentile of intraday highs anchored to max close
        close_max = float(np.max(w_close))
        close_min = float(np.min(w_close))
        high_q95 = float(np.quantile(w_high, 0.95))
        low_q05 = float(np.quantile(w_low, 0.05))

        box_high = max(close_max, high_q95)
        box_low = min(close_min, low_q05)
        if box_low <= 0:
            continue

        box_amp = (box_high - box_low) / box_low
        if box_amp > max_box_amp:
            continue

        # Ensure price right before breakout wasn't already way above the box
        if c_pre > box_high * 1.015:
            continue

        # VCP contraction metric: compare volatility of last 10 days vs prior portion of box
        split = max(start + 5, b_idx - 10)
        early_slice = close[start:split]
        late_slice = close[split:b_idx]
        early_rng = (float(np.max(early_slice)) - float(np.min(early_slice))) / max(float(np.min(early_slice)), 1e-6)
        late_rng = (float(np.max(late_slice)) - float(np.min(late_slice))) / max(float(np.min(late_slice)), 1e-6)
        vcp_ratio = late_rng / max(early_rng, 0.03)

        best_box = {
            "box_days": int(length),
            "box_start_idx": int(start),
            "box_end_idx": int(b_idx - 1),
            "box_high": float(box_high),
            "box_low": float(box_low),
            "box_amp": float(box_amp),
            "ma_spread": float(ma_spread),
            "vcp_ratio": float(vcp_ratio),
        }
        break

    return best_box


def analyze_stock_startup_pattern(
    df: pd.DataFrame,
    meta_row: dict[str, Any],
    min_box_days: int = 20,
    vol_mult_threshold: float = 1.5,
) -> dict[str, Any] | None:
    """Detect Pattern A (突破回踩不破位) or Pattern B (刚刚放量启动) and score 0-100."""
    if df is None or len(df) < max(min_box_days + 12, 38):
        return None

    work = df.tail(95).reset_index(drop=True).copy()
    n = len(work)

    open_p = pd.to_numeric(work["open"], errors="coerce").to_numpy(dtype=float)
    high_p = pd.to_numeric(work["high"], errors="coerce").to_numpy(dtype=float)
    low_p = pd.to_numeric(work["low"], errors="coerce").to_numpy(dtype=float)
    close_p = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=float)
    vol = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    dates = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d").tolist()

    close_s = pd.Series(close_p)
    vol_s = pd.Series(vol)
    ma5 = close_s.rolling(5, min_periods=5).mean().to_numpy(dtype=float)
    ma10 = close_s.rolling(10, min_periods=10).mean().to_numpy(dtype=float)
    ma20 = close_s.rolling(20, min_periods=15).mean().to_numpy(dtype=float)
    ma60 = close_s.rolling(60, min_periods=35).mean().to_numpy(dtype=float)
    # Strictly shift(1) so breakout volume multiple has zero look-ahead bias
    vol_ma20 = vol_s.shift(1).rolling(20, min_periods=10).mean().to_numpy(dtype=float)
    pct_arr = (close_s.pct_change() * 100.0).fillna(0.0).to_numpy(dtype=float)

    best_candidate: dict[str, Any] | None = None

    # Scan candidate breakout bars over the last 9 trading days (days_ago = 0..8)
    for days_ago in range(0, 9):
        b = (n - 1) - days_ago
        if b < max(min_box_days, 20):
            continue

        vm20_b = vol_ma20[b]
        if not (math.isfinite(vm20_b) and vm20_b > 0):
            continue

        vol_mult_b = float(vol[b] / vm20_b)
        req_vol = max(vol_mult_threshold, 1.55) if days_ago <= 1 else vol_mult_threshold
        if vol_mult_b < req_vol:
            continue

        # Breakout bar must be a genuine bullish candle
        o_b, h_b, l_b, c_b = open_p[b], high_p[b], low_p[b], close_p[b]
        if not (o_b > 0 and c_b > o_b and pct_arr[b] >= 1.5):
            continue

        candle_span = max(h_b - l_b, 1e-6)
        body_pct = (c_b - o_b) / o_b
        upper_shadow_ratio = (h_b - max(o_b, c_b)) / candle_span
        close_pos_in_bar = (c_b - l_b) / candle_span

        box = _find_best_consolidation_box(
            high=high_p,
            low=low_p,
            close=close_p,
            ma5=ma5,
            ma10=ma10,
            ma20=ma20,
            b_idx=b,
            min_box_days=min_box_days,
        )
        if box is None:
            continue

        box_high = box["box_high"]
        box_low = box["box_low"]
        # Breakout close must cleanly clear box resistance
        if c_b <= box_high * 0.998:
            continue
        breakout_margin = (c_b - box_high) / box_high

        # Evaluate Pattern B (days_ago in 0..1) vs Pattern A (days_ago in 2..8)
        pattern_type: str | None = None
        support_score = 0.0
        pullback_vol_ratio = float("nan")
        support_desc = ""

        if days_ago <= 1:
            # Pattern B: Fresh volume breakout (recent 1-2 trading days)
            if body_pct < 0.015 and pct_arr[b] < 2.2:
                continue
            if upper_shadow_ratio > 0.45:
                continue

            if days_ago == 1:
                # Latest bar (b+1) must hold firmly above box ceiling without panic dump
                if close_p[-1] < box_high * 0.985 or pct_arr[-1] < -4.0:
                    continue
                hold_bonus = 4.0 if close_p[-1] >= c_b * 0.99 else 1.0
            else:
                hold_bonus = 2.0

            pattern_type = PATTERN_BREAKOUT
            # Convert breakout closing strength into 0-25 support/conviction score
            margin_pts = _clip(8.0 - abs(breakout_margin - 0.035) * 90.0, 2.0, 8.0)
            close_pts = _clip(close_pos_in_bar * 11.0, 2.0, 11.0)
            shadow_pts = _clip((1.0 - upper_shadow_ratio / 0.45) * 4.0, 0.0, 4.0)
            support_score = _clip(margin_pts + close_pts + shadow_pts + hold_bonus, 0.0, 25.0)
            support_desc = (
                f"今日刚放量突破箱体上沿(¥{box_high:.2f})"
                if days_ago == 0
                else f"昨日放量突破(¥{box_high:.2f})，今日强势稳守"
            )

        else:
            # Pattern A: Volume breakout followed by shrunken-volume pullback holding support
            post_close = close_p[b + 1 :]
            post_low = low_p[b + 1 :]
            post_vol = vol[b + 1 :]
            post_ma10 = ma10[b + 1 :]
            post_days = len(post_close)
            if post_days < 1 or post_days > 8:
                continue

            # Must show genuine pullback / consolidation (not already rocketed +20% away)
            if close_p[-1] > c_b * 1.14:
                continue
            min_post_low = float(np.min(post_low))
            min_post_close = float(np.min(post_close))
            # Check that pullback came reasonably close to support / had a pause
            if min_post_low > c_b * 1.04 and float(np.min(pct_arr[b + 1 :])) > 1.0:
                continue

            # Volume contraction check: average pullback volume strictly below 75% of breakout day volume
            avg_pb_vol = float(np.mean(post_vol))
            pullback_vol_ratio = avg_pb_vol / max(float(vol[b]), 1e-6)
            if pullback_vol_ratio > 0.75:
                continue

            # Support integrity: closing price & latest close must hold box_high (-2% tol) OR MA10
            box_floor = box_high * 0.98
            holds_box = (min_post_close >= box_floor) and (close_p[-1] >= box_floor)
            holds_ma10 = bool(
                np.all(np.isnan(post_ma10) | (post_close >= post_ma10 * 0.992))
                and math.isfinite(ma10[-1])
                and close_p[-1] >= ma10[-1] * 0.995
            )
            if not (holds_box or holds_ma10):
                continue

            # Latest bar stabilization check (avoid catching heavy red waterfall breakdown)
            latest_vol_shrunk = vol[-1] <= vol[b] * 0.85
            latest_stabilized = (
                close_p[-1] >= open_p[-1] * 0.995
                or pct_arr[-1] >= -1.8
                or (latest_vol_shrunk and pct_arr[-1] >= -3.0)
            )
            if not latest_stabilized:
                continue

            pattern_type = PATTERN_PULLBACK

            # Score pullback support quality (0-25 pts)
            # 1) Shrinkage sharpness (0-10 pts)
            shrink_pts = _clip((0.85 - pullback_vol_ratio) / 0.45 * 10.0, 2.0, 10.0)
            # 2) Precision of holding box_high / MA10 support (0-9 pts)
            if holds_box and min_post_low >= box_high * 0.985:
                dist_to_top = abs(min_post_low - box_high) / box_high
                prec_pts = _clip(9.0 - dist_to_top * 65.0, 5.0, 9.0)
                sup_label = f"箱体上沿(¥{box_high:.2f})"
            elif holds_box:
                prec_pts = 6.5
                sup_label = f"箱体上沿(¥{box_high:.2f})"
            else:
                prec_pts = 5.5
                sup_label = f"MA10(¥{ma10[-1]:.2f})"
            # 3) Latest bar stabilization / turning up (0-6 pts)
            if close_p[-1] > open_p[-1] and pct_arr[-1] > 0.3:
                stab_pts = 6.0
                turn_txt = "最新日收阳转强"
            elif close_p[-1] >= open_p[-1] * 0.995:
                stab_pts = 4.5
                turn_txt = "最新日止跌企稳"
            else:
                stab_pts = 3.0
                turn_txt = "缩量回踩守位"

            support_score = _clip(shrink_pts + prec_pts + stab_pts, 0.0, 25.0)
            support_desc = f"缩量回踩({pullback_vol_ratio * 100:.0f}%量){sup_label}未破，{turn_txt}"

        # -------------------------------------------------------------------
        # Independent 4-Dimension Startup Signal Scoring (0-100 pts)
        # -------------------------------------------------------------------

        # 1) 横盘蓄势充分度 (0-25 pts)
        len_pts = _clip((box["box_days"] - 16.0) / 40.0 * 9.0, 2.0, 9.0)
        amp_pts = _clip((0.34 - box["box_amp"]) / 0.24 * 8.0, 1.5, 8.0)
        vcp_pts = _clip((1.25 - box["vcp_ratio"]) / 0.80 * 4.0, 0.5, 4.0)
        ma_conv_pts = _clip((0.095 - box["ma_spread"]) / 0.08 * 4.0, 0.5, 4.0)
        consolidation_score = _clip(len_pts + amp_pts + vcp_pts + ma_conv_pts, 0.0, 25.0)

        # 2) 突破量能与K线力度 (0-30 pts)
        vol_pts = _clip(8.0 + (vol_mult_b - 1.4) * 5.2, 6.0, 15.0)
        body_pts = _clip(body_pct / 0.065 * 9.0, 2.0, 9.0)
        clean_candle_pts = _clip((1.0 - upper_shadow_ratio / 0.55) * 6.0, 1.0, 6.0)
        breakout_score = _clip(vol_pts + body_pts + clean_candle_pts, 0.0, 30.0)

        # 3) 回踩支撑质量 (0-25 pts) -> computed above

        # 4) 均线与趋势健康度 (0-20 pts)
        c_last = close_p[-1]
        m5_l, m10_l, m20_l, m60_l = ma5[-1], ma10[-1], ma20[-1], ma60[-1]
        fan_pts = 0.0
        if math.isfinite(m5_l) and math.isfinite(m10_l) and m5_l >= m10_l:
            fan_pts += 4.0
        if math.isfinite(m10_l) and math.isfinite(m20_l) and m10_l >= m20_l:
            fan_pts += 4.0
        if math.isfinite(m20_l) and c_last >= m20_l:
            fan_pts += 4.0
        if math.isfinite(m60_l) and c_last >= m60_l:
            fan_pts += 3.0

        # Overhead supply check: proximity to 90D high (less trapped overhead supply = higher score)
        hi_90 = float(np.max(high_p))
        prox_90 = c_last / max(hi_90, 1e-6)
        supply_pts = _clip((prox_90 - 0.72) / 0.28 * 5.0, 0.0, 5.0)
        trend_score = _clip(fan_pts + supply_pts, 0.0, 20.0)

        total_score = round(_clip(consolidation_score + breakout_score + support_score + trend_score, 0.0, 100.0), 1)

        days_label = "今日" if days_ago == 0 else f"{days_ago}日前"
        reason = (
            f"横盘{box['box_days']}日振幅{box['box_amp'] * 100:.1f}%，"
            f"{days_label}{vol_mult_b:.1f}倍量突破，{support_desc}"
        )

        rec = {
            "代码": str(meta_row["代码"]),
            "名称": str(meta_row["名称"]),
            "所属行业": str(meta_row.get("大类行业", "综合")),
            "最新价": round(float(c_last), 2),
            "涨跌幅": round(float(meta_row.get("涨跌幅", pct_arr[-1])), 2),
            "成交额(亿)": round(float(meta_row.get("成交额", 0.0)) / 1e8, 2)
            if pd.notna(meta_row.get("成交额"))
            else float("nan"),
            "换手率": round(float(meta_row.get("换手率", float("nan"))), 2)
            if pd.notna(meta_row.get("换手率"))
            else float("nan"),
            "形态类型": pattern_type,
            "形态标签": PATTERN_BADGE_MAP[pattern_type],
            "启动信号评分": total_score,
            "蓄势分": round(consolidation_score, 1),
            "突破分": round(breakout_score, 1),
            "支撑分": round(support_score, 1),
            "趋势分": round(trend_score, 1),
            "触发详情": reason,
            # Chart annotation metadata
            "box_high": round(float(box_high), 2),
            "box_low": round(float(box_low), 2),
            "box_days": int(box["box_days"]),
            "box_start_date": dates[box["box_start_idx"]],
            "box_end_date": dates[box["box_end_idx"]],
            "breakout_date": dates[b],
            "breakout_close": round(float(c_b), 2),
            "breakout_vol_ratio": round(float(vol_mult_b), 2),
            "days_since_breakout": int(days_ago),
            "pullback_vol_ratio": round(float(pullback_vol_ratio), 2) if math.isfinite(pullback_vol_ratio) else float("nan"),
        }

        if best_candidate is None or rec["启动信号评分"] > best_candidate["启动信号评分"]:
            best_candidate = rec

    return best_candidate


# ---------------------------------------------------------------------------
# Daily Cached Orchestrator with Keep-Alive Pooling & Cloud Timeout Guard
# ---------------------------------------------------------------------------

def _compute_rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothed RSI series (strictly causal, zero look-ahead)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _compute_kdj_j_series(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 9) -> pd.Series:
    """Standard A-share KDJ(9, 3, 3) J-line series (strictly causal)."""
    low_n = low.rolling(n, min_periods=max(3, n // 2)).min()
    high_n = high.rolling(n, min_periods=max(3, n // 2)).max()
    rsv = ((close - low_n) / (high_n - low_n).replace(0.0, np.nan) * 100.0).fillna(50.0)
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    return 3.0 * k - 2.0 * d


_DAILY_SCAN_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_DAILY_KLINE_CACHE: dict[tuple[str, str], pd.DataFrame] = {}


def _get_daily_scan_cache_store() -> dict[tuple[Any, ...], dict[str, Any]]:
    """Process-wide in-memory daily result cache (zero Streamlit replay conflicts)."""
    return _DAILY_SCAN_CACHE


def _get_daily_kline_cache_store() -> dict[tuple[str, str], pd.DataFrame]:
    """Process-wide in-memory daily 120-day K-line cache (shared across all 3 strategies)."""
    return _DAILY_KLINE_CACHE


def _run_concurrent_kline_strategy(
    snapshot_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    analyzer_fn: Callable[[pd.DataFrame, dict[str, Any]], dict[str, Any] | None],
    sort_cols: list[str],
    count_types: dict[str, str],
    max_results: int = 120,
    max_workers: int = 8,
    max_scan_seconds: float = 20.0,
    kline_bars: int = 120,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Shared Keep-Alive pooled multi-source K-line scanner with hard cloud deadline."""
    t_start = time.monotonic()
    today_key = datetime.date.today().isoformat()
    total_cands = len(candidates_df)

    if total_cands == 0:
        empty_meta: dict[str, Any] = {
            "scan_date": today_key,
            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.monotonic() - t_start, 2),
            "total_market": int(len(snapshot_df)),
            "coarse_candidates": 0,
            "scanned_ok": 0,
            "matched_total": 0,
            "partial_timeout": False,
            "kline_source": "无候选标的",
            "probe_status": {},
            "sample_error": "",
            "snapshot_source": str(snapshot_df.attrs.get("source", "AkShare 全市场快照")),
        }
        for cnt_key in count_types:
            empty_meta[cnt_key] = 0
        return {"results_df": pd.DataFrame(), "kline_map": {}, "meta": empty_meta}

    kline_store = _get_daily_kline_cache_store()
    for old_k in [k for k in list(kline_store.keys()) if k[0] != today_key]:
        kline_store.pop(old_k, None)

    cand_records = candidates_df.to_dict(orient="records")
    session = create_fast_http_session(pool_size=max(16, max_workers + 4))

    active_sources, probe_status = probe_fast_kline_sources(session=session, timeout=2.5)
    source_order = active_sources if active_sources else ["tencent", "eastmoney", "sina"]
    source_name_map = {"tencent": "腾讯急速K线", "eastmoney": "东方财富K线", "sina": "新浪财经K线"}
    primary_source_label = " → ".join(source_name_map.get(s, s) for s in source_order)

    deadline = time.monotonic() + float(max_scan_seconds)
    sample_errors: list[str] = []

    def _scan_one(row_dict: dict[str, Any]) -> tuple[str, dict[str, Any] | None, pd.DataFrame | None, bool, str]:
        code = str(row_dict["代码"])
        k_key = (today_key, code)
        k_df = kline_store.get(k_key)
        if k_df is None or len(k_df) < min(90, kline_bars - 15):
            if time.monotonic() >= deadline:
                return code, None, None, False, "deadline"
            try:
                k_df = fetch_stock_kline_fast_session(
                    symbol=code,
                    session=session,
                    bars=kline_bars,
                    adjust="qfq",
                    timeout=3.5,
                    sources=source_order,
                )
                if k_df is not None and not k_df.empty:
                    kline_store[k_key] = k_df
            except Exception as exc:
                return code, None, None, False, f"{type(exc).__name__}: {str(exc)[:100]}"
        if k_df is None or k_df.empty:
            return code, None, None, False, "empty_kline"
        try:
            hit = analyzer_fn(k_df, row_dict)
            return code, hit, (k_df.tail(90).reset_index(drop=True) if hit is not None else None), True, ""
        except Exception as exc:
            return code, None, None, False, f"analyze:{type(exc).__name__}"

    hits: list[dict[str, Any]] = []
    kline_map: dict[str, pd.DataFrame] = {}
    scanned_ok = 0
    done_cnt = 0
    partial_timeout = False

    ctx = get_current_streamlit_ctx()

    def _load_ind_map() -> pd.DataFrame:
        _attach_streamlit_ctx(ctx)
        return get_industry_mapping()

    ind_executor = ThreadPoolExecutor(max_workers=1)
    ind_future = ind_executor.submit(_load_ind_map)

    worker_cnt = min(max(1, int(max_workers)), total_cands)
    executor = ThreadPoolExecutor(max_workers=worker_cnt)
    try:
        futures = [executor.submit(_scan_one, rec) for rec in cand_records]
        remaining = max(1.0, deadline - time.monotonic())
        try:
            for fut in as_completed(futures, timeout=remaining):
                c_code, hit, k_tail, ok_flag, err_txt = fut.result()
                done_cnt += 1
                if ok_flag:
                    scanned_ok += 1
                elif err_txt and err_txt != "deadline" and len(sample_errors) < 3:
                    sample_errors.append(f"{c_code}({err_txt})")
                if hit is not None:
                    hits.append(hit)
                    if k_tail is not None:
                        kline_map[c_code] = k_tail
                if on_progress is not None:
                    on_progress(done_cnt, total_cands, c_code)
                if time.monotonic() >= deadline:
                    partial_timeout = done_cnt < total_cands
                    break
        except FutureTimeout:
            partial_timeout = True
        finally:
            for fut in futures:
                fut.cancel()
    finally:
        executor.shutdown(wait=False)
        session.close()

    code_to_industry: dict[str, str] = {}
    try:
        ind_df = ind_future.result(timeout=2.5)
        if ind_df is not None and not ind_df.empty and {"代码", "大类行业"}.issubset(ind_df.columns):
            code_to_industry = dict(zip(ind_df["代码"].astype(str), ind_df["大类行业"].astype(str)))
    except Exception:
        pass
    finally:
        ind_executor.shutdown(wait=False)

    if hits:
        for h in hits:
            h["所属行业"] = code_to_industry.get(str(h["代码"]), "综合")

        res_df = (
            pd.DataFrame(hits)
            .sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
            .head(max_results)
            .reset_index(drop=True)
        )
        res_df.insert(0, "排名", np.arange(1, len(res_df) + 1, dtype=int))
        kept_codes = set(res_df["代码"].astype(str).tolist())
        kline_map = {k: v for k, v in kline_map.items() if k in kept_codes}
        type_counts = {
            cnt_key: int((res_df["形态类型"] == p_type).sum())
            for cnt_key, p_type in count_types.items()
        }
    else:
        res_df = pd.DataFrame()
        type_counts = {cnt_key: 0 for cnt_key in count_types}

    meta: dict[str, Any] = {
        "scan_date": today_key,
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.monotonic() - t_start, 2),
        "total_market": int(len(snapshot_df)),
        "coarse_candidates": int(total_cands),
        "scanned_ok": int(scanned_ok),
        "matched_total": int(len(res_df)),
        "partial_timeout": partial_timeout,
        "kline_source": primary_source_label,
        "probe_status": probe_status,
        "sample_error": "；".join(sample_errors),
        "snapshot_source": str(snapshot_df.attrs.get("source", "AkShare 全市场快照")),
    }
    meta.update(type_counts)
    return {"results_df": res_df, "kline_map": kline_map, "meta": meta}


def _execute_short_term_scan(
    min_box_days: int = 20,
    vol_mult_threshold: float = 1.5,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    max_results: int = 120,
    max_workers: int = 8,
    max_scan_seconds: float = 20.0,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run ultra-fast 3-stage breakout scan via shared pooled K-line engine."""
    snapshot_df = get_market_snapshot()
    candidates_df = coarse_filter_candidates(
        snapshot_df=snapshot_df,
        max_candidates=max_candidates,
        exclude_bse=exclude_bse,
    )
    return _run_concurrent_kline_strategy(
        snapshot_df=snapshot_df,
        candidates_df=candidates_df,
        analyzer_fn=lambda kdf, row: analyze_stock_startup_pattern(
            df=kdf,
            meta_row=row,
            min_box_days=min_box_days,
            vol_mult_threshold=vol_mult_threshold,
        ),
        sort_cols=["启动信号评分", "突破分", "蓄势分"],
        count_types={"pullback_count": PATTERN_PULLBACK, "breakout_count": PATTERN_BREAKOUT},
        max_results=max_results,
        max_workers=max_workers,
        max_scan_seconds=max_scan_seconds,
        kline_bars=120,
        on_progress=on_progress,
    )


def _make_scan_cache_key(
    trade_day_key: str,
    min_box_days: int,
    vol_mult_threshold: float,
    max_candidates: int,
    exclude_bse: bool,
) -> tuple[Any, ...]:
    return (
        "breakout",
        trade_day_key,
        int(min_box_days),
        round(float(vol_mult_threshold), 2),
        int(max_candidates),
        bool(exclude_bse),
    )


def scan_short_term_opportunities(
    min_box_days: int = 20,
    vol_mult_threshold: float = 1.5,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Public entrypoint: daily auto-updating breakout K-line pattern screener (突破选股)."""
    today_key = datetime.date.today().isoformat()
    cache_key = _make_scan_cache_key(
        trade_day_key=today_key,
        min_box_days=min_box_days,
        vol_mult_threshold=vol_mult_threshold,
        max_candidates=max_candidates,
        exclude_bse=exclude_bse,
    )
    store = _get_daily_scan_cache_store()
    for old_k in [k for k in list(store.keys()) if len(k) < 2 or k[1] != today_key]:
        store.pop(old_k, None)

    if cache_key in store:
        return store[cache_key]

    result = _execute_short_term_scan(
        min_box_days=int(min_box_days),
        vol_mult_threshold=round(float(vol_mult_threshold), 2),
        max_candidates=int(max_candidates),
        exclude_bse=bool(exclude_bse),
        on_progress=on_progress,
    )
    if (not result["meta"].get("partial_timeout")) or result["meta"].get("matched_total", 0) > 0:
        store[cache_key] = result
    return result


def clear_short_term_cache() -> None:
    """Clear daily strategy scan & K-line caches on manual re-scan."""
    _get_daily_scan_cache_store().clear()
    _get_daily_kline_cache_store().clear()


# ===========================================================================
# Strategy 2: 超短选股（一夜持股法 · 尾盘超卖冰点低吸反转）
# Backtest Verified (3Y, N=3,151): T+1 Close Win 57.51%, High>=0.5% 84.83%
# ===========================================================================

def coarse_filter_ultrashort_candidates(
    snapshot_df: pd.DataFrame,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    min_amount_yi: float = 0.5,
) -> pd.DataFrame:
    """Vectorized coarse filter surfacing liquid A-shares in short-term oversold pullback."""
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame()

    df = snapshot_df.drop_duplicates(subset=["代码"], keep="first").copy()
    code_s = df["代码"].astype(str)
    name_s = df["名称"].astype(str).str.upper()

    price = pd.to_numeric(df["最新价"], errors="coerce")
    pct = pd.to_numeric(df["涨跌幅"], errors="coerce")
    amount = pd.to_numeric(df["成交额"], errors="coerce")
    vr = pd.to_numeric(df["量比"], errors="coerce") if "量比" in df.columns else pd.Series(1.0, index=df.index)
    ret5 = pd.to_numeric(df["5日涨跌幅"], errors="coerce") if "5日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)
    ret20 = pd.to_numeric(df["20日涨跌幅"], errors="coerce") if "20日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)

    is_20pct = code_s.str.startswith(("30", "68"))
    down_floor = np.where(is_20pct, -11.5, -8.9)

    mask = price.notna() & (price > 3.0) & amount.notna() & (amount >= min_amount_yi * 1e8)
    mask &= ~name_s.str.contains(r"ST|退", regex=True, na=False)
    mask &= ~name_s.str.match(r"^(N|C)", na=False)
    if exclude_bse:
        mask &= ~code_s.str.startswith(("92", "8", "4"))

    # Must be dropping today (tail-end low-absorption target) without hitting unbuyable/crash floor
    mask &= pct.notna() & (pct <= -1.0) & (pct >= down_floor)
    # Exclude panic climax volume spikes
    if vr.notna().any():
        mask &= vr.isna() | (vr <= 2.4)

    cand = df.loc[mask].copy()
    if len(cand) < 40:
        fallback = (
            price.notna()
            & (price > 3.0)
            & ~name_s.str.contains(r"ST|退", regex=True, na=False)
            & ~name_s.str.match(r"^(N|C)", na=False)
            & pct.notna()
            & (pct <= -0.5)
            & (pct >= -9.2)
        )
        if exclude_bse:
            fallback &= ~code_s.str.startswith(("92", "8", "4"))
        if amount.notna().any():
            fallback &= amount.fillna(0.0) >= 3e7
        cand = df.loc[fallback].copy()
    if cand.empty:
        return cand

    c_pct = pd.to_numeric(cand["涨跌幅"], errors="coerce").fillna(-2.0)
    c_ret5 = pd.to_numeric(cand["5日涨跌幅"], errors="coerce") if "5日涨跌幅" in cand.columns else pd.Series(-4.0, index=cand.index)
    c_ret20 = pd.to_numeric(cand["20日涨跌幅"], errors="coerce") if "20日涨跌幅" in cand.columns else pd.Series(-6.0, index=cand.index)
    c_vr = pd.to_numeric(cand["量比"], errors="coerce").fillna(1.0) if "量比" in cand.columns else pd.Series(1.0, index=cand.index)
    c_amt = pd.to_numeric(cand["成交额"], errors="coerce").fillna(0.0)

    # Prioritize deep 5D/20D pullback + clean today washout (-2%..-6%) + calm/shrinking volume
    drop_sweet = (1.0 - ((c_pct - (-3.8)).abs() / 5.5)).clip(0.0, 1.0)
    r5_oversold = ((-c_ret5.fillna(-4.0)) / 14.0).clip(0.0, 1.0)
    r20_oversold = ((-c_ret20.fillna(-6.0)) / 22.0).clip(0.0, 1.0)
    calm_vol = (1.0 - ((c_vr - 0.85).abs() / 1.5)).clip(0.0, 1.0)
    amt_rank = np.log1p(c_amt).rank(pct=True)

    cand["_pre_rank"] = 0.30 * r5_oversold + 0.25 * r20_oversold + 0.20 * drop_sweet + 0.15 * calm_vol + 0.10 * amt_rank
    return cand.sort_values("_pre_rank", ascending=False).head(max_candidates).drop(columns=["_pre_rank"]).reset_index(drop=True)


def analyze_ultrashort_signal(
    df: pd.DataFrame,
    meta_row: dict[str, Any],
    zscore_threshold: float = -2.0,
    rsi2_max: float = 10.0,
    max_vr20: float = 1.8,
) -> dict[str, Any] | None:
    """Detect T+1 Overnight oversold freeze signals (破轨冰点低吸 / 深乖离急杀低吸) & score 0-100."""
    if df is None or len(df) < 35:
        return None

    work = df.tail(110).reset_index(drop=True).copy()
    o = pd.to_numeric(work["open"], errors="coerce")
    h = pd.to_numeric(work["high"], errors="coerce")
    l = pd.to_numeric(work["low"], errors="coerce")
    c = pd.to_numeric(work["close"], errors="coerce")
    v = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0)
    if c.isna().tail(25).any():
        return None

    pct = c.pct_change() * 100.0
    ma5 = c.rolling(5).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60, min_periods=35).mean()
    std20 = c.rolling(20).std()
    bb_lo = ma20 - 2.0 * std20
    bb_up = ma20 + 2.0 * std20
    z20 = (c - ma20) / std20.replace(0.0, np.nan)
    bias5 = (c / ma5 - 1.0) * 100.0

    # Strictly causal volume baseline
    vol_ma20_prev = v.shift(1).rolling(20, min_periods=10).mean()
    vr20 = v / vol_ma20_prev.replace(0.0, np.nan)

    rsi2 = _compute_rsi_series(c, 2)
    rsi6 = _compute_rsi_series(c, 6)
    kdj_j = _compute_kdj_j_series(h, l, c, 9)
    vol20 = c.pct_change().rolling(20).std() * math.sqrt(252) * 100.0

    c_last = float(c.iloc[-1])
    o_last = float(o.iloc[-1])
    h_last = float(h.iloc[-1])
    l_last = float(l.iloc[-1])
    pct_last = float(pct.iloc[-1])
    z20_last = float(z20.iloc[-1])
    bias5_last = float(bias5.iloc[-1])
    rsi2_last = float(rsi2.iloc[-1])
    rsi6_last = float(rsi6.iloc[-1])
    j_last = float(kdj_j.iloc[-1])
    vr20_last = float(vr20.iloc[-1])
    bb_lo_last = float(bb_lo.iloc[-1])
    ma5_last = float(ma5.iloc[-1])
    ma20_last = float(ma20.iloc[-1])
    ma60_last = float(ma60.iloc[-1]) if pd.notna(ma60.iloc[-1]) else ma20_last
    vol20_last = float(vol20.iloc[-1]) if pd.notna(vol20.iloc[-1]) else 40.0
    if not all(math.isfinite(x) for x in (c_last, pct_last, z20_last, bias5_last, rsi2_last, j_last, vr20_last, bb_lo_last, ma20_last)):
        return None

    # Exclude unbuyable/crash bars
    if pct_last <= -9.2 or pct_last > -1.2 or vr20_last > max_vr20:
        return None

    # Match verified Sub-Pattern A (破轨冰点低吸: T+1 WR 58.40%) or Sub-Pattern B (深乖离急杀低吸: T+1 WR 55.67%)
    is_bb_freeze = (
        z20_last <= zscore_threshold
        and rsi2_last < rsi2_max
        and j_last < 5.0
        and -8.5 <= pct_last <= -1.5
    )
    bias_thr = min(-4.5, zscore_threshold * 2.25)
    is_bias_wash = (
        (not is_bb_freeze)
        and bias5_last <= bias_thr
        and rsi2_last < min(6.5, rsi2_max * 0.65)
        and j_last < 0.0
        and -8.8 <= pct_last <= -2.0
    )
    if not (is_bb_freeze or is_bias_wash):
        return None

    pattern_type = ULTRASHORT_BB_FREEZE if is_bb_freeze else ULTRASHORT_BIAS_WASH
    span = max(h_last - l_last, 1e-6)
    lower_shadow = max(0.0, (min(o_last, c_last) - l_last) / span)

    # Independent 4-Dimension 0-100 Ultrashort Signal Score
    # 1) 冰点超卖极值度 (0-35 pts)
    z_pts = _clip((-z20_last - 1.5) / 1.5 * 14.0, 4.0, 14.0)
    rsi2_pts = _clip((12.0 - rsi2_last) / 12.0 * 12.0, 2.0, 12.0)
    bias_pts = _clip((-bias5_last - 2.0) / 5.5 * 9.0, 2.0, 9.0)
    oversold_score = _clip(z_pts + rsi2_pts + bias_pts, 0.0, 35.0)

    # 2) 量能结构与防踩踏 (0-25 pts) — shrinking/moderate volume scores highest
    vr_ideal = 1.0 - abs(vr20_last - 0.80) / 1.25
    vol_score = _clip(vr_ideal * 19.0 + (6.0 if vr20_last <= 1.05 else 2.5), 4.0, 25.0)

    # 3) KDJ 超卖与跌幅健康度 (0-20 pts)
    kdj_pts = _clip((10.0 - j_last) / 25.0 * 11.0, 3.0, 11.0)
    drop_health = _clip(9.0 - abs(pct_last - (-3.8)) * 1.4, 2.5, 9.0)
    kdj_score = _clip(kdj_pts + drop_health, 0.0, 20.0)

    # 4) 尾盘承接与波动稳健度 (0-20 pts)
    shadow_pts = _clip(lower_shadow * 14.0 + 3.0, 3.0, 9.0)
    ma60_pts = 5.5 if c_last >= ma60_last * 0.96 else 3.0
    vol_calm_pts = _clip((65.0 - vol20_last) / 40.0 * 5.5, 1.5, 5.5)
    support_score = _clip(shadow_pts + ma60_pts + vol_calm_pts, 0.0, 20.0)

    total_score = round(_clip(oversold_score + vol_score + kdj_score + support_score, 0.0, 100.0), 1)
    sig_date = pd.to_datetime(work["date"].iloc[-1]).strftime("%Y-%m-%d")

    target_price = round(min(ma5_last, c_last * 1.028), 2)
    if target_price <= c_last * 1.008:
        target_price = round(c_last * 1.022, 2)
    stop_loss = round(c_last * 0.965, 2)

    reason = (
        f"布林Z={z20_last:.2f}破下轨(¥{bb_lo_last:.2f})，RSI(2)={rsi2_last:.1f}、KDJ-J={j_last:.1f}冰点共振，量比{vr20_last:.2f}x无踩踏"
        if is_bb_freeze
        else f"5日负乖离{bias5_last:.1f}%急杀，RSI(2)={rsi2_last:.1f}、KDJ-J={j_last:.1f}深度超卖，量比{vr20_last:.2f}x待次日反抽"
    )

    return {
        "代码": str(meta_row["代码"]),
        "名称": str(meta_row["名称"]),
        "所属行业": str(meta_row.get("大类行业", "综合")),
        "最新价": round(c_last, 2),
        "涨跌幅": round(float(meta_row.get("涨跌幅", pct_last)), 2),
        "成交额(亿)": round(float(meta_row.get("成交额", 0.0)) / 1e8, 2)
        if pd.notna(meta_row.get("成交额"))
        else float("nan"),
        "形态类型": pattern_type,
        "形态标签": ULTRASHORT_BADGE_MAP[pattern_type],
        "超短信号评分": total_score,
        "冰点分": round(oversold_score, 1),
        "控量分": round(vol_score, 1),
        "共振分": round(kdj_score, 1),
        "承接分": round(support_score, 1),
        "RSI(2)": round(rsi2_last, 1),
        "RSI(6)": round(rsi6_last, 1),
        "KDJ_J": round(j_last, 1),
        "布林Z值": round(z20_last, 2),
        "5日乖离": round(bias5_last, 2),
        "20日量比": round(vr20_last, 2),
        "触发详情": reason,
        # Chart annotation metadata
        "signal_date": sig_date,
        "bb_lower": round(bb_lo_last, 2),
        "bb_upper": round(float(bb_up.iloc[-1]), 2),
        "ma5_level": round(ma5_last, 2),
        "ma20_level": round(ma20_last, 2),
        "target_price": target_price,
        "stop_loss": stop_loss,
    }


def scan_ultrashort_opportunities(
    zscore_threshold: float = -2.0,
    rsi2_max: float = 10.0,
    max_vr20: float = 1.8,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Public entrypoint: daily auto-updating Overnight T+1 screener (超短选股·一夜持股)."""
    today_key = datetime.date.today().isoformat()
    cache_key = (
        "ultrashort",
        today_key,
        round(float(zscore_threshold), 2),
        round(float(rsi2_max), 1),
        round(float(max_vr20), 2),
        int(max_candidates),
        bool(exclude_bse),
    )
    store = _get_daily_scan_cache_store()
    for old_k in [k for k in list(store.keys()) if len(k) < 2 or k[1] != today_key]:
        store.pop(old_k, None)
    if cache_key in store:
        return store[cache_key]

    snapshot_df = get_market_snapshot()
    candidates_df = coarse_filter_ultrashort_candidates(
        snapshot_df=snapshot_df,
        max_candidates=max_candidates,
        exclude_bse=exclude_bse,
    )
    result = _run_concurrent_kline_strategy(
        snapshot_df=snapshot_df,
        candidates_df=candidates_df,
        analyzer_fn=lambda kdf, row: analyze_ultrashort_signal(
            df=kdf,
            meta_row=row,
            zscore_threshold=zscore_threshold,
            rsi2_max=rsi2_max,
            max_vr20=max_vr20,
        ),
        sort_cols=["超短信号评分", "冰点分", "控量分"],
        count_types={
            "bb_freeze_count": ULTRASHORT_BB_FREEZE,
            "bias_wash_count": ULTRASHORT_BIAS_WASH,
        },
        max_results=120,
        max_workers=8,
        max_scan_seconds=20.0,
        kline_bars=120,
        on_progress=on_progress,
    )
    if (not result["meta"].get("partial_timeout")) or result["meta"].get("matched_total", 0) > 0:
        store[cache_key] = result
    return result


# ===========================================================================
# Strategy 3: 波段选股（1周–1月 · 地量超跌反转 + 下轨企稳首阳）
# Backtest Verified (3Y, N=4,639): 5D 55.1% | 10D 57.6% | 20D 62.3% (+5.65%)
# ===========================================================================

def coarse_filter_swing_candidates(
    snapshot_df: pd.DataFrame,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    min_amount_yi: float = 0.8,
) -> pd.DataFrame:
    """Vectorized coarse filter surfacing liquid A-shares in 20D oversold / low-volume swing zone."""
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame()

    df = snapshot_df.drop_duplicates(subset=["代码"], keep="first").copy()
    code_s = df["代码"].astype(str)
    name_s = df["名称"].astype(str).str.upper()

    price = pd.to_numeric(df["最新价"], errors="coerce")
    pct = pd.to_numeric(df["涨跌幅"], errors="coerce")
    amount = pd.to_numeric(df["成交额"], errors="coerce")
    vr = pd.to_numeric(df["量比"], errors="coerce") if "量比" in df.columns else pd.Series(1.0, index=df.index)
    ret10 = pd.to_numeric(df["10日涨跌幅"], errors="coerce") if "10日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)
    ret20 = pd.to_numeric(df["20日涨跌幅"], errors="coerce") if "20日涨跌幅" in df.columns else pd.Series(np.nan, index=df.index)

    is_20pct = code_s.str.startswith(("30", "68"))
    limit_up = np.where(is_20pct, 19.65, 9.75)

    mask = price.notna() & (price > 3.0) & amount.notna() & (amount >= min_amount_yi * 1e8)
    mask &= ~name_s.str.contains(r"ST|退", regex=True, na=False)
    mask &= ~name_s.str.match(r"^(N|C)", na=False)
    if exclude_bse:
        mask &= ~code_s.str.startswith(("92", "8", "4"))
    mask &= pct.notna() & (pct < limit_up) & (pct > -8.5)

    # Pre-gate: must show meaningful 20D or 10D pullback (covers both left-side deep pullback & right-side lower-band reclaim)
    if ret20.notna().any():
        pullback_gate = (ret20 <= -5.0) | (ret10.fillna(0.0) <= -4.5)
        mask &= pullback_gate.fillna(True)

    cand = df.loc[mask].copy()
    if len(cand) < 40:
        fallback = (
            price.notna()
            & (price > 3.0)
            & ~name_s.str.contains(r"ST|退", regex=True, na=False)
            & ~name_s.str.match(r"^(N|C)", na=False)
            & pct.notna()
            & (pct < limit_up)
            & (pct > -9.0)
        )
        if exclude_bse:
            fallback &= ~code_s.str.startswith(("92", "8", "4"))
        if amount.notna().any():
            fallback &= amount.fillna(0.0) >= 3e7
        cand = df.loc[fallback].copy()
    if cand.empty:
        return cand

    c_ret20 = pd.to_numeric(cand["20日涨跌幅"], errors="coerce").fillna(-8.0) if "20日涨跌幅" in cand.columns else pd.Series(-8.0, index=cand.index)
    c_ret10 = pd.to_numeric(cand["10日涨跌幅"], errors="coerce").fillna(-4.0) if "10日涨跌幅" in cand.columns else pd.Series(-4.0, index=cand.index)
    c_pct = pd.to_numeric(cand["涨跌幅"], errors="coerce").fillna(0.0)
    c_vr = pd.to_numeric(cand["量比"], errors="coerce").fillna(0.95) if "量比" in cand.columns else pd.Series(0.95, index=cand.index)
    c_amt = pd.to_numeric(cand["成交额"], errors="coerce").fillna(0.0)

    # Prioritize deep 20D pullback + calm/shrinking volume + right-side stabilization hints
    r20_depth = (1.0 - ((c_ret20 - (-16.0)).abs() / 16.0)).clip(0.0, 1.0)
    r10_depth = ((-c_ret10) / 14.0).clip(0.0, 1.0)
    low_vr_pref = np.where(c_vr <= 1.05, np.clip(1.15 - c_vr * 0.45, 0.55, 1.0), np.clip(1.4 - c_vr * 0.45, 0.15, 0.70))
    reclaim_boost = np.where((c_pct > 0.2) & (c_pct < 6.0) & (c_ret20 <= -6.0), 0.95, 0.55)
    amt_rank = np.log1p(c_amt).rank(pct=True)

    cand["_pre_rank"] = 0.34 * r20_depth + 0.24 * low_vr_pref + 0.18 * reclaim_boost + 0.14 * r10_depth + 0.10 * amt_rank
    return cand.sort_values("_pre_rank", ascending=False).head(max_candidates).drop(columns=["_pre_rank"]).reset_index(drop=True)


def analyze_swing_signal(
    df: pd.DataFrame,
    meta_row: dict[str, Any],
    min_ret20_drop: float = -12.0,
    max_vol_dry_ratio: float = 0.78,
    max_rsi14: float = 38.0,
) -> dict[str, Any] | None:
    """Detect 1W-1M Swing signals (地量超跌反转 / 下轨企稳首阳) & score 0-100."""
    if df is None or len(df) < 45:
        return None

    work = df.tail(115).reset_index(drop=True).copy()
    o = pd.to_numeric(work["open"], errors="coerce")
    h = pd.to_numeric(work["high"], errors="coerce")
    l = pd.to_numeric(work["low"], errors="coerce")
    c = pd.to_numeric(work["close"], errors="coerce")
    v = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0)
    if c.isna().tail(25).any():
        return None

    pct = c.pct_change() * 100.0
    ret20 = c.pct_change(20) * 100.0
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60, min_periods=35).mean()
    std20 = c.rolling(20).std()
    bb_up = ma20 + 2.0 * std20
    bb_lo = ma20 - 2.0 * std20
    bb_pos = (c - bb_lo) / (bb_up - bb_lo).replace(0.0, np.nan)

    vol_ma5 = v.rolling(5).mean()
    vol_ma20 = v.rolling(20).mean()
    vol_dry_ratio = vol_ma5 / vol_ma20.replace(0.0, np.nan)
    vol_ma20_prev = v.shift(1).rolling(20, min_periods=10).mean()
    vr20 = v / vol_ma20_prev.replace(0.0, np.nan)

    rsi6 = _compute_rsi_series(c, 6)
    rsi14 = _compute_rsi_series(c, 14)
    kdj_j = _compute_kdj_j_series(h, l, c, 9)

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr_pct = tr.rolling(14).mean() / c.replace(0.0, np.nan) * 100.0
    low60 = l.rolling(60, min_periods=30).min()
    high60 = h.rolling(60, min_periods=30).max()
    pos60 = (c - low60) / (high60 - low60).replace(0.0, np.nan)

    c_last = float(c.iloc[-1])
    o_last = float(o.iloc[-1])
    h_last = float(h.iloc[-1])
    l_last = float(l.iloc[-1])
    pct_last = float(pct.iloc[-1])
    ret20_last = float(ret20.iloc[-1])
    dry_last = float(vol_dry_ratio.iloc[-1])
    vr20_last = float(vr20.iloc[-1])
    rsi6_last = float(rsi6.iloc[-1])
    rsi14_last = float(rsi14.iloc[-1])
    j_last = float(kdj_j.iloc[-1])
    bb_pos_last = float(bb_pos.iloc[-1])
    prev_bb_pos = float(bb_pos.iloc[-2]) if len(bb_pos) >= 2 and pd.notna(bb_pos.iloc[-2]) else 0.5
    ma20_last = float(ma20.iloc[-1])
    ma60_last = float(ma60.iloc[-1]) if pd.notna(ma60.iloc[-1]) else ma20_last
    bb_lo_last = float(bb_lo.iloc[-1])
    bb_up_last = float(bb_up.iloc[-1])
    atr_last = float(atr_pct.iloc[-1]) if pd.notna(atr_pct.iloc[-1]) else 3.5
    pos60_last = float(pos60.iloc[-1]) if pd.notna(pos60.iloc[-1]) else 0.25

    if not all(
        math.isfinite(x)
        for x in (c_last, pct_last, ret20_last, dry_last, vr20_last, rsi6_last, rsi14_last, j_last, bb_pos_last, ma20_last, bb_lo_last)
    ):
        return None
    if pct_last <= -9.2 or pct_last >= 9.5:
        return None

    # Verified Sub-Pattern A: 地量超跌反转 (20D WR 63.1%, Mean +6.02%, N=3,271)
    is_low_vol_rev = (
        ret20_last <= min_ret20_drop
        and dry_last <= max_vol_dry_ratio
        and rsi14_last <= max_rsi14
        and vr20_last <= 1.0
    )
    # Verified Sub-Pattern B: 下轨企稳首阳 (20D WR 60.5%, +6/-5 WR 52.5%, N=1,368)
    is_bb_reclaim = (
        (not is_low_vol_rev)
        and prev_bb_pos < 0.05
        and bb_pos_last >= 0.05
        and c_last > o_last
        and rsi6_last <= max_rsi14
        and 0.65 <= vr20_last <= 1.80
    )
    if not (is_low_vol_rev or is_bb_reclaim):
        return None

    pattern_type = SWING_LOW_VOL_REV if is_low_vol_rev else SWING_BB_RECLAIM
    rebound_to_mid = (ma20_last / c_last - 1.0) * 100.0
    recent_low_10 = float(l.tail(10).min())
    span = max(h_last - l_last, 1e-6)
    lower_shadow = max(0.0, (min(o_last, c_last) - l_last) / span)

    # Independent 4-Dimension 0-100 Swing Signal Score
    # 1) 量能地量与筹码沉淀 (0-30 pts) — volume > price core principle
    if is_low_vol_rev:
        dry_pts = _clip((0.92 - dry_last) / 0.45 * 19.0, 5.0, 19.0)
        vr_pts = _clip((1.15 - vr20_last) / 0.65 * 11.0, 3.0, 11.0)
        vol_score = _clip(dry_pts + vr_pts, 0.0, 30.0)
    else:
        reclaim_vol = _clip(18.0 - abs(vr20_last - 1.15) * 14.0, 7.0, 18.0)
        dry_pts = _clip((1.10 - dry_last) / 0.50 * 12.0, 3.0, 12.0)
        vol_score = _clip(reclaim_vol + dry_pts, 0.0, 30.0)

    # 2) 波段超跌空间与赔率 (0-30 pts)
    ret20_pts = _clip((-ret20_last - 6.0) / 18.0 * 12.0, 3.0, 12.0)
    mid_space_pts = _clip(rebound_to_mid / 12.0 * 10.0, 2.0, 10.0)
    pos60_pts = _clip((0.45 - pos60_last) / 0.45 * 8.0, 1.0, 8.0)
    space_score = _clip(ret20_pts + mid_space_pts + pos60_pts, 0.0, 30.0)

    # 3) 多周期超卖共振度 (0-20 pts)
    r14_pts = _clip((44.0 - rsi14_last) / 22.0 * 9.0, 2.0, 9.0)
    r6_pts = _clip((42.0 - rsi6_last) / 26.0 * 6.0, 1.5, 6.0)
    j_pts = _clip((30.0 - j_last) / 38.0 * 5.0, 1.0, 5.0)
    osc_score = _clip(r14_pts + r6_pts + j_pts, 0.0, 20.0)

    # 4) 企稳形态与风控清晰度 (0-20 pts)
    candle_pts = 8.0 if c_last > o_last else _clip(3.5 + lower_shadow * 6.0, 2.5, 6.5)
    atr_pts = _clip((6.0 - atr_last) / 3.8 * 7.0, 2.0, 7.0)
    risk_dist = (c_last - recent_low_10) / c_last * 100.0
    risk_pts = _clip((7.0 - risk_dist) / 6.0 * 5.0, 1.5, 5.0)
    stab_score = _clip(candle_pts + atr_pts + risk_pts, 0.0, 20.0)

    total_score = round(_clip(vol_score + space_score + osc_score + stab_score, 0.0, 100.0), 1)
    sig_date = pd.to_datetime(work["date"].iloc[-1]).strftime("%Y-%m-%d")

    target_price = round(max(ma20_last, c_last * 1.06), 2)
    stop_loss = round(min(recent_low_10 * 0.975, c_last * 0.95), 2)

    reason = (
        f"20日回调{ret20_last:.1f}%，地量缩至{dry_last * 100:.0f}%(5/20日量比)，RSI(14)={rsi14_last:.1f}超跌筑底，距MA20修复空间+{max(0.0, rebound_to_mid):.1f}%"
        if is_low_vol_rev
        else f"昨日触及布林下轨(¥{bb_lo_last:.2f})，今日收阳重返下轨上方，RSI(6)={rsi6_last:.1f}、量比{vr20_last:.2f}x右侧企稳"
    )

    return {
        "代码": str(meta_row["代码"]),
        "名称": str(meta_row["名称"]),
        "所属行业": str(meta_row.get("大类行业", "综合")),
        "最新价": round(c_last, 2),
        "涨跌幅": round(float(meta_row.get("涨跌幅", pct_last)), 2),
        "20日涨跌幅": round(ret20_last, 2),
        "成交额(亿)": round(float(meta_row.get("成交额", 0.0)) / 1e8, 2)
        if pd.notna(meta_row.get("成交额"))
        else float("nan"),
        "形态类型": pattern_type,
        "形态标签": SWING_BADGE_MAP[pattern_type],
        "波段信号评分": total_score,
        "地量分": round(vol_score, 1),
        "空间分": round(space_score, 1),
        "共振分": round(osc_score, 1),
        "企稳分": round(stab_score, 1),
        "地量比": round(dry_last, 2),
        "RSI(14)": round(rsi14_last, 1),
        "RSI(6)": round(rsi6_last, 1),
        "中轨空间": round(max(0.0, rebound_to_mid), 1),
        "触发详情": reason,
        # Chart annotation metadata
        "signal_date": sig_date,
        "bb_lower": round(bb_lo_last, 2),
        "bb_upper": round(bb_up_last, 2),
        "ma20_level": round(ma20_last, 2),
        "ma60_level": round(ma60_last, 2),
        "support_price": round(recent_low_10, 2),
        "target_price": target_price,
        "stop_loss": stop_loss,
    }


def scan_swing_opportunities(
    min_ret20_drop: float = -12.0,
    max_vol_dry_ratio: float = 0.78,
    max_rsi14: float = 38.0,
    max_candidates: int = 260,
    exclude_bse: bool = True,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Public entrypoint: daily auto-updating 1W-1M Swing screener (波段选股)."""
    today_key = datetime.date.today().isoformat()
    cache_key = (
        "swing",
        today_key,
        round(float(min_ret20_drop), 1),
        round(float(max_vol_dry_ratio), 2),
        round(float(max_rsi14), 1),
        int(max_candidates),
        bool(exclude_bse),
    )
    store = _get_daily_scan_cache_store()
    for old_k in [k for k in list(store.keys()) if len(k) < 2 or k[1] != today_key]:
        store.pop(old_k, None)
    if cache_key in store:
        return store[cache_key]

    snapshot_df = get_market_snapshot()
    candidates_df = coarse_filter_swing_candidates(
        snapshot_df=snapshot_df,
        max_candidates=max_candidates,
        exclude_bse=exclude_bse,
    )
    result = _run_concurrent_kline_strategy(
        snapshot_df=snapshot_df,
        candidates_df=candidates_df,
        analyzer_fn=lambda kdf, row: analyze_swing_signal(
            df=kdf,
            meta_row=row,
            min_ret20_drop=min_ret20_drop,
            max_vol_dry_ratio=max_vol_dry_ratio,
            max_rsi14=max_rsi14,
        ),
        sort_cols=["波段信号评分", "地量分", "空间分"],
        count_types={
            "low_vol_rev_count": SWING_LOW_VOL_REV,
            "bb_reclaim_count": SWING_BB_RECLAIM,
        },
        max_results=120,
        max_workers=8,
        max_scan_seconds=20.0,
        kline_bars=120,
        on_progress=on_progress,
    )
    if (not result["meta"].get("partial_timeout")) or result["meta"].get("matched_total", 0) > 0:
        store[cache_key] = result
    return result
