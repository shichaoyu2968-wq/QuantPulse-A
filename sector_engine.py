"""Vectorized full A-share cross-sectional scoring & 30-sector aggregation engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from data_loader import (
    STANDARD_INDUSTRIES_30,
    attach_industry_to_snapshot,
    get_industry_mapping,
    get_market_snapshot,
)

SECTOR_FACTOR_SPECS: list[dict[str, Any]] = [
    {
        "key": "momentum",
        "col": "趋势动量分",
        "name": "趋势动量",
        "weight": 0.35,
        "desc": "综合当日涨跌幅（35%）、60日涨跌幅（40%）与年初至今涨跌幅（25%）的全市场分位数排名。",
    },
    {
        "key": "volume_price",
        "col": "量价活跃分",
        "name": "量价活跃度",
        "weight": 0.25,
        "desc": "融合量比与换手率活跃度及涨跌方向确认：放量上涨显著加分、放量下跌严厉扣分，兼顾健康流动性。",
    },
    {
        "key": "valuation",
        "col": "估值性价比分",
        "name": "估值性价比",
        "weight": 0.20,
        "desc": "基于动态市盈率（PE）与市净率（PB）分位数逆序打分，剔除亏损负值与极端高估异常值干扰。",
    },
    {
        "key": "stability",
        "col": "波动稳健分",
        "name": "波动稳健度",
        "weight": 0.20,
        "desc": "偏好日内振幅适中（约 2% 附近）且避免单日暴跌与中期深幅回撤的稳健标的。",
    },
]

HIGH_SCORE_THRESHOLD: float = 70.0


def classify_cross_section_score(score: float) -> str:
    """Map a 0-100 score to the unified 5-tier Chinese bullish/bearish rating."""
    if score is None or not math.isfinite(float(score)):
        return "中性观望"
    val = float(score)
    if val >= 80.0:
        return "强烈看涨"
    if val >= 65.0:
        return "偏多看涨"
    if val >= 45.0:
        return "中性观望"
    if val >= 30.0:
        return "偏空谨慎"
    return "明显看跌"


def _vectorized_rating(scores: pd.Series) -> pd.Series:
    vals = pd.to_numeric(scores, errors="coerce").to_numpy(dtype=float)
    conditions = [
        vals >= 80.0,
        vals >= 65.0,
        vals >= 45.0,
        vals >= 30.0,
    ]
    choices = ["强烈看涨", "偏多看涨", "中性观望", "偏空谨慎"]
    labels = np.select(conditions, choices, default="明显看跌")
    labels = np.where(np.isfinite(vals), labels, "中性观望")
    return pd.Series(labels, index=scores.index, dtype="object")


def _extract_numeric(df: pd.DataFrame, candidates: tuple[str, ...]) -> tuple[pd.Series, bool]:
    """Return first available numeric Series from candidate column names and validity flag."""
    for col in candidates:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if s.notna().any():
                return s.astype(float), True
    return pd.Series(np.nan, index=df.index, dtype=float), False


def _pct_rank_score(
    series: pd.Series,
    ascending: bool = True,
    fill_value: float = 50.0,
) -> pd.Series:
    """Vectorized cross-sectional percentile rank mapped cleanly onto [0, 100]."""
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if not clean.notna().any():
        return pd.Series(fill_value, index=series.index, dtype=float)
    ranked = clean.rank(pct=True, ascending=ascending, method="average") * 100.0
    return ranked.fillna(fill_value).clip(0.0, 100.0)


def _weighted_blend(
    parts: list[tuple[pd.Series, float, bool]],
    index: pd.Index,
    default_value: float = 50.0,
) -> pd.Series:
    """Blend available sub-factor score Series with automatic weight renormalization."""
    active = [(s, w) for s, w, ok in parts if ok and w > 0]
    if not active:
        return pd.Series(default_value, index=index, dtype=float)
    total_w = sum(w for _, w in active)
    acc = pd.Series(0.0, index=index, dtype=float)
    for s, w in active:
        acc = acc + s.fillna(default_value) * (w / total_w)
    return acc.clip(0.0, 100.0)


def _score_valuation_ratio(
    series: pd.Series,
    upper_bound: float,
    neg_penalty: float,
    extreme_penalty: float,
    missing_score: float = 45.0,
) -> pd.Series:
    """Score PE or PB cross-sectionally: lower positive ratio -> higher score, filtering negatives/extremes."""
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = (clean > 0.0) & (clean <= upper_bound)

    out = pd.Series(missing_score, index=series.index, dtype=float)
    if valid_mask.any():
        # Map valid profitable range onto [25, 100] so profitable stocks outscore loss-making firms
        valid_rank = clean.where(valid_mask).rank(pct=True, ascending=False, method="average")
        out = out.where(~valid_mask, 25.0 + 75.0 * valid_rank)

    out = out.where(~(clean <= 0.0), neg_penalty)
    out = out.where(~(clean > upper_bound), extreme_penalty)
    return out.clip(0.0, 100.0)


def score_market_cross_section(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    """Score every A-share stock (0-100) using purely vectorized cross-sectional percentile ranks.

    Dimensions:
      1. 趋势动量 (35%): 涨跌幅 + 60日涨跌幅 + 年初至今涨跌幅
      2. 量价活跃度 (25%): 量比 + 换手率方向确认（放量上涨加分、放量下跌扣分）
      3. 估值性价比 (20%): 动态市盈率 + 市净率（剔除负值及极端异常值）
      4. 波动稳健度 (20%): 振幅适中度 + 非极端暴跌稳健性

    Automatically degrades gracefully when any optional field is absent from the snapshot.
    """
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame()

    df = snapshot_df.copy()
    idx = df.index

    pct, has_pct = _extract_numeric(df, ("涨跌幅",))
    ret60, has_ret60 = _extract_numeric(df, ("60日涨跌幅",))
    ret_ytd, has_ret_ytd = _extract_numeric(df, ("年初至今涨跌幅",))
    vol_ratio, has_vol_ratio = _extract_numeric(df, ("量比",))
    turnover, has_turnover = _extract_numeric(df, ("换手率",))
    amp, has_amp = _extract_numeric(df, ("振幅",))
    pe, has_pe = _extract_numeric(df, ("市盈率-动态", "市盈率"))
    pb, has_pb = _extract_numeric(df, ("市净率",))
    mcap_yuan, has_mcap = _extract_numeric(df, ("总市值",))

    degraded_fields: list[str] = []
    for label, ok in (
        ("60日涨跌幅", has_ret60),
        ("年初至今涨跌幅", has_ret_ytd),
        ("量比", has_vol_ratio),
        ("换手率", has_turnover),
        ("振幅", has_amp),
        ("市盈率", has_pe),
        ("市净率", has_pb),
        ("总市值", has_mcap),
    ):
        if not ok:
            degraded_fields.append(label)

    # -----------------------------------------------------------------------
    # 1) 趋势动量 (35%): daily return + 60D return + YTD return
    # -----------------------------------------------------------------------
    mom_daily = _pct_rank_score(pct, ascending=True) if has_pct else pd.Series(50.0, index=idx)
    mom_60d = _pct_rank_score(ret60, ascending=True) if has_ret60 else pd.Series(50.0, index=idx)
    mom_ytd = _pct_rank_score(ret_ytd, ascending=True) if has_ret_ytd else pd.Series(50.0, index=idx)
    momentum_score = _weighted_blend(
        [
            (mom_daily, 0.35, has_pct),
            (mom_60d, 0.40, has_ret60),
            (mom_ytd, 0.25, has_ret_ytd),
        ],
        index=idx,
    )

    # -----------------------------------------------------------------------
    # 2) 量价活跃度 (25%): volume ratio & turnover with directional confirmation
    #    放量上涨加分、放量下跌扣分
    # -----------------------------------------------------------------------
    vr_pos = vol_ratio.where(vol_ratio > 0.0) if has_vol_ratio else pd.Series(np.nan, index=idx)
    tr_pos = turnover.where(turnover > 0.0) if has_turnover else pd.Series(np.nan, index=idx)
    has_vr_pos = bool(vr_pos.notna().any())
    has_tr_pos = bool(tr_pos.notna().any())

    activity_pct = _weighted_blend(
        [
            (_pct_rank_score(vr_pos, ascending=True), 0.55, has_vr_pos),
            (_pct_rank_score(tr_pos, ascending=True), 0.45, has_tr_pos),
        ],
        index=idx,
        default_value=50.0,
    )
    activity_strength = (activity_pct / 100.0).clip(0.0, 1.0)
    healthy_liquidity = (100.0 - (activity_pct - 65.0).abs() * 1.15).clip(20.0, 100.0)

    if has_pct and (has_vr_pos or has_tr_pos):
        # Smooth directional sign in (-1, 1); high activity amplifies gains on up days & penalties on down days
        dir_sign = pd.Series(np.tanh(pct.fillna(0.0).to_numpy(dtype=float) / 2.5), index=idx)
        signed_vp = dir_sign * (0.35 + 0.65 * activity_strength)
        vp_dir_score = _pct_rank_score(signed_vp, ascending=True)
        volume_price_score = (0.80 * vp_dir_score + 0.20 * healthy_liquidity).clip(0.0, 100.0)
    elif has_vr_pos or has_tr_pos:
        volume_price_score = healthy_liquidity
    elif has_pct:
        volume_price_score = mom_daily
    else:
        volume_price_score = pd.Series(50.0, index=idx, dtype=float)

    # -----------------------------------------------------------------------
    # 3) 估值性价比 (20%): PE & PB lower reasonable range -> higher score
    # -----------------------------------------------------------------------
    pe_score = (
        _score_valuation_ratio(pe, upper_bound=300.0, neg_penalty=18.0, extreme_penalty=20.0)
        if has_pe
        else pd.Series(50.0, index=idx, dtype=float)
    )
    pb_score = (
        _score_valuation_ratio(pb, upper_bound=30.0, neg_penalty=15.0, extreme_penalty=20.0)
        if has_pb
        else pd.Series(50.0, index=idx, dtype=float)
    )
    valuation_score = _weighted_blend(
        [
            (pe_score, 0.55, has_pe),
            (pb_score, 0.45, has_pb),
        ],
        index=idx,
    )

    # -----------------------------------------------------------------------
    # 4) 波动稳健度 (20%): moderate amplitude + crash avoidance
    # -----------------------------------------------------------------------
    if has_amp:
        # Target healthy daily amplitude around 2.0%; penalize suspended (0%) and extreme spikes
        amp_dist = (amp - 2.0).abs()
        amp_dist = amp_dist.where(amp > 0.0, 6.0)
        amp_score = _pct_rank_score(amp_dist, ascending=False)
    else:
        amp_score = pd.Series(50.0, index=idx, dtype=float)

    if has_pct:
        daily_drop = (-pct.clip(upper=0.0)).fillna(0.0)
        if has_ret60:
            med_drop = (-ret60.clip(upper=0.0)).fillna(0.0)
            crash_severity = daily_drop + 0.15 * med_drop
        else:
            crash_severity = daily_drop
        no_crash_score = pd.Series(
            100.0 * np.exp(-crash_severity.to_numpy(dtype=float) / 4.5),
            index=idx,
            dtype=float,
        ).clip(0.0, 100.0)
    else:
        no_crash_score = pd.Series(50.0, index=idx, dtype=float)

    stability_score = _weighted_blend(
        [
            (amp_score, 0.55, has_amp),
            (no_crash_score, 0.45, has_pct),
        ],
        index=idx,
    )

    # -----------------------------------------------------------------------
    # Composite 0-100 Score & Rating
    # -----------------------------------------------------------------------
    composite = (
        0.35 * momentum_score
        + 0.25 * volume_price_score
        + 0.20 * valuation_score
        + 0.20 * stability_score
    ).clip(0.0, 100.0)

    df["趋势动量分"] = momentum_score.round(1)
    df["量价活跃分"] = volume_price_score.round(1)
    df["估值性价比分"] = valuation_score.round(1)
    df["波动稳健分"] = stability_score.round(1)
    df["综合评分"] = composite.round(1)
    df["多空评级"] = _vectorized_rating(df["综合评分"])
    df["总市值(亿)"] = (mcap_yuan / 1e8).round(2) if has_mcap else np.nan

    # Sort globally by composite score descending (tie-break: daily return desc, turnover desc)
    sort_cols = ["综合评分"]
    sort_asc = [False]
    if "涨跌幅" in df.columns:
        sort_cols.append("涨跌幅")
        sort_asc.append(False)
    if "成交额" in df.columns:
        sort_cols.append("成交额")
        sort_asc.append(False)

    df = df.sort_values(by=sort_cols, ascending=sort_asc, na_position="last").reset_index(drop=True)
    df["全市场排名"] = np.arange(1, len(df) + 1, dtype=int)

    if "大类行业" in df.columns:
        df["行业内排名"] = df.groupby("大类行业", sort=False).cumcount() + 1

    df.attrs.update(snapshot_df.attrs)
    df.attrs["degraded_fields"] = degraded_fields
    df.attrs["has_mcap"] = has_mcap
    return df


def aggregate_sector_scores(
    scored_df: pd.DataFrame,
    weighting: str = "equal",
) -> pd.DataFrame:
    """Aggregate scored A-share stocks into all 30 standardized major industries.

    Parameters
    ----------
    scored_df : DataFrame returned by `score_market_cross_section` (with `大类行业` column).
    weighting : `"equal"` (等权平均分) or `"mcap"` (总市值加权分).

    Returns
    -------
    DataFrame with 30 rows sorted descending by `行业综合评分`.
    """
    use_mcap = weighting == "mcap"
    grouped = {name: grp for name, grp in scored_df.groupby("大类行业", sort=False)} if not scored_df.empty else {}

    rows: list[dict[str, Any]] = []
    for industry in STANDARD_INDUSTRIES_30:
        grp = grouped.get(industry)
        if grp is None or grp.empty:
            rows.append(
                {
                    "大类行业": industry,
                    "成分股数量": 0,
                    "等权综合评分": 0.0,
                    "市值加权评分": 0.0,
                    "行业综合评分": 0.0,
                    "行业评级": "中性观望",
                    "平均涨跌幅": 0.0,
                    "高分股数": 0,
                    "高分股占比": 0.0,
                    "上涨家数": 0,
                    "下跌家数": 0,
                    "上涨占比": 0.0,
                    "行业总市值(亿)": 0.0,
                    "动量均分": 0.0,
                    "量价均分": 0.0,
                    "估值均分": 0.0,
                    "稳健均分": 0.0,
                    "最高分代码": "",
                    "最高分名称": "--",
                    "最高分得分": 0.0,
                    "最高分龙头": "--",
                    "领涨代码": "",
                    "领涨名称": "--",
                    "领涨涨幅": 0.0,
                    "领涨标的": "--",
                }
            )
            continue

        count = int(len(grp))
        scores = pd.to_numeric(grp["综合评分"], errors="coerce").fillna(50.0)
        eq_score = float(scores.mean())

        mcap_vals = pd.to_numeric(grp["总市值"], errors="coerce") if "总市值" in grp.columns else pd.Series(np.nan, index=grp.index)
        pos_mcap_mask = mcap_vals.notna() & (mcap_vals > 0.0)
        if pos_mcap_mask.any():
            w_arr = mcap_vals[pos_mcap_mask].to_numpy(dtype=float)
            s_arr = scores[pos_mcap_mask].to_numpy(dtype=float)
            mcap_score = float(np.average(s_arr, weights=w_arr))
            total_mcap_yi = float(w_arr.sum() / 1e8)
        else:
            mcap_score = eq_score
            total_mcap_yi = 0.0

        active_score = mcap_score if use_mcap else eq_score

        pct_vals = pd.to_numeric(grp["涨跌幅"], errors="coerce") if "涨跌幅" in grp.columns else pd.Series(np.nan, index=grp.index)
        valid_pct = pct_vals.dropna()
        avg_pct = float(valid_pct.mean()) if not valid_pct.empty else 0.0
        up_cnt = int((valid_pct > 0.0).sum())
        down_cnt = int((valid_pct < 0.0).sum())
        up_ratio = float(up_cnt / len(valid_pct) * 100.0) if len(valid_pct) > 0 else 0.0

        high_cnt = int((scores >= HIGH_SCORE_THRESHOLD).sum())
        high_ratio = float(high_cnt / count * 100.0) if count > 0 else 0.0

        # Highest-scoring leader (grp is already sorted descending by 综合评分)
        top_score_row = grp.iloc[0]
        top_code = str(top_score_row["代码"])
        top_name = str(top_score_row["名称"])
        top_sc = float(top_score_row["综合评分"])
        top_leader_str = f"{top_name} ({top_code}) · {top_sc:.1f}分"

        # Top daily gainer in the sector
        if not valid_pct.empty:
            top_gain_idx = valid_pct.idxmax()
            top_gain_row = grp.loc[top_gain_idx]
            gain_code = str(top_gain_row["代码"])
            gain_name = str(top_gain_row["名称"])
            gain_pct = float(top_gain_row["涨跌幅"])
            gain_sign = "+" if gain_pct > 0 else ""
            top_gainer_str = f"{gain_name} ({gain_code}) · {gain_sign}{gain_pct:.2f}%"
        else:
            gain_code, gain_name, gain_pct, top_gainer_str = "", "--", 0.0, "--"

        rows.append(
            {
                "大类行业": industry,
                "成分股数量": count,
                "等权综合评分": round(eq_score, 1),
                "市值加权评分": round(mcap_score, 1),
                "行业综合评分": round(active_score, 1),
                "行业评级": classify_cross_section_score(active_score),
                "平均涨跌幅": round(avg_pct, 2),
                "高分股数": high_cnt,
                "高分股占比": round(high_ratio, 1),
                "上涨家数": up_cnt,
                "下跌家数": down_cnt,
                "上涨占比": round(up_ratio, 1),
                "行业总市值(亿)": round(total_mcap_yi, 1),
                "动量均分": round(float(grp["趋势动量分"].mean()), 1),
                "量价均分": round(float(grp["量价活跃分"].mean()), 1),
                "估值均分": round(float(grp["估值性价比分"].mean()), 1),
                "稳健均分": round(float(grp["波动稳健分"].mean()), 1),
                "最高分代码": top_code,
                "最高分名称": top_name,
                "最高分得分": round(top_sc, 1),
                "最高分龙头": top_leader_str,
                "领涨代码": gain_code,
                "领涨名称": gain_name,
                "领涨涨幅": round(gain_pct, 2),
                "领涨标的": top_gainer_str,
            }
        )

    sector_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["行业综合评分", "平均涨跌幅", "成分股数量"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )
    sector_df.insert(0, "排名", np.arange(1, len(sector_df) + 1, dtype=int))
    return sector_df


def build_industry_panorama(
    weighting: str = "equal",
    snapshot_df: pd.DataFrame | None = None,
    industry_map_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """End-to-end vectorized pipeline: snapshot + 30-sector Left Join -> stock & sector scores.

    Strictly guarantees:
      sum(sectors_df["成分股数量"]) == len(stocks_df) == len(unique snapshot stocks).
    """
    snap = snapshot_df if snapshot_df is not None else get_market_snapshot()
    imap = industry_map_df if industry_map_df is not None else get_industry_mapping()

    merged_df = attach_industry_to_snapshot(snap, imap)
    stocks_df = score_market_cross_section(merged_df)
    sectors_df = aggregate_sector_scores(stocks_df, weighting=weighting)

    non_empty_sectors = sectors_df.loc[sectors_df["成分股数量"] > 0]
    strongest = non_empty_sectors.iloc[0].to_dict() if not non_empty_sectors.empty else {}
    weakest = non_empty_sectors.iloc[-1].to_dict() if not non_empty_sectors.empty else {}

    meta = {
        "total_stocks": int(len(stocks_df)),
        "sector_count": int(len(sectors_df)),
        "sum_sector_stocks": int(sectors_df["成分股数量"].sum()),
        "matched_count": int(merged_df.attrs.get("matched_count", 0)),
        "fallback_count": int(merged_df.attrs.get("fallback_count", 0)),
        "high_score_count": int((stocks_df["综合评分"] >= HIGH_SCORE_THRESHOLD).sum()) if not stocks_df.empty else 0,
        "market_avg_score": round(float(stocks_df["综合评分"].mean()), 1) if not stocks_df.empty else 0.0,
        "market_avg_pct": round(float(pd.to_numeric(stocks_df["涨跌幅"], errors="coerce").mean()), 2)
        if not stocks_df.empty and "涨跌幅" in stocks_df.columns
        else 0.0,
        "strongest_sector": strongest,
        "weakest_sector": weakest,
        "weighting": weighting,
        "snapshot_source": str(merged_df.attrs.get("source", "AkShare 全市场快照")),
        "industry_source": str(merged_df.attrs.get("industry_source", "AkShare 行业映射")),
        "updated_at": str(merged_df.attrs.get("updated_at", "--")),
        "degraded_fields": list(stocks_df.attrs.get("degraded_fields", [])),
        "has_mcap": bool(stocks_df.attrs.get("has_mcap", False)),
    }

    return {
        "stocks_df": stocks_df,
        "sectors_df": sectors_df,
        "meta": meta,
    }
