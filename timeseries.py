"""Quantitative time-series diagnostics and GARCH(1,1) volatility forecasting."""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.tsa.stattools import adfuller

TRADING_DAYS_PER_YEAR = 252
DEFAULT_FORECAST_HORIZON = 5


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """Compute chronological daily log returns indexed by trading date."""
    if df is None or df.empty or "close" not in df.columns:
        raise ValueError("行情数据为空或缺少收盘价列，无法计算对数收益率。")

    work = df.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work = work.dropna(subset=["date"]).sort_values("date")
        index = pd.DatetimeIndex(work["date"])
    else:
        index = work.index

    close = pd.to_numeric(work["close"], errors="coerce")
    valid_mask = close.notna() & (close > 0)
    close = close.loc[valid_mask]
    index = index[valid_mask.to_numpy()]

    log_ret = np.log(close / close.shift(1))
    series = pd.Series(log_ret.to_numpy(dtype=float), index=index, name="log_return").dropna()
    if len(series) < 20:
        raise ValueError("有效对数收益率样本不足 20 个交易日，无法开展时间序列检验。")
    return series


def run_adf_test(log_returns: pd.Series) -> dict[str, Any]:
    """Run Augmented Dickey-Fuller (ADF) stationarity test on log returns."""
    vals = pd.to_numeric(log_returns, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) < 20 or np.std(vals, ddof=1) == 0:
        raise ValueError("有效样本不足或序列为常数，无法执行 ADF 平稳性检验。")

    supports_result_obj = "result_object" in inspect.signature(adfuller).parameters
    if supports_result_obj:
        res = adfuller(vals, autolag="AIC", result_object=True)
        statistic = float(res.statistic)
        pvalue = float(res.pvalue)
        used_lag = int(res.lags)
        nobs = int(res.nobs)
        crit_values = {str(k): float(v) for k, v in res.critical_values.items()}
    else:
        statistic_raw, pvalue_raw, used_lag_raw, nobs_raw, crit_raw, _ = adfuller(vals, autolag="AIC")
        statistic = float(statistic_raw)
        pvalue = float(pvalue_raw)
        used_lag = int(used_lag_raw)
        nobs = int(nobs_raw)
        crit_values = {str(k): float(v) for k, v in crit_raw.items()}

    is_stationary = bool(pvalue < 0.05)
    if pvalue < 0.01:
        conclusion = "强平稳 (p < 0.01)"
    elif pvalue < 0.05:
        conclusion = "平稳 (p < 0.05)"
    else:
        conclusion = "非平稳 (p ≥ 0.05)"

    return {
        "statistic": statistic,
        "pvalue": pvalue,
        "used_lag": used_lag,
        "nobs": nobs,
        "critical_values": crit_values,
        "is_stationary": is_stationary,
        "conclusion": conclusion,
    }


def compute_distribution_stats(log_returns: pd.Series) -> dict[str, Any]:
    """Compute mean, std, skewness, excess kurtosis, Jarque-Bera test, and normal fit."""
    vals = pd.to_numeric(log_returns, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) < 10:
        raise ValueError("有效样本不足，无法计算收益率分布统计量。")

    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1))
    skewness = float(stats.skew(vals, bias=False))
    excess_kurtosis = float(stats.kurtosis(vals, fisher=True, bias=False))
    jb_res = stats.jarque_bera(vals)
    jb_stat = float(jb_res.statistic)
    jb_pvalue = float(jb_res.pvalue)

    vals_pct = vals * 100.0
    mean_pct = mean_val * 100.0
    std_pct = std_val * 100.0

    x_min = float(np.min(vals_pct))
    x_max = float(np.max(vals_pct))
    pad = max(0.5, (x_max - x_min) * 0.08)
    normal_x = np.linspace(x_min - pad, x_max + pad, 240)
    normal_pdf = (
        stats.norm.pdf(normal_x, loc=mean_pct, scale=std_pct)
        if std_pct > 0
        else np.zeros_like(normal_x)
    )

    if skewness > 0.2:
        skew_label = "右偏（正偏）"
    elif skewness < -0.2:
        skew_label = "左偏（负偏）"
    else:
        skew_label = "近似对称"

    if excess_kurtosis > 0.5:
        kurt_label = "尖峰厚尾"
    elif excess_kurtosis < -0.5:
        kurt_label = "低峰薄尾"
    else:
        kurt_label = "接近正态峰度"

    return {
        "count": int(len(vals)),
        "mean": mean_val,
        "std": std_val,
        "mean_pct": mean_pct,
        "std_pct": std_pct,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "kurtosis_pearson": excess_kurtosis + 3.0,
        "skew_label": skew_label,
        "kurt_label": kurt_label,
        "jb_stat": jb_stat,
        "jb_pvalue": jb_pvalue,
        "returns_pct": vals_pct,
        "normal_x": normal_x,
        "normal_pdf": normal_pdf,
    }


def compute_hurst_exponent(log_returns: pd.Series) -> dict[str, Any]:
    """Estimate Hurst exponent via Rescaled Range (R/S) analysis on log returns."""
    vals = pd.to_numeric(log_returns, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(vals)
    if n < 32:
        return {
            "hurst": float("nan"),
            "regime": "样本不足",
            "windows_used": 0,
        }

    min_window = 8
    max_window = max(min_window + 2, n // 2)
    candidate_windows = np.unique(
        np.round(np.geomspace(min_window, max_window, num=12)).astype(int)
    )

    log_sizes: list[float] = []
    log_rs_vals: list[float] = []

    for w in candidate_windows:
        n_chunks = n // int(w)
        if n_chunks < 2:
            continue
        rs_chunk_list: list[float] = []
        for idx in range(n_chunks):
            chunk = vals[idx * int(w) : (idx + 1) * int(w)]
            std_c = float(np.std(chunk, ddof=1))
            if not np.isfinite(std_c) or std_c <= 1e-12:
                continue
            deviates = np.cumsum(chunk - float(np.mean(chunk)))
            r_range = float(np.max(deviates) - np.min(deviates))
            if r_range > 0:
                rs_chunk_list.append(r_range / std_c)
        if rs_chunk_list:
            log_sizes.append(float(np.log(w)))
            log_rs_vals.append(float(np.log(np.mean(rs_chunk_list))))

    if len(log_sizes) < 3:
        return {
            "hurst": float("nan"),
            "regime": "无法估计",
            "windows_used": len(log_sizes),
        }

    slope, _ = np.polyfit(log_sizes, log_rs_vals, 1)
    hurst = float(np.clip(slope, 0.0, 1.0))

    if hurst > 0.55:
        regime = "趋势持续性 (H > 0.55)"
    elif hurst < 0.45:
        regime = "均值回归特征 (H < 0.45)"
    else:
        regime = "近似随机游走 (H ≈ 0.50)"

    return {
        "hurst": hurst,
        "regime": regime,
        "windows_used": len(log_sizes),
    }


def fit_garch_11(
    log_returns: pd.Series,
    horizon: int = DEFAULT_FORECAST_HORIZON,
    dist: str = "normal",
) -> dict[str, Any]:
    """Fit GARCH(1,1) on scaled percentage log returns (* 100) and forecast volatility.

    Returns a structured dict with convergence status, historical conditional
    volatility, 5-day forecast series, and model diagnostics. Never raises on
    numerical non-convergence; instead captures the error cleanly.
    """
    clean = pd.to_numeric(log_returns, errors="coerce").dropna()
    if len(clean) < 40:
        return {
            "converged": False,
            "error": "有效交易日样本不足 40 天，暂无法稳定拟合 GARCH(1,1) 模型。",
        }

    # Scale log returns by 100 (%) to improve numerical stability and optimizer convergence
    ret_pct = clean * 100.0
    if float(ret_pct.std(ddof=1)) <= 1e-8:
        return {
            "converged": False,
            "error": "收益率序列波动率接近 0，无法拟合 GARCH(1,1) 模型。",
        }

    # Attempt primary specification first, then safe fallbacks if optimizer struggles
    attempts: list[tuple[str, str, dict[str, Any]]] = [
        ("Constant", dist, {"maxiter": 500}),
        ("Zero", dist, {"maxiter": 800}),
    ]
    if dist == "normal":
        attempts.append(("Constant", "t", {"maxiter": 800}))

    fitted_res = None
    used_mean = "Constant"
    used_dist = dist
    last_error = ""

    for mean_spec, dist_spec, fit_opts in attempts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = arch_model(
                    ret_pct,
                    mean=mean_spec,
                    vol="GARCH",
                    p=1,
                    q=1,
                    dist=dist_spec,
                    rescale=False,
                )
                res = model.fit(disp="off", show_warning=False, options=fit_opts)

            cond_vol = pd.Series(res.conditional_volatility, index=clean.index, dtype=float)
            if (
                int(res.convergence_flag) == 0
                and np.all(np.isfinite(cond_vol.to_numpy(dtype=float)))
                and np.all(cond_vol.to_numpy(dtype=float) >= 0)
            ):
                fitted_res = res
                used_mean = mean_spec
                used_dist = dist_spec
                break
            # Keep best non-divergent attempt as fallback if strict flag != 0
            if fitted_res is None and np.all(np.isfinite(cond_vol.to_numpy(dtype=float))):
                fitted_res = res
                used_mean = mean_spec
                used_dist = dist_spec
            last_error = f"优化器收敛标记={res.convergence_flag}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

    if fitted_res is None:
        return {
            "converged": False,
            "error": f"GARCH(1,1) 模型拟合未收敛（{last_error or '未知数值异常'}）。",
        }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast_obj = fitted_res.forecast(horizon=horizon, reindex=False)

        var_forecast = np.maximum(forecast_obj.variance.iloc[-1].to_numpy(dtype=float), 0.0)
        fc_daily_vol_pct = np.sqrt(var_forecast)
        if not np.all(np.isfinite(fc_daily_vol_pct)):
            return {
                "converged": False,
                "error": "GARCH(1,1) 预测方差出现无效数值，请尝试切换样本区间或残差分布。",
            }

        hist_daily_vol_pct = pd.Series(
            fitted_res.conditional_volatility.to_numpy(dtype=float),
            index=clean.index,
            name="cond_vol_daily_pct",
        )
        ann_factor = float(np.sqrt(TRADING_DAYS_PER_YEAR))
        hist_ann_vol_pct = hist_daily_vol_pct * ann_factor
        fc_ann_vol_pct = fc_daily_vol_pct * ann_factor

        last_date = pd.Timestamp(clean.index[-1])
        fc_dates = pd.bdate_range(start=last_date + pd.offsets.BDay(1), periods=horizon)
        forecast_df = pd.DataFrame(
            {
                "step": [f"T+{i}" for i in range(1, horizon + 1)],
                "date": fc_dates,
                "vol_daily_pct": fc_daily_vol_pct,
                "vol_ann_pct": fc_ann_vol_pct,
            }
        )

        params = {str(k): float(v) for k, v in fitted_res.params.items()}
        omega = params.get("omega", float("nan"))
        alpha = params.get("alpha[1]", float("nan"))
        beta = params.get("beta[1]", float("nan"))
        persistence = alpha + beta if np.isfinite(alpha) and np.isfinite(beta) else float("nan")

        if np.isfinite(omega) and np.isfinite(persistence) and omega > 0 and persistence < 1.0:
            uncond_daily_vol_pct = float(np.sqrt(omega / (1.0 - persistence)))
            uncond_ann_vol_pct = uncond_daily_vol_pct * ann_factor
        else:
            uncond_daily_vol_pct = float("nan")
            uncond_ann_vol_pct = float("nan")

        return {
            "converged": True,
            "strict_converged": int(fitted_res.convergence_flag) == 0,
            "convergence_flag": int(fitted_res.convergence_flag),
            "mean_spec": used_mean,
            "dist_spec": used_dist,
            "params": params,
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "persistence": persistence,
            "aic": float(fitted_res.aic),
            "bic": float(fitted_res.bic),
            "loglikelihood": float(fitted_res.loglikelihood),
            "hist_dates": clean.index,
            "hist_daily_vol_pct": hist_daily_vol_pct,
            "hist_ann_vol_pct": hist_ann_vol_pct,
            "uncond_daily_vol_pct": uncond_daily_vol_pct,
            "uncond_ann_vol_pct": uncond_ann_vol_pct,
            "forecast_df": forecast_df,
        }
    except Exception as exc:
        return {
            "converged": False,
            "error": f"GARCH(1,1) 预测阶段发生异常：{type(exc).__name__}: {exc}",
        }


def analyze_time_series(
    df: pd.DataFrame,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    garch_dist: str = "normal",
) -> dict[str, Any]:
    """Run complete log-return diagnostics: ADF, distribution stats, Hurst, and GARCH(1,1)."""
    log_returns = compute_log_returns(df)
    adf = run_adf_test(log_returns)
    dist_stats = compute_distribution_stats(log_returns)
    hurst = compute_hurst_exponent(log_returns)
    garch = fit_garch_11(log_returns, horizon=forecast_horizon, dist=garch_dist)

    return {
        "log_returns": log_returns,
        "adf": adf,
        "dist": dist_stats,
        "hurst": hurst,
        "garch": garch,
    }
