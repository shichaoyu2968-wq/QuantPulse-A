from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING, Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_loader import (
    DEFAULT_STOCK_POOL,
    DEFAULT_WATCHLIST_CODES,
    ETF_OPTION_UNDERLYINGS,
    KNOWN_STOCK_NAMES,
    fetch_etf_option_chain,
    fetch_etf_option_expiries,
    fetch_stock_daily,
    fetch_stocks_daily_concurrent,
    get_industry_mapping,
    get_market_snapshot,
    get_stock_list,
    get_stock_short_name,
    load_watchlist,
    normalize_a_share_code,
    save_watchlist,
)
from scanner import (
    BaseAnomalyRule,
    DEFAULT_HORIZONS,
    MacdGoldenCrossRule,
    VolatilityBreakoutRule,
    VolumeBreakoutRule,
    run_event_study,
)
from technical import add_technical_indicators, calculate_risk_metrics

if TYPE_CHECKING:
    from options_engine import BlackScholesModel, OptionType

APP_NAME = "QuantPulse-A"
APP_TAGLINE = "A-SHARE QUANTITATIVE TERMINAL"

MENU_STOCK_PROFILE = "📈 个股量价与风险画像"
MENU_WATCHLIST = "⭐ 我的自选池"
MENU_SCORING_MODEL = "🏆 股票综合评价模型"
MENU_POOL_MONITOR = "🔍 股票池异动监测"
MENU_TIMESERIES_LAB = "📊 时间序列实验室"
MENU_OPTIONS_SENTIMENT = "🎯 期权定价与情绪研判"
MENU_INDUSTRY_PANORAMA = "🏭 全市场行业全景"
MENU_SHORT_TERM = "🔥 策略选股"

MENU_ITEMS = [
    MENU_STOCK_PROFILE,
    MENU_WATCHLIST,
    MENU_SCORING_MODEL,
    MENU_POOL_MONITOR,
    MENU_TIMESERIES_LAB,
    MENU_OPTIONS_SENTIMENT,
    MENU_INDUSTRY_PANORAMA,
    MENU_SHORT_TERM,
]

RANGE_OPTIONS: dict[str, int] = {
    "近 1 年": 365,
    "近 6 个月": 180,
    "近 2 年": 730,
}

TS_RANGE_OPTIONS: dict[str, int] = {
    "近 1 年": 365,
    "近 2 年": 730,
    "近 3 年": 1095,
}

GARCH_DIST_OPTIONS: dict[str, str] = {
    "正态分布 (Normal)": "normal",
    "学生 t 分布 (Student-t)": "t",
}

OPTION_UNDERLYING_LABELS: dict[str, str] = {
    f"{cfg['name']} ({code})": code for code, cfg in ETF_OPTION_UNDERLYINGS.items()
}

PAGE_META = {
    MENU_STOCK_PROFILE: {
        "code": "MOD-01 · EQUITY PROFILE",
        "subtitle": "支持全 A 股代码/名称模糊搜索，实时刻画个股量价趋势、均线结构与核心风险指标。",
        "cards": [],
    },
    MENU_WATCHLIST: {
        "code": "MOD-00 · MY WATCHLIST",
        "subtitle": "基于全 A 股 5 分钟在线快照实时监控自选股最新价、涨跌幅与成交额，支持一键跳转个股详情。",
        "cards": [],
    },
    MENU_SCORING_MODEL: {
        "code": "MOD-05 · MULTI-FACTOR SCORING",
        "subtitle": "以「量能 > 价格」为核心，融合量能资金流(35%)、风险收益(20%)、时序波动(20%)、量价异动(15%)与价格反转(10%)的 5 维度定量评价体系。",
        "cards": [],
    },
    MENU_POOL_MONITOR: {
        "code": "MOD-02 · POOL MONITOR",
        "subtitle": "面向核心 A 股股票池的实时异动扫描、可拓展规则引擎与历史事件研究回测。",
        "cards": [],
    },
    MENU_TIMESERIES_LAB: {
        "code": "MOD-03 · TIME SERIES LAB",
        "subtitle": "对数收益率 ADF 平稳性检验、偏度/峰度分布拟合、Hurst 长记忆诊断与 GARCH(1,1) 波动率预测。",
        "cards": [],
    },
    MENU_OPTIONS_SENTIMENT: {
        "code": "MOD-04 · OPTIONS & SENTIMENT",
        "subtitle": "实时拉取上证50ETF/沪深300ETF 期权链，测算 PCR 市场情绪、隐含波动率微笑曲线与交互式 BSM 定价。",
        "cards": [],
    },
    MENU_INDUSTRY_PANORAMA: {
        "code": "MOD-06 · INDUSTRY PANORAMA",
        "subtitle": "全 A 股 30 大类行业 100% 全覆盖，基于全市场截面数据极速向量化评分、板块排序与成分股明细钻取。",
        "cards": [],
    },
    MENU_SHORT_TERM: {
        "code": "MOD-07 · STRATEGY SCREENER",
        "subtitle": "集成「突破选股（横盘放量/回踩）」「超短选股（一夜持股·尾盘冰点低吸）」「波段选股（1周–1月·地量反转/下轨企稳）」三大实证量化策略，均采用独立信号评分与 90 日 K 线形态一键验证。",
        "cards": [],
    },
}


def inject_custom_css() -> None:
    """Inject concise custom CSS for a modern financial terminal aesthetic."""
    st.markdown(
        """
        <style>
        /* App canvas & typography */
        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.10), transparent 36%),
                radial-gradient(circle at 90% 10%, rgba(16, 185, 129, 0.06), transparent 32%),
                #0B111E;
            color: #E2E8F0;
        }

        [data-testid="stHeader"] {
            background: rgba(11, 17, 30, 0.80);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
        }

        [data-testid="stHeader"] button,
        [data-testid="collapsedControl"] {
            color: #CBD5E1;
        }

        .block-container {
            padding-top: 2.0rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #0B1220 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        [data-testid="stSidebar"] * {
            color: #CBD5E1;
        }

        .qp-brand {
            padding: 1rem 1.05rem;
            margin-bottom: 1.1rem;
            border-radius: 10px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(18, 35, 58, 0.85));
            border: 1px solid rgba(56, 189, 248, 0.25);
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
        }

        .qp-brand-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.35rem;
        }

        .qp-brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            color: #F8FAFC !important;
            margin: 0;
        }

        .qp-live-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.68rem;
            color: #34D399 !important;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.30);
            border-radius: 999px;
            padding: 0.12rem 0.5rem;
        }

        .qp-live-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #10B981;
            box-shadow: 0 0 8px #10B981;
            display: inline-block;
        }

        .qp-brand-sub {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.70rem;
            letter-spacing: 0.08em;
            color: #64748B !important;
        }

        .qp-nav-label {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.72rem;
            letter-spacing: 0.10em;
            color: #64748B !important;
            text-transform: uppercase;
            margin: 0.4rem 0 0.5rem 0.15rem;
        }

        /* Sidebar radio menu pills */
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
            gap: 0.45rem;
        }

        [data-testid="stSidebar"] .stRadio label {
            width: 100%;
            padding: 0.62rem 0.85rem;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.12);
            background: rgba(15, 23, 42, 0.55);
            transition: all 0.18s ease;
            cursor: pointer;
        }

        [data-testid="stSidebar"] .stRadio label:hover {
            border-color: rgba(56, 189, 248, 0.40);
            background: rgba(30, 41, 59, 0.75);
        }

        [data-testid="stSidebar"] .stRadio label:has(input:checked) {
            border-color: rgba(56, 189, 248, 0.75);
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.22), rgba(15, 23, 42, 0.75));
            box-shadow: inset 3px 0 0 #38BDF8;
        }

        [data-testid="stSidebar"] .stRadio label:has(input:checked) p {
            color: #F8FAFC !important;
            font-weight: 600;
        }

        .qp-sidebar-footer {
            margin-top: 1.5rem;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(148, 163, 184, 0.12);
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.72rem;
            color: #64748B !important;
            line-height: 1.6;
        }

        /* Page header & terminal cards */
        .qp-header-card {
            position: relative;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.1rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #132035 0%, #0F172A 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-top: 2px solid #38BDF8;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.35);
        }

        .qp-badge-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        }

        .qp-module-badge {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.74rem;
            letter-spacing: 0.08em;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 6px;
            padding: 0.18rem 0.55rem;
        }

        .qp-status-tag {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.72rem;
            color: #94A3B8;
        }

        .qp-page-title {
            font-size: 1.78rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.01em;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }

        .qp-page-subtitle {
            font-size: 0.94rem;
            color: #94A3B8;
            margin: 0;
            line-height: 1.5;
        }

        .qp-quote-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
            padding: 0.75rem 1.1rem;
            margin: 0.65rem 0 0.95rem 0;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.20);
        }

        .qp-quote-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.02em;
        }

        .qp-quote-meta {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.76rem;
            color: #94A3B8;
        }

        .qp-card-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }

        @media (max-width: 900px) {
            .qp-card-grid {
                grid-template-columns: 1fr;
            }
        }

        .qp-card {
            padding: 1.15rem 1.25rem;
            border-radius: 10px;
            background: linear-gradient(180deg, rgba(19, 32, 53, 0.90) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid rgba(148, 163, 184, 0.15);
            transition: border-color 0.18s ease, transform 0.18s ease;
        }

        .qp-card:hover {
            border-color: rgba(56, 189, 248, 0.45);
            transform: translateY(-2px);
        }

        .qp-card-label {
            font-size: 0.80rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: #94A3B8;
            margin-bottom: 0.45rem;
        }

        .qp-card-value {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.25rem;
            font-weight: 700;
            color: #38BDF8;
            margin-bottom: 0.4rem;
        }

        .qp-card-desc {
            font-size: 0.84rem;
            color: #CBD5E1;
            line-height: 1.45;
        }

        /* Streamlit KPI metric cards */
        [data-testid="stMetric"] {
            padding: 0.95rem 1.05rem;
            border-radius: 10px;
            background: linear-gradient(180deg, rgba(19, 32, 53, 0.92) 0%, rgba(15, 23, 42, 0.94) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.25);
            transition: border-color 0.18s ease;
        }

        [data-testid="stMetric"]:hover {
            border-color: rgba(56, 189, 248, 0.48);
        }

        [data-testid="stMetricLabel"] p {
            color: #94A3B8 !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }

        [data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace !important;
            font-variant-numeric: tabular-nums;
            font-size: 1.42rem !important;
            font-weight: 700 !important;
        }

        [data-testid="stMetricDelta"] {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace !important;
            font-size: 0.78rem !important;
        }

        /* Dark-theme input controls */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] label p {
            color: #CBD5E1 !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
        }

        [data-testid="stTextInput"] input {
            background-color: #0F172A !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 8px !important;
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace !important;
        }

        [data-testid="stTextInput"] input:focus {
            border-color: #38BDF8 !important;
            box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35) !important;
        }

        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #0F172A !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 8px !important;
        }

        [data-testid="stSelectbox"] div[data-baseweb="select"] span,
        [data-testid="stSelectbox"] div[data-baseweb="select"] svg,
        [data-testid="stMultiSelect"] div[data-baseweb="select"] span,
        [data-testid="stMultiSelect"] div[data-baseweb="select"] svg {
            color: #F8FAFC !important;
            fill: #94A3B8 !important;
        }

        [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
            background-color: #0F172A !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 8px !important;
        }

        [data-testid="stMultiSelect"] span[data-baseweb="tag"] {
            background: rgba(14, 165, 233, 0.18) !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            color: #E0F2FE !important;
        }

        .qp-rule-panel {
            padding: 0.9rem 1.05rem;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.65rem;
        }

        .qp-section-title {
            font-size: 1.04rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.02em;
            margin: 1.15rem 0 0.6rem 0;
            padding-left: 0.65rem;
            border-left: 3px solid #38BDF8;
        }

        [data-testid="stTabs"] button[role="tab"] p {
            color: #94A3B8 !important;
            font-weight: 600 !important;
        }

        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
            color: #38BDF8 !important;
        }

        div[data-testid="stRadio"] > div[role="radiogroup"] label p {
            color: #CBD5E1 !important;
        }

        [data-testid="stButton"] button {
            background: rgba(14, 165, 233, 0.14) !important;
            color: #E0F2FE !important;
            border: 1px solid rgba(56, 189, 248, 0.40) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.18s ease !important;
        }

        [data-testid="stButton"] button:hover {
            background: rgba(14, 165, 233, 0.26) !important;
            border-color: #38BDF8 !important;
            color: #FFFFFF !important;
        }

        [data-testid="stButton"] button[kind="primary"] {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.42), rgba(56, 189, 248, 0.28)) !important;
            border: 1px solid #38BDF8 !important;
            color: #FFFFFF !important;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.28) !important;
        }

        [data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.72) !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            border-radius: 10px !important;
        }

        [data-testid="stExpander"] summary p {
            color: #CBD5E1 !important;
            font-weight: 600 !important;
        }

        /* Streamlit st.info / st.error alerts tuned to terminal palette */
        [data-testid="stAlert"] [role="alert"],
        [data-testid="stNotification"] {
            background: rgba(14, 165, 233, 0.12) !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            border-radius: 10px !important;
            color: #E0F2FE !important;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] svg {
            color: #E0F2FE !important;
            fill: #38BDF8 !important;
            font-weight: 500;
        }

        /* Prominent stock hero header & watchlist board */
        .qp-stock-hero {
            padding: 1.15rem 1.45rem;
            border-radius: 12px;
            background: linear-gradient(135deg, rgba(19, 32, 53, 0.96) 0%, rgba(15, 23, 42, 0.96) 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            box-shadow: 0 10px 26px rgba(2, 6, 23, 0.34);
            margin: 0.45rem 0 0.85rem 0;
        }

        .qp-hero-main {
            display: flex;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.9rem;
            margin-bottom: 0.42rem;
        }

        .qp-hero-name {
            font-size: 1.85rem;
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: 0.02em;
            line-height: 1.2;
        }

        .qp-hero-code {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 1.05rem;
            font-weight: 600;
            color: #94A3B8;
        }

        .qp-hero-price {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.1;
        }

        .qp-chg-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.94rem;
            font-weight: 700;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }

        .qp-up-text { color: #F87171 !important; }
        .qp-down-text { color: #34D399 !important; }
        .qp-flat-text { color: #94A3B8 !important; }

        .qp-chg-pill-up {
            color: #FCA5A5 !important;
            background: rgba(239, 68, 68, 0.16);
            border: 1px solid rgba(239, 68, 68, 0.40);
        }

        .qp-chg-pill-down {
            color: #6EE7B7 !important;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.40);
        }

        .qp-chg-pill-flat {
            color: #CBD5E1 !important;
            background: rgba(148, 163, 184, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.30);
        }

        .qp-hero-meta {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.78rem;
            color: #94A3B8;
        }

        .qp-wl-head {
            padding: 0.55rem 0.95rem;
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.18);
            font-size: 0.78rem;
            font-weight: 700;
            color: #94A3B8;
            letter-spacing: 0.04em;
            margin-bottom: 0.45rem;
        }

        .qp-wl-cell-code {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-size: 0.95rem;
            font-weight: 700;
            color: #38BDF8;
        }

        .qp-wl-cell-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
        }

        .qp-wl-cell-num {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.98rem;
            font-weight: 700;
        }

        .qp-wl-cell-sub {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.85rem;
            color: #CBD5E1;
        }

        .qp-wl-divider {
            height: 1px;
            background: rgba(148, 163, 184, 0.12);
            margin: 0.35rem 0 0.5rem 0;
        }

        /* Multi-factor scoring leaderboard & diagnosis box */
        .qp-score-wrap {
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
            padding-top: 0.18rem;
        }

        .qp-score-val {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.96rem;
            font-weight: 800;
        }

        .qp-score-track {
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.18);
            overflow: hidden;
        }

        .qp-score-fill {
            height: 100%;
            border-radius: 999px;
        }

        .qp-rating-pill {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.22rem 0.60rem;
            border-radius: 999px;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }

        .qp-diagnosis-box {
            padding: 1.05rem 1.3rem;
            border-radius: 10px;
            background: linear-gradient(135deg, rgba(19, 32, 53, 0.94), rgba(15, 23, 42, 0.94));
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-left: 4px solid #38BDF8;
            color: #E2E8F0;
            font-size: 0.93rem;
            line-height: 1.65;
            margin: 0.65rem 0 1.0rem 0;
        }

        /* Version-independent dark financial terminal scrollable HTML tables */
        .qp-tbl-wrap {
            max-height: 480px;
            overflow-y: auto;
            overflow-x: auto;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.20);
            background: rgba(11, 17, 30, 0.92);
            margin: 0.35rem 0 0.95rem 0;
        }

        .qp-tbl {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: #E2E8F0;
        }

        .qp-tbl thead th {
            position: sticky;
            top: 0;
            z-index: 2;
            background: #132035;
            color: #94A3B8;
            font-weight: 700;
            text-align: left;
            padding: 0.62rem 0.72rem;
            border-bottom: 1px solid rgba(56, 189, 248, 0.28);
            white-space: nowrap;
        }

        .qp-tbl tbody td {
            padding: 0.56rem 0.72rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
            vertical-align: middle;
        }

        .qp-tbl tbody tr:hover {
            background: rgba(56, 189, 248, 0.08);
        }

        .qp-tbl-num {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }

        .qp-bar-cell {
            display: flex;
            align-items: center;
            gap: 0.48rem;
            min-width: 118px;
        }

        .qp-bar-track {
            flex: 1;
            height: 7px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.18);
            overflow: hidden;
        }

        .qp-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(menu_item: str, status_tag: str = "STATUS · STANDBY") -> None:
    """Render unified financial terminal page header card."""
    meta = PAGE_META[menu_item]
    st.markdown(
        f"""
        <div class="qp-header-card">
            <div class="qp-badge-row">
                <span class="qp-module-badge">{html.escape(meta["code"])}</span>
                <span class="qp-status-tag">{html.escape(status_tag)}</span>
            </div>
            <h1 class="qp-page-title">{html.escape(menu_item)}</h1>
            <p class="qp-page-subtitle">{html.escape(meta["subtitle"])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    """Render left terminal navigation sidebar and return the active menu item."""
    st.sidebar.markdown(
        f"""
        <div class="qp-brand">
            <div class="qp-brand-top">
                <span class="qp-brand-title">{APP_NAME}</span>
                <span class="qp-live-pill"><span class="qp-live-dot"></span>LIVE</span>
            </div>
            <div class="qp-brand-sub">{APP_TAGLINE}</div>
        </div>
        <div class="qp-nav-label">Navigation / 功能导航</div>
        """,
        unsafe_allow_html=True,
    )

    selected = st.sidebar.radio(
        label="功能导航",
        options=MENU_ITEMS,
        key="qp_active_menu",
        label_visibility="collapsed",
    )

    wl_count = len(st.session_state.get("watchlist", []))
    st.sidebar.markdown(
        f"""
        <div class="qp-sidebar-footer">
            <div>WATCHLIST · 当前自选 <span style="color:#38BDF8;font-weight:700;">{wl_count}</span> 只</div>
            <div>INDEX · 全A股代码表 (24h)</div>
            <div>SNAPSHOT · 自选快照 (按需 5m)</div>
            <div>BUILD · v1.5 Short-Term Breakout</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return selected


def _load_stock_list_safe() -> tuple[pd.DataFrame, str]:
    """Fetch lightweight 24h-cached A-share code & name list without crashing UI."""
    try:
        return get_stock_list(), ""
    except Exception as exc:
        return pd.DataFrame(), str(exc)


def _load_market_snapshot_safe() -> tuple[pd.DataFrame, str]:
    """Fetch full A-share snapshot from 5-min memory cache on demand."""
    try:
        return get_market_snapshot(), ""
    except Exception as exc:
        return pd.DataFrame(), str(exc)


def get_global_stock_search_index(
    extra_codes: list[str] | None = None,
    include_snapshot: bool = False,
) -> dict[str, Any]:
    """Global fuzzy-search index with static/dynamic separation.

    - Default (`include_snapshot=False`): uses lightweight 24h-cached `get_stock_list()`
      for instant cold-start fuzzy search across all A-shares.
    - On-demand (`include_snapshot=True`): loads 5-min `get_market_snapshot()` for live
      prices, daily changes, and turnover in the Watchlist dashboard.
    """
    if include_snapshot:
        source_df, source_error = _load_market_snapshot_safe()
        snapshot_df = source_df
        if source_df.empty:
            list_df, _ = _load_stock_list_safe()
            source_df = list_df
    else:
        source_df, source_error = _load_stock_list_safe()
        snapshot_df = pd.DataFrame()

    options: list[str] = []
    label_to_code: dict[str, str] = {}
    code_to_label: dict[str, str] = {}
    code_to_name: dict[str, str] = {}

    if source_df is not None and not source_df.empty and {"代码", "名称"}.issubset(source_df.columns):
        codes = source_df["代码"].astype(str).tolist()
        names = source_df["名称"].astype(str).tolist()
        for code, name in zip(codes, names):
            if code in code_to_label:
                continue
            label = f"{code} - {name}"
            options.append(label)
            label_to_code[label] = code
            code_to_label[code] = label
            code_to_name[code] = name

    fallback_codes = list(
        dict.fromkeys([*(extra_codes or []), *st.session_state.get("watchlist", []), *KNOWN_STOCK_NAMES.keys()])
    )
    for code in fallback_codes:
        if code not in code_to_label:
            name = KNOWN_STOCK_NAMES.get(code, code)
            label = f"{code} - {name}"
            options.append(label)
            label_to_code[label] = code
            code_to_label[code] = label
            code_to_name[code] = name

    return {
        "snapshot_df": snapshot_df,
        "snapshot_error": source_error,
        "options": options,
        "label_to_code": label_to_code,
        "code_to_label": code_to_label,
        "code_to_name": code_to_name,
    }


def _format_amount_cn(amount_yuan: float) -> str:
    if amount_yuan is None or not math.isfinite(amount_yuan):
        return "--"
    abs_val = abs(amount_yuan)
    if abs_val >= 1e8:
        return f"{amount_yuan / 1e8:.2f} 亿"
    if abs_val >= 1e4:
        return f"{amount_yuan / 1e4:.1f} 万"
    return f"{amount_yuan:,.0f} 元"


def _cn_trend_classes(value: float) -> tuple[str, str]:
    """Return (text_class, pill_class) using Chinese market red-up / green-down convention."""
    if value is None or not math.isfinite(value) or abs(value) < 0.005:
        return "qp-flat-text", "qp-chg-pill-flat"
    if value > 0:
        return "qp-up-text", "qp-chg-pill-up"
    return "qp-down-text", "qp-chg-pill-down"


def _set_watchlist(codes: list[str]) -> None:
    """Update session watchlist and immediately persist to watchlist_config.json."""
    st.session_state.watchlist = save_watchlist(codes)


def _jump_to_stock_detail(code: str) -> None:
    st.session_state["qp_selected_stock_code"] = code
    st.session_state["qp_active_menu"] = MENU_STOCK_PROFILE
    st.session_state.pop("qp_equity_search_box", None)


def _jump_to_scoring_model(code: str) -> None:
    st.session_state["qp_score_selected_code"] = code
    st.session_state["qp_active_menu"] = MENU_SCORING_MODEL
    st.session_state.pop("qp_score_search_box", None)


def _remove_from_watchlist(code: str) -> None:
    _set_watchlist([c for c in st.session_state.watchlist if c != code])


def _restore_default_watchlist() -> None:
    _set_watchlist(list(DEFAULT_WATCHLIST_CODES))
    st.session_state["qp_wl_feedback"] = ("info", f"已恢复默认 {len(DEFAULT_WATCHLIST_CODES)} 只代表性自选标的。")


def _add_to_watchlist_from_search() -> None:
    picked = st.session_state.get("qp_wl_add_search")
    if not picked:
        st.session_state["qp_wl_feedback"] = ("warning", "请先在搜索框中选择一只股票再加入自选。")
        return
    code = str(picked).split(" - ", 1)[0].strip()
    try:
        code = normalize_a_share_code(code)
    except ValueError as exc:
        st.session_state["qp_wl_feedback"] = ("warning", str(exc))
        return
    if code in st.session_state.watchlist:
        st.session_state["qp_wl_feedback"] = ("info", f"{picked} 已在自选池中。")
    else:
        _set_watchlist([*st.session_state.watchlist, code])
        st.session_state["qp_wl_feedback"] = ("success", f"已将 {picked} 加入「⭐ 我的自选池」并持久化保存。")
    st.session_state["qp_wl_add_search"] = None


def _format_pct(value: float, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    pct = value * 100.0
    if abs(pct) < 0.005:
        pct = 0.0
    if signed:
        return f"{pct:+.2f}%" if pct != 0.0 else "0.00%"
    return f"{pct:.2f}%"


def _format_signed_number(value: float, suffix: str = "", digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    if abs(value) < (0.5 * 10 ** (-digits)):
        value = 0.0
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{digits}f}{suffix}"


def _format_float(value: float, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def build_kline_figure(
    df: pd.DataFrame,
    display_name: str,
    show_macd: bool = True,
) -> go.Figure:
    """Build interactive A-share daily Candlestick + MA5/20/60 + Volume (+ optional MACD) chart."""
    dates = df["date"].dt.strftime("%Y-%m-%d")
    is_up = df["close"] >= df["open"]
    vol_colors = [
        "rgba(239, 68, 68, 0.72)" if up else "rgba(16, 185, 129, 0.72)"
        for up in is_up
    ]

    if show_macd:
        rows = 3
        row_heights = [0.58, 0.21, 0.21]
        subplot_titles = (f"{display_name} 日K线与均线 (前复权)", "成交量 (手)", "MACD (12, 26, 9)")
        chart_height = 700
    else:
        rows = 2
        row_heights = [0.72, 0.28]
        subplot_titles = (f"{display_name} 日K线与均线 (前复权)", "成交量 (手)")
        chart_height = 560

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    # Row 1: Daily Candlestick (A-share convention: Red Up / Green Down)
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="日K线",
            increasing_line_color="#EF4444",
            increasing_fillcolor="rgba(239, 68, 68, 0.88)",
            decreasing_line_color="#10B981",
            decreasing_fillcolor="rgba(16, 185, 129, 0.88)",
            whiskerwidth=0.4,
        ),
        row=1,
        col=1,
    )

    ma_specs = [
        ("ma5", "MA5", "#F59E0B", 1.35),
        ("ma20", "MA20", "#38BDF8", 1.55),
        ("ma60", "MA60", "#A855F7", 1.65),
    ]
    for col_name, label, color, width in ma_specs:
        if col_name in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    line={"color": color, "width": width},
                    hovertemplate=f"{label}: %{{y:.2f}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    # Row 2: Volume Bars
    fig.add_trace(
        go.Bar(
            x=dates,
            y=df["volume"],
            name="成交量(手)",
            marker_color=vol_colors,
            hovertemplate="成交量: %{y:,.0f} 手<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Row 3 (Optional): MACD Indicator
    if show_macd and {"macd_dif", "macd_dea", "macd_hist"}.issubset(df.columns):
        macd_colors = [
            "rgba(239, 68, 68, 0.72)" if (pd.notna(v) and v >= 0) else "rgba(16, 185, 129, 0.72)"
            for v in df["macd_hist"]
        ]
        fig.add_trace(
            go.Bar(
                x=dates,
                y=df["macd_hist"],
                name="MACD 柱",
                marker_color=macd_colors,
                hovertemplate="MACD柱: %{y:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df["macd_dif"],
                mode="lines",
                name="DIF",
                line={"color": "#38BDF8", "width": 1.35},
                hovertemplate="DIF: %{y:.3f}<extra></extra>",
            ),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df["macd_dea"],
                mode="lines",
                name="DEA",
                line={"color": "#F59E0B", "width": 1.35},
                hovertemplate="DEA: %{y:.3f}<extra></extra>",
            ),
            row=3,
            col=1,
        )

    fig.update_layout(
        height=chart_height,
        margin={"l": 16, "r": 16, "t": 44, "b": 18},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        xaxis_rangeslider_visible=False,
    )

    for annotation in fig.layout.annotations:
        annotation.font.color = "#94A3B8"
        annotation.font.size = 12
        annotation.x = 0.01
        annotation.xanchor = "left"

    for row_idx in range(1, rows + 1):
        fig.update_xaxes(
            type="category",
            nticks=10,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            linecolor="rgba(148, 163, 184, 0.20)",
            tickfont={"color": "#94A3B8", "size": 11},
            row=row_idx,
            col=1,
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            linecolor="rgba(148, 163, 184, 0.20)",
            tickfont={"color": "#94A3B8", "size": 11},
            zerolinecolor="rgba(148, 163, 184, 0.22)",
            row=row_idx,
            col=1,
        )

    fig.update_yaxes(title_text="价格 (元)", title_font={"size": 11, "color": "#64748B"}, row=1, col=1)
    fig.update_yaxes(title_text="手", title_font={"size": 11, "color": "#64748B"}, row=2, col=1)
    if show_macd:
        fig.update_yaxes(title_text="MACD", title_font={"size": 11, "color": "#64748B"}, row=3, col=1)

    return fig


def render_stock_profile_page() -> None:
    """Module 1: Live A-share fuzzy search, prominent stock header, and risk profile."""
    render_page_header(MENU_STOCK_PROFILE, status_tag="DATA · AKSHARE ONLINE")

    st.session_state.setdefault("qp_selected_stock_code", "600519")

    current_code = st.session_state["qp_selected_stock_code"]
    with st.spinner("正在加载全 A 股代码/名称索引（24 小时内存缓存）..."):
        search_idx = get_global_stock_search_index(extra_codes=[current_code], include_snapshot=False)

    if search_idx["snapshot_error"]:
        st.warning(f"全 A 股代码表暂不可用（{search_idx['snapshot_error']}），已降级为内置核心标的索引。")

    search_options: list[str] = search_idx["options"]
    label_to_code: dict[str, str] = search_idx["label_to_code"]
    code_to_label: dict[str, str] = search_idx["code_to_label"]
    code_to_name: dict[str, str] = search_idx["code_to_name"]
    default_label = code_to_label.get(current_code, search_options[0])
    default_idx = search_options.index(default_label) if default_label in search_options else 0

    col_search, col_range, col_refresh = st.columns([2.9, 1.2, 1.0])
    with col_search:
        selected_label = st.selectbox(
            "🔍 全 A 股代码 / 名称模糊搜索（输入如 6005 或 茅台）",
            options=search_options,
            index=default_idx,
            key="qp_equity_search_box",
        )
    with col_range:
        range_label = st.selectbox(
            "统计区间",
            options=list(RANGE_OPTIONS.keys()),
            index=0,
            key="qp_profile_range",
        )
    with col_refresh:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 刷新行情", use_container_width=True, key="qp_profile_refresh"):
            st.cache_data.clear()
            st.rerun()

    code = label_to_code.get(selected_label, current_code)
    st.session_state["qp_selected_stock_code"] = code

    days = RANGE_OPTIONS[range_label]
    with st.spinner(f"正在通过 AkShare 在线拉取 {selected_label} 前复权日线行情..."):
        try:
            raw_df = fetch_stock_daily(symbol=code, days=days, adjust="qfq")
            df = add_technical_indicators(raw_df)
            metrics = calculate_risk_metrics(df)
        except Exception as exc:
            st.error(str(exc))
            return

    stock_name = code_to_name.get(code) or get_stock_short_name(code)
    display_name = f"{stock_name} ({code})" if stock_name != code else code

    hero_price = float(metrics["latest_close"])
    hero_pct = float(metrics["latest_pct_chg"])
    hero_chg = float(metrics["latest_change"])

    text_cls, pill_cls = _cn_trend_classes(hero_pct)
    source_name = raw_df.attrs.get("source", "AkShare 在线行情")
    start_date_str = df["date"].iloc[0].strftime("%Y-%m-%d")
    end_date_str = df["date"].iloc[-1].strftime("%Y-%m-%d")
    trading_days_cnt = int(metrics["trading_days_count"])

    extra_meta_parts: list[str] = []
    latest_amount = float(raw_df["amount"].iloc[-1]) if "amount" in raw_df.columns and pd.notna(raw_df["amount"].iloc[-1]) else float("nan")
    latest_turnover = float(raw_df["turnover_pct"].iloc[-1]) if "turnover_pct" in raw_df.columns and pd.notna(raw_df["turnover_pct"].iloc[-1]) else float("nan")
    if math.isfinite(latest_amount):
        extra_meta_parts.append(f"最新成交额 {_format_amount_cn(latest_amount)}")
    if math.isfinite(latest_turnover):
        extra_meta_parts.append(f"换手率 {latest_turnover:.2f}%")
    extra_meta_parts.append(f"K线区间 {start_date_str} ~ {end_date_str} ({trading_days_cnt} 日前复权)")
    extra_meta_parts.append(f"数据源: {source_name}")
    hero_meta_text = " ｜ ".join(extra_meta_parts)

    # Prominent Stock Info Header + Watchlist Toggle Button (4:1 layout)
    col_hero_left, col_hero_right = st.columns([4, 1])
    with col_hero_left:
        st.markdown(
            f"""
            <div class="qp-stock-hero">
                <div class="qp-hero-main">
                    <span class="qp-hero-name">{html.escape(stock_name)}</span>
                    <span class="qp-hero-code">（{html.escape(code)}）</span>
                    <span class="qp-hero-price {text_cls}">¥{hero_price:,.2f}</span>
                    <span class="qp-chg-pill {pill_cls}">
                        {_format_signed_number(hero_pct, suffix="%")}
                        （{_format_signed_number(hero_chg, suffix=" 元")}）
                    </span>
                </div>
                <div class="qp-hero-meta">{html.escape(hero_meta_text)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_hero_right:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        in_watchlist = code in st.session_state.watchlist
        btn_label = "✅ 已在自选（点击移出）" if in_watchlist else "⭐ 加入自选"
        if st.button(btn_label, use_container_width=True, key=f"qp_toggle_wl_{code}"):
            if in_watchlist:
                _set_watchlist([c for c in st.session_state.watchlist if c != code])
            else:
                _set_watchlist([*st.session_state.watchlist, code])
            st.rerun()

    # Core KPI metrics row (A-share red-up / green-down via delta_color="inverse")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        st.metric(
            label="最新价",
            value=f"¥{hero_price:,.2f}",
            delta=_format_signed_number(hero_chg, suffix=" 元"),
            delta_color="inverse",
        )
    with m2:
        st.metric(
            label="涨跌幅",
            value=_format_signed_number(hero_pct, suffix="%"),
            delta=f"{_format_pct(metrics['period_return'], signed=True)} 区间",
            delta_color="inverse",
        )
    with m3:
        st.metric(
            label="年化波动率",
            value=_format_pct(metrics["annualized_volatility"]),
            help="日收益率样本标准差 × √252",
        )
    with m4:
        st.metric(
            label="最大回撤",
            value=_format_pct(metrics["max_drawdown"]),
            help="统计区间内收盘价从阶段高点到后续低点的最大跌幅",
        )
    with m5:
        st.metric(
            label="夏普比率",
            value=_format_float(metrics["sharpe_ratio"]),
            help="年化超额收益 / 年化波动率（无风险利率默认 2.0%）",
        )
    with m6:
        st.metric(
            label="95% VaR",
            value=_format_pct(metrics["var_95"]),
            help="单日 95% 历史在险价值（日收益率 5% 分位数）",
        )

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
    show_macd = st.checkbox("显示 MACD (12, 26, 9) 指标副图", value=True)

    fig = build_kline_figure(df=df, display_name=display_name, show_macd=show_macd)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 查看最近 20 个交易日行情与技术指标明细", expanded=False):
        preview_cols = [
            "date",
            "open",
            "high",
            "low",
            "close",
            "pct_chg",
            "volume",
            "ma5",
            "ma20",
            "ma60",
            "macd_dif",
            "macd_dea",
            "macd_hist",
        ]
        table_df = df[preview_cols].tail(20).iloc[::-1].copy()
        table_df["date"] = table_df["date"].dt.strftime("%Y-%m-%d")
        table_df = table_df.rename(
            columns={
                "date": "交易日期",
                "open": "开盘",
                "high": "最高",
                "low": "最低",
                "close": "收盘",
                "pct_chg": "涨跌幅(%)",
                "volume": "成交量(手)",
                "ma5": "MA5",
                "ma20": "MA20",
                "ma60": "MA60",
                "macd_dif": "DIF",
                "macd_dea": "DEA",
                "macd_hist": "MACD柱",
            }
        )
        st.dataframe(
            table_df.style.format(
                {
                    "开盘": "{:.2f}",
                    "最高": "{:.2f}",
                    "最低": "{:.2f}",
                    "收盘": "{:.2f}",
                    "涨跌幅(%)": "{:+.2f}",
                    "成交量(手)": "{:,.0f}",
                    "MA5": "{:.2f}",
                    "MA20": "{:.2f}",
                    "MA60": "{:.2f}",
                    "DIF": "{:.3f}",
                    "DEA": "{:.3f}",
                    "MACD柱": "{:.3f}",
                },
                na_rep="--",
            ),
            use_container_width=True,
            hide_index=True,
        )


def _sync_pool_from_multiselect(label_to_code: dict[str, str]) -> None:
    selected_labels = list(st.session_state.get("qp_pool_multiselect", []))
    st.session_state["qp_pool_codes"] = [
        label_to_code.get(lbl, str(lbl).split(" - ", 1)[0].strip()) for lbl in selected_labels
    ]
    st.session_state["qp_pool_custom_edited"] = True


def _reset_pool_to_watchlist(code_to_label: dict[str, str]) -> None:
    wl = list(st.session_state.get("watchlist", []))
    st.session_state["qp_pool_codes"] = list(wl)
    st.session_state["qp_pool_multiselect"] = [code_to_label[c] for c in wl if c in code_to_label]
    st.session_state["qp_pool_custom_edited"] = False
    st.session_state["qp_pool_synced_watchlist"] = list(wl)
    st.session_state["qp_pool_feedback"] = (
        "success",
        f"已重置为当前「⭐ 我的自选池」（共 {len(wl)} 只标的）。",
    )


def _load_csi300_pool(code_to_label: dict[str, str]) -> None:
    defaults = list(DEFAULT_STOCK_POOL.keys())
    st.session_state["qp_pool_codes"] = list(defaults)
    st.session_state["qp_pool_multiselect"] = [code_to_label[c] for c in defaults if c in code_to_label]
    st.session_state["qp_pool_custom_edited"] = True
    st.session_state["qp_pool_feedback"] = ("info", f"已载入 {len(defaults)} 只沪深 300 核心代表股。")


def build_event_return_histogram(
    events_df: pd.DataFrame,
    mode: str,
    rule_filter: str = "全部已选规则",
) -> go.Figure:
    """Build interactive Plotly forward-return distribution histogram for Event Study."""
    filtered = events_df if rule_filter == "全部已选规则" else events_df.loc[events_df["rule_name"] == rule_filter]
    fig = go.Figure()

    if mode == "三周期叠加对比":
        horizon_styles = [
            (5, "未来 5 日", "rgba(56, 189, 248, 0.55)", "#38BDF8"),
            (10, "未来 10 日", "rgba(245, 158, 11, 0.48)", "#F59E0B"),
            (20, "未来 20 日", "rgba(168, 85, 247, 0.45)", "#A855F7"),
        ]
        for h, label, fill_color, line_color in horizon_styles:
            vals = pd.to_numeric(filtered[f"ret_{h}d"], errors="coerce").dropna() * 100.0
            if vals.empty:
                continue
            fig.add_trace(
                go.Histogram(
                    x=vals,
                    name=f"{label} (均值 {vals.mean():+.2f}%)",
                    nbinsx=32,
                    marker={"color": fill_color, "line": {"color": line_color, "width": 0.8}},
                    hovertemplate=f"{label}<br>收益区间: %{{x:.2f}}%<br>事件频次: %{{y}}<extra></extra>",
                )
            )
        fig.update_layout(barmode="overlay")
        title_text = f"信号触发后三周期收益率分布对比（{rule_filter}）"
    else:
        horizon_map = {"未来 5 日": 5, "未来 10 日": 10, "未来 20 日": 20}
        h = horizon_map[mode]
        vals = pd.to_numeric(filtered[f"ret_{h}d"], errors="coerce").dropna() * 100.0

        pos_vals = vals[vals > 0]
        neg_vals = vals[vals <= 0]
        bin_size = max(0.5, round((float(vals.max() - vals.min()) / 28.0), 2)) if len(vals) >= 2 and vals.max() > vals.min() else 1.0

        if not neg_vals.empty:
            fig.add_trace(
                go.Histogram(
                    x=neg_vals,
                    name="负收益 (≤ 0%)",
                    xbins={"size": bin_size},
                    marker={"color": "rgba(16, 185, 129, 0.78)", "line": {"color": "#10B981", "width": 0.7}},
                    hovertemplate="收益区间: %{x:.2f}%<br>事件频次: %{y}<extra></extra>",
                )
            )
        if not pos_vals.empty:
            fig.add_trace(
                go.Histogram(
                    x=pos_vals,
                    name="正收益 (> 0%)",
                    xbins={"size": bin_size},
                    marker={"color": "rgba(239, 68, 68, 0.80)", "line": {"color": "#EF4444", "width": 0.7}},
                    hovertemplate="收益区间: %{x:.2f}%<br>事件频次: %{y}<extra></extra>",
                )
            )

        if not vals.empty:
            mean_val = float(vals.mean())
            win_rate = float((vals > 0).mean() * 100.0)
            fig.add_vline(
                x=mean_val,
                line_width=2,
                line_color="#38BDF8",
                annotation_text=f"均值 {mean_val:+.2f}% | 胜率 {win_rate:.1f}%",
                annotation_position="top right",
                annotation_font={"color": "#38BDF8", "size": 12},
            )
        title_text = f"信号触发后{mode}收益率分布直方图（{rule_filter} · 有效样本 {len(vals)} 次）"

    fig.add_vline(
        x=0,
        line_width=1.4,
        line_dash="dash",
        line_color="rgba(226, 232, 240, 0.55)",
    )

    fig.update_layout(
        title={"text": title_text, "font": {"size": 14, "color": "#F8FAFC"}, "x": 0.01, "xanchor": "left"},
        height=410,
        margin={"l": 16, "r": 16, "t": 54, "b": 28},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        xaxis={
            "title": "信号触发后累计收益率 (%)",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.09)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
            "zeroline": False,
        },
        yaxis={
            "title": "历史触发频次 (次)",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def _format_anomaly_table(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare clean Chinese display DataFrame for scanned anomaly signals."""
    out = df.copy()
    out["触发日期"] = pd.to_datetime(out["trigger_date"]).dt.strftime("%Y-%m-%d")
    out["距今"] = out["days_ago"].apply(lambda d: "最新交易日" if int(d) == 0 else f"{int(d)} 日前")
    out["触发后累计(%)"] = pd.to_numeric(out["since_trigger_ret"], errors="coerce") * 100.0
    out["5日收益(%)"] = pd.to_numeric(out["ret_5d"], errors="coerce") * 100.0
    out["10日收益(%)"] = pd.to_numeric(out["ret_10d"], errors="coerce") * 100.0
    out["20日收益(%)"] = pd.to_numeric(out["ret_20d"], errors="coerce") * 100.0
    display = out[
        [
            "symbol",
            "name",
            "触发日期",
            "距今",
            "rule_name",
            "trigger_close",
            "trigger_pct_chg",
            "latest_close",
            "触发后累计(%)",
            "5日收益(%)",
            "10日收益(%)",
            "20日收益(%)",
            "detail",
        ]
    ].rename(
        columns={
            "symbol": "股票代码",
            "name": "股票名称",
            "rule_name": "触发规则",
            "trigger_close": "触发日收盘",
            "trigger_pct_chg": "当日涨跌(%)",
            "latest_close": "最新收盘",
            "detail": "异动说明",
        }
    )
    return display


def render_pool_monitor_page() -> None:
    """Module 2: Multi-stock online anomaly scanner synced with global watchlist."""
    render_page_header(MENU_POOL_MONITOR, status_tag="SCANNER · WATCHLIST LINKED")

    current_watchlist = list(st.session_state.watchlist)
    if "qp_pool_codes" not in st.session_state:
        st.session_state["qp_pool_codes"] = list(current_watchlist)
        st.session_state["qp_pool_custom_edited"] = False
        st.session_state["qp_pool_synced_watchlist"] = list(current_watchlist)
    elif (
        not st.session_state.get("qp_pool_custom_edited", False)
        and st.session_state.get("qp_pool_synced_watchlist") != current_watchlist
    ):
        st.session_state["qp_pool_codes"] = list(current_watchlist)
        st.session_state["qp_pool_synced_watchlist"] = list(current_watchlist)
        st.session_state.pop("qp_pool_multiselect", None)

    pool_codes: list[str] = list(st.session_state["qp_pool_codes"])
    with st.spinner("正在加载全 A 股代码/名称索引（24 小时内存缓存）..."):
        search_idx = get_global_stock_search_index(extra_codes=[*pool_codes, *current_watchlist])

    if search_idx["snapshot_error"]:
        st.warning(f"全市场快照暂不可用（{search_idx['snapshot_error']}），已降级为内置标的索引。")

    search_options: list[str] = search_idx["options"]
    label_to_code: dict[str, str] = search_idx["label_to_code"]
    code_to_label: dict[str, str] = search_idx["code_to_label"]
    code_to_name: dict[str, str] = search_idx["code_to_name"]

    if "qp_pool_multiselect" not in st.session_state:
        st.session_state["qp_pool_multiselect"] = [
            code_to_label[c] for c in pool_codes if c in code_to_label
        ]
    else:
        valid_option_set = set(search_options)
        st.session_state["qp_pool_multiselect"] = [
            lbl for lbl in st.session_state["qp_pool_multiselect"] if lbl in valid_option_set
        ]

    # 1. Watchlist-linked fuzzy-search stock pool panel
    with st.expander(
        f"📋 扫描股票池配置（当前已选 {len(st.session_state['qp_pool_multiselect'])} 只 · 默认同步自选池，支持全 A 股模糊搜索增删）",
        expanded=True,
    ):
        st.multiselect(
            "🔍 搜索并选择待扫描股票（输入代码片段如 6005 或名称如 茅台 即可联想添加）",
            options=search_options,
            key="qp_pool_multiselect",
            placeholder="输入 6 位代码或中文简称搜索并加入扫描池...",
            on_change=_sync_pool_from_multiselect,
            args=(label_to_code,),
        )

        btn_wl_col, btn_csi_col, info_col = st.columns([1.45, 1.45, 2.3])
        with btn_wl_col:
            st.button(
                "⭐ 一键重置为当前自选池",
                use_container_width=True,
                key="qp_pool_reset_wl_btn",
                on_click=_reset_pool_to_watchlist,
                args=(code_to_label,),
            )
        with btn_csi_col:
            st.button(
                "📋 载入 18 只沪深300核心池",
                use_container_width=True,
                key="qp_pool_load_csi300_btn",
                on_click=_load_csi300_pool,
                args=(code_to_label,),
            )
        with info_col:
            st.markdown(
                f"<div style='padding-top:0.45rem;font-size:0.83rem;color:#94A3B8;'>"
                f"当前「⭐ 我的自选池」共 <strong style='color:#38BDF8;'>{len(current_watchlist)}</strong> 只标的，"
                f"未手动改动时自动与自选池保持同步。"
                f"</div>",
                unsafe_allow_html=True,
            )

        feedback = st.session_state.pop("qp_pool_feedback", None)
        if feedback:
            level, msg = feedback
            getattr(st, level, st.info)(msg)

    # 2. Rule checkboxes and parameter sliders
    st.markdown('<div class="qp-section-title">异动规则与参数配置</div>', unsafe_allow_html=True)
    r_col1, r_col2, r_col3 = st.columns(3)

    with r_col1:
        enable_breakout = st.checkbox("放量突破新高", value=True, key="qp_rule_breakout")
        breakout_window = st.slider(
            "新高回看天数 (N日)",
            min_value=10,
            max_value=60,
            value=20,
            step=1,
            disabled=not enable_breakout,
            key="qp_breakout_window",
        )
        volume_ratio = st.slider(
            "放量倍数阈值 (×前N日均量)",
            min_value=1.0,
            max_value=3.0,
            value=1.5,
            step=0.1,
            disabled=not enable_breakout,
            key="qp_volume_ratio",
        )

    with r_col2:
        enable_macd = st.checkbox("MACD 金叉", value=True, key="qp_rule_macd")
        macd_fast = st.slider(
            "MACD 快线周期 (Fast EMA)",
            min_value=6,
            max_value=18,
            value=12,
            step=1,
            disabled=not enable_macd,
            key="qp_macd_fast",
        )
        macd_slow = st.slider(
            "MACD 慢线周期 (Slow EMA)",
            min_value=20,
            max_value=40,
            value=26,
            step=1,
            disabled=not enable_macd,
            key="qp_macd_slow",
        )

    with r_col3:
        enable_vol = st.checkbox("单日波动率突破标准差", value=True, key="qp_rule_vol")
        vol_window = st.slider(
            "波动率滚动窗口 (日)",
            min_value=10,
            max_value=60,
            value=20,
            step=1,
            disabled=not enable_vol,
            key="qp_vol_window",
        )
        std_mult = st.slider(
            "标准差倍数阈值 (σ)",
            min_value=1.5,
            max_value=3.5,
            value=2.0,
            step=0.1,
            disabled=not enable_vol,
            key="qp_std_mult",
        )

    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([2.1, 1.3, 1.6])
    with ctrl_c1:
        recent_window = st.slider(
            "近期异动监测窗口（最近 N 个交易日内触发）",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="qp_recent_window",
        )
    with ctrl_c2:
        scan_range_label = st.selectbox(
            "在线回测区间",
            options=list(RANGE_OPTIONS.keys()),
            index=0,
            key="qp_scan_range",
        )
    with ctrl_c3:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        run_scan_clicked = st.button("🚀 开始在线扫描", use_container_width=True, key="qp_start_scan")

    # Assemble active rules
    selected_rules: list[BaseAnomalyRule] = []
    if enable_breakout:
        selected_rules.append(
            VolumeBreakoutRule(
                lookback_window=breakout_window,
                volume_ratio_threshold=volume_ratio,
            )
        )
    if enable_macd:
        selected_rules.append(
            MacdGoldenCrossRule(
                fast_span=macd_fast,
                slow_span=macd_slow,
                signal_span=9,
            )
        )
    if enable_vol:
        selected_rules.append(
            VolatilityBreakoutRule(
                vol_window=vol_window,
                std_multiplier=std_mult,
            )
        )

    # 3. Execute online scan with progress bar
    if run_scan_clicked:
        active_codes = [
            label_to_code.get(lbl, str(lbl).split(" - ", 1)[0].strip())
            for lbl in st.session_state.get("qp_pool_multiselect", [])
        ]
        st.session_state["qp_pool_codes"] = list(active_codes)
        if not active_codes:
            st.warning("当前监控股票池为空，请先添加至少 1 只 A 股代码。")
            return
        if not selected_rules:
            st.warning("请至少勾选 1 个异动监测规则后再开始扫描。")
            return

        scan_days = RANGE_OPTIONS[scan_range_label]
        total = len(active_codes)
        progress_bar = st.progress(0.0, text=f"正在 5 线程并发在线拉取 {total} 只标的的前复权日线数据...")

        def _update_scan_progress(done_cnt: int, total_cnt: int, finished_code: str) -> None:
            label_name = code_to_name.get(finished_code, KNOWN_STOCK_NAMES.get(finished_code, finished_code))
            progress_bar.progress(
                done_cnt / total_cnt,
                text=f"并发在线拉取进度 ({done_cnt}/{total_cnt})：已完成 {label_name} ({finished_code})",
            )

        raw_frames, failed_items = fetch_stocks_daily_concurrent(
            symbols=active_codes,
            days=scan_days,
            adjust="qfq",
            max_workers=5,
            on_progress=_update_scan_progress,
        )

        stock_frames: dict[str, pd.DataFrame] = {}
        stock_names: dict[str, str] = {}
        sources_used: set[str] = set()
        for c_code, raw_df in raw_frames.items():
            stock_frames[c_code] = add_technical_indicators(raw_df)
            stock_names[c_code] = code_to_name.get(c_code) or get_stock_short_name(c_code)
            sources_used.add(str(raw_df.attrs.get("source", "AkShare 在线行情")))

        progress_bar.progress(1.0, text="行情拉取完成，正在计算异动信号与历史事件研究回测...")
        study = run_event_study(
            stock_frames=stock_frames,
            rules=selected_rules,
            stock_names=stock_names,
            horizons=DEFAULT_HORIZONS,
            recent_window=recent_window,
        )
        progress_bar.empty()

        st.session_state["qp_hist_rule_filter"] = "全部已选规则"
        st.session_state["qp_scan_result"] = {
            **study,
            "total_pool": total,
            "success_count": len(stock_frames),
            "failed_items": failed_items,
            "sources": sorted(sources_used),
            "recent_window": recent_window,
            "range_label": scan_range_label,
            "rule_names": [r.name for r in selected_rules],
        }

    # 4. Render scan results & Event Study analytics
    scan_res: dict[str, Any] | None = st.session_state.get("qp_scan_result")
    if not scan_res:
        st.info("请配置监控股票池与异动规则参数，点击上方「🚀 开始在线扫描」即可实时拉取并完成历史回测。")
        return

    failed_items = scan_res["failed_items"]
    if failed_items:
        failed_codes_str = ", ".join(code for code, _ in failed_items)
        st.warning(f"以下 {len(failed_items)} 只标的数据拉取失败，已跳过：{failed_codes_str}")

    events_df: pd.DataFrame = scan_res["events_df"]
    recent_df: pd.DataFrame = scan_res["recent_signals_df"]
    summary: dict[int, dict[str, float]] = scan_res["summary"]
    rule_summary_df: pd.DataFrame = scan_res["rule_summary_df"]
    sources_str = " / ".join(scan_res["sources"]) if scan_res["sources"] else "AkShare"

    st.markdown(
        f"""
        <div class="qp-quote-banner">
            <span class="qp-quote-title">
                扫描完成 · 成功拉取 {scan_res['success_count']}/{scan_res['total_pool']} 只标的 ｜
                近 {scan_res['recent_window']} 日异动 {len(recent_df)} 条 ｜ 历史总事件 {len(events_df)} 次
            </span>
            <span class="qp-quote-meta">
                回测区间: {html.escape(scan_res['range_label'])} ｜ 数据源: {html.escape(sources_str)}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Event Study Win-Rate & Mean-Return Cards (5D / 10D / 20D)
    st.markdown('<div class="qp-section-title">历史事件研究回测卡片（触发后 5 / 10 / 20 个交易日）</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    metric_pairs = [
        (5, c1, c2),
        (10, c3, c4),
        (20, c5, c6),
    ]
    for h, col_ret, col_win in metric_pairs:
        s = summary[h]
        with col_ret:
            st.metric(
                label=f"未来 {h} 日平均收益",
                value=_format_pct(s["mean_return"], signed=True),
                delta=f"{_format_pct(s['median_return'], signed=True)} 中位数",
                delta_color="inverse",
                help=f"所有历史触发事件在 {h} 个交易日后的算术平均收益率（样本 {s['count']} 次）",
            )
        with col_win:
            st.metric(
                label=f"未来 {h} 日胜率",
                value=_format_pct(s["win_rate"]),
                delta=f"有效样本 {s['count']} 次",
                delta_color="off",
                help=f"触发后第 {h} 个交易日收盘价高于触发日收盘价的事件占比",
            )

    if not rule_summary_df.empty:
        with st.expander("📊 按异动规则拆分的回测胜率与收益对比", expanded=True):
            fmt_map = {
                "历史触发次数": "{:,d}",
                "5日均值(%)": "{:+.2f}",
                "5日胜率(%)": "{:.1f}",
                "10日均值(%)": "{:+.2f}",
                "10日胜率(%)": "{:.1f}",
                "20日均值(%)": "{:+.2f}",
                "20日胜率(%)": "{:.1f}",
            }
            st.dataframe(
                rule_summary_df.style.format(fmt_map, na_rep="--"),
                use_container_width=True,
                hide_index=True,
            )

    # Anomaly Table Section
    st.markdown('<div class="qp-section-title">股票池异动监测明细表</div>', unsafe_allow_html=True)
    tab_recent, tab_all = st.tabs(
        [
            f"🔥 近 {scan_res['recent_window']} 个交易日异动信号 ({len(recent_df)})",
            f"🗂️ 全区间历史触发记录 ({len(events_df)})",
        ]
    )

    table_fmt = {
        "触发日收盘": "{:.2f}",
        "当日涨跌(%)": "{:+.2f}",
        "最新收盘": "{:.2f}",
        "触发后累计(%)": "{:+.2f}",
        "5日收益(%)": "{:+.2f}",
        "10日收益(%)": "{:+.2f}",
        "20日收益(%)": "{:+.2f}",
    }

    with tab_recent:
        if recent_df.empty:
            st.info(f"近 {scan_res['recent_window']} 个交易日内暂无标的触发当前规则，可调大监测窗口或放宽规则阈值。")
        else:
            st.dataframe(
                _format_anomaly_table(recent_df).style.format(table_fmt, na_rep="--"),
                use_container_width=True,
                hide_index=True,
            )

    with tab_all:
        if events_df.empty:
            st.info("当前规则组合在统计区间内未触发任何历史事件。")
        else:
            st.dataframe(
                _format_anomaly_table(events_df).style.format(table_fmt, na_rep="--"),
                use_container_width=True,
                hide_index=True,
            )

    # Plotly Event-Study Forward Return Distribution Histogram
    st.markdown('<div class="qp-section-title">触发后收益率分布直方图（Event Study）</div>', unsafe_allow_html=True)
    if events_df.empty:
        st.info("暂无足够历史触发样本绘制收益分布直方图。")
    else:
        h_ctrl1, h_ctrl2 = st.columns([2.2, 1.3])
        with h_ctrl1:
            hist_mode = st.radio(
                "选择收益观察窗口",
                options=["未来 5 日", "未来 10 日", "未来 20 日", "三周期叠加对比"],
                index=1,
                horizontal=True,
                key="qp_hist_mode",
            )
        with h_ctrl2:
            rule_filter_options = ["全部已选规则", *scan_res["rule_names"]]
            selected_rule_filter = st.selectbox(
                "按规则筛选分布",
                options=rule_filter_options,
                index=0,
                key="qp_hist_rule_filter",
            )

        hist_fig = build_event_return_histogram(
            events_df=events_df,
            mode=hist_mode,
            rule_filter=selected_rule_filter,
        )
        st.plotly_chart(hist_fig, use_container_width=True)


def _select_ts_stock(code: str, code_to_label: dict[str, str]) -> None:
    st.session_state["qp_ts_selected_code"] = code
    if code in code_to_label:
        st.session_state["qp_ts_search_box"] = code_to_label[code]
    else:
        st.session_state.pop("qp_ts_search_box", None)


def _sync_ts_from_search_box(label_to_code: dict[str, str]) -> None:
    picked = st.session_state.get("qp_ts_search_box", "")
    if picked:
        st.session_state["qp_ts_selected_code"] = label_to_code.get(
            picked, str(picked).split(" - ", 1)[0].strip()
        )


def build_return_distribution_figure(
    dist_stats: dict[str, Any],
    display_name: str,
) -> go.Figure:
    """Build Plotly log-return probability-density histogram overlaid with Normal PDF fit."""
    returns_pct = dist_stats["returns_pct"]
    normal_x = dist_stats["normal_x"]
    normal_pdf = dist_stats["normal_pdf"]
    mean_pct = dist_stats["mean_pct"]
    std_pct = dist_stats["std_pct"]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=returns_pct,
            histnorm="probability density",
            nbinsx=36,
            name="对数收益率分布 (经验密度)",
            marker={
                "color": "rgba(56, 189, 248, 0.52)",
                "line": {"color": "#38BDF8", "width": 0.8},
            },
            hovertemplate="对数收益率区间: %{x:.2f}%<br>经验密度: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=normal_x,
            y=normal_pdf,
            mode="lines",
            name=f"正态分布拟合 N({mean_pct:+.2f}%, {std_pct:.2f}%²)",
            line={"color": "#F59E0B", "width": 2.6},
            hovertemplate="收益率: %{x:.2f}%<br>正态密度: %{y:.4f}<extra></extra>",
        )
    )

    fig.add_vline(
        x=0.0,
        line_width=1.3,
        line_dash="dash",
        line_color="rgba(226, 232, 240, 0.50)",
    )
    fig.add_vline(
        x=mean_pct,
        line_width=1.8,
        line_dash="dot",
        line_color="#10B981",
        annotation_text=f"均值 {mean_pct:+.2f}%",
        annotation_position="top right",
        annotation_font={"color": "#34D399", "size": 11},
    )

    fig.update_layout(
        title={
            "text": (
                f"{display_name} 日对数收益率直方图与正态分布拟合 "
                f"（偏度 {dist_stats['skewness']:+.2f} ｜ 超额峰度 {dist_stats['excess_kurtosis']:+.2f}）"
            ),
            "font": {"size": 14, "color": "#F8FAFC"},
            "x": 0.01,
            "xanchor": "left",
        },
        height=430,
        margin={"l": 16, "r": 16, "t": 54, "b": 26},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        xaxis={
            "title": "日对数收益率 (%)",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.09)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
            "zeroline": False,
        },
        yaxis={
            "title": "概率密度",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def build_garch_volatility_figure(
    garch_res: dict[str, Any],
    display_name: str,
    annualized: bool = False,
) -> go.Figure:
    """Build Plotly GARCH(1,1) historical conditional volatility + 5-day forecast chart."""
    hist_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in garch_res["hist_dates"]]
    forecast_df: pd.DataFrame = garch_res["forecast_df"]

    if annualized:
        hist_vals = garch_res["hist_ann_vol_pct"].to_numpy(dtype=float)
        fc_vals = forecast_df["vol_ann_pct"].to_numpy(dtype=float)
        uncond_val = garch_res["uncond_ann_vol_pct"]
        unit_label = "年化条件波动率 (%)"
    else:
        hist_vals = garch_res["hist_daily_vol_pct"].to_numpy(dtype=float)
        fc_vals = forecast_df["vol_daily_pct"].to_numpy(dtype=float)
        uncond_val = garch_res["uncond_daily_vol_pct"]
        unit_label = "日度条件波动率 (%)"

    fc_labels = [
        f"{row.step} ({pd.Timestamp(row.date).strftime('%m-%d')})"
        for row in forecast_df.itertuples(index=False)
    ]

    # Connect forecast line seamlessly from the final historical trading day
    bridge_x = [hist_dates[-1], *fc_labels]
    bridge_y = [float(hist_vals[-1]), *[float(v) for v in fc_vals]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_dates,
            y=hist_vals,
            mode="lines",
            name="历史条件波动率 (GARCH)",
            line={"color": "#38BDF8", "width": 2.0},
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.11)",
            hovertemplate="日期: %{x}<br>" + unit_label + ": %{y:.2f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers+text",
            name="未来 5 日条件波动率预测",
            line={"color": "#F59E0B", "width": 2.6, "dash": "dash"},
            marker={"color": "#FB7185", "size": [0, 8, 8, 8, 8, 8], "line": {"color": "#F8FAFC", "width": 1}},
            text=["", *[f"{v:.2f}%" for v in fc_vals]],
            textposition="top center",
            textfont={"color": "#FDE68A", "size": 10},
            hovertemplate="预测节点: %{x}<br>预测" + unit_label + ": %{y:.2f}%<extra></extra>",
        )
    )

    if uncond_val is not None and math.isfinite(uncond_val):
        fig.add_hline(
            y=float(uncond_val),
            line_width=1.4,
            line_dash="dot",
            line_color="rgba(168, 85, 247, 0.75)",
            annotation_text=f"长期均衡波动率 {uncond_val:.2f}%",
            annotation_position="top left",
            annotation_font={"color": "#C084FC", "size": 11},
        )

    fig.add_vrect(
        x0=hist_dates[-1],
        x1=fc_labels[-1],
        fillcolor="rgba(245, 158, 11, 0.08)",
        line_width=0,
        annotation_text="未来 5 日预测区",
        annotation_position="top right",
        annotation_font={"color": "#F59E0B", "size": 11},
    )

    fig.update_layout(
        title={
            "text": (
                f"{display_name} GARCH(1,1) 历史条件波动率与未来 5 日预测 "
                f"（{garch_res['mean_spec']} / {garch_res['dist_spec']}）"
            ),
            "font": {"size": 14, "color": "#F8FAFC"},
            "x": 0.01,
            "xanchor": "left",
        },
        height=450,
        margin={"l": 16, "r": 16, "t": 54, "b": 26},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        hovermode="x unified",
        xaxis={
            "type": "category",
            "nticks": 12,
            "title": "交易日 / 预测步长",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.08)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8", "size": 11},
        },
        yaxis={
            "title": unit_label,
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
            "rangemode": "tozero",
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def render_timeseries_lab_page() -> None:
    """Module 3: Time-series diagnostics (ADF, Hurst, Skew/Kurtosis) & GARCH(1,1)."""
    render_page_header(MENU_TIMESERIES_LAB, status_tag="ECONOMETRICS · WATCHLIST LINKED")

    watchlist_codes: list[str] = list(st.session_state.watchlist)
    default_ts_code = watchlist_codes[0] if watchlist_codes else "600519"
    st.session_state.setdefault("qp_ts_selected_code", default_ts_code)

    current_code: str = st.session_state["qp_ts_selected_code"]
    with st.spinner("正在加载全 A 股代码/名称索引（24 小时内存缓存）..."):
        search_idx = get_global_stock_search_index(extra_codes=[current_code, *watchlist_codes])

    if search_idx["snapshot_error"]:
        st.warning(f"全市场快照暂不可用（{search_idx['snapshot_error']}），已降级为内置标的索引。")

    search_options: list[str] = search_idx["options"]
    label_to_code: dict[str, str] = search_idx["label_to_code"]
    code_to_label: dict[str, str] = search_idx["code_to_label"]
    code_to_name: dict[str, str] = search_idx["code_to_name"]

    # 1. Watchlist Quick-Switch Bar (horizontal button pills synced with st.session_state.watchlist)
    st.markdown('<div class="qp-section-title">⭐ 自选池快捷查看（点击一键切换标的）</div>', unsafe_allow_html=True)
    if watchlist_codes:
        per_row = min(6, max(1, len(watchlist_codes)))
        for row_start in range(0, len(watchlist_codes), per_row):
            chunk = watchlist_codes[row_start : row_start + per_row]
            btn_cols = st.columns(per_row)
            for col_obj, wl_code in zip(btn_cols, chunk):
                wl_name = code_to_name.get(wl_code, KNOWN_STOCK_NAMES.get(wl_code, wl_code))
                is_active = wl_code == current_code
                btn_text = f"● {wl_name} ({wl_code})" if is_active else f"{wl_name} ({wl_code})"
                with col_obj:
                    st.button(
                        btn_text,
                        key=f"qp_ts_wl_btn_{wl_code}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        on_click=_select_ts_stock,
                        args=(wl_code, code_to_label),
                    )
    else:
        st.caption("当前自选池为空，可前往「⭐ 我的自选池」添加关注标的，或直接通过下方全市场搜索框查询。")

    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)

    # 2. Full-market fuzzy search selectbox + model parameters
    default_label = code_to_label.get(current_code, search_options[0])
    if "qp_ts_search_box" not in st.session_state or st.session_state["qp_ts_search_box"] not in search_options:
        st.session_state["qp_ts_search_box"] = default_label

    c_search, c_range, c_dist = st.columns([2.6, 1.2, 1.5])
    with c_search:
        selected_label = st.selectbox(
            "🔍 全 A 股代码 / 名称模糊搜索（查看自选池以外的任意股票）",
            options=search_options,
            key="qp_ts_search_box",
            on_change=_sync_ts_from_search_box,
            args=(label_to_code,),
        )
    with c_range:
        ts_range_label = st.selectbox(
            "样本区间",
            options=list(TS_RANGE_OPTIONS.keys()),
            index=0,
            key="qp_ts_range",
        )
    with c_dist:
        dist_label = st.selectbox(
            "GARCH 残差分布",
            options=list(GARCH_DIST_OPTIONS.keys()),
            index=0,
            key="qp_ts_garch_dist",
        )

    code = label_to_code.get(selected_label, current_code)
    st.session_state["qp_ts_selected_code"] = code

    days = TS_RANGE_OPTIONS[ts_range_label]
    garch_dist = GARCH_DIST_OPTIONS[dist_label]

    with st.spinner(f"正在在线拉取 {selected_label} 日线数据并执行时间序列检验与 GARCH(1,1) 拟合..."):
        try:
            # Lazy import heavy econometrics libraries (statsmodels, arch, scipy)
            from timeseries import analyze_time_series

            raw_df = fetch_stock_daily(symbol=code, days=days, adjust="qfq")
            ts_res = analyze_time_series(raw_df, forecast_horizon=5, garch_dist=garch_dist)
        except Exception as exc:
            st.error(str(exc))
            return

    stock_name = code_to_name.get(code) or get_stock_short_name(code)
    display_name = f"{stock_name} ({code})" if stock_name != code else code

    adf = ts_res["adf"]
    dist_stats = ts_res["dist"]
    hurst_info = ts_res["hurst"]
    garch_res = ts_res["garch"]
    log_returns: pd.Series = ts_res["log_returns"]

    source_name = raw_df.attrs.get("source", "AkShare 在线行情")
    start_str = pd.Timestamp(log_returns.index[0]).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(log_returns.index[-1]).strftime("%Y-%m-%d")

    st.markdown(
        f"""
        <div class="qp-quote-banner">
            <span class="qp-quote-title">{html.escape(display_name)} · 对数收益率时间序列诊断</span>
            <span class="qp-quote-meta">
                样本 {start_str} ~ {end_str} ({dist_stats['count']} 日对数收益率) ｜ 数据源: {html.escape(source_name)}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI cards: ADF stationarity, Hurst exponent, Skew/Kurtosis, and GARCH 5-day forecast summary
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.metric(
            label="ADF 检验统计量",
            value=_format_float(adf["statistic"], digits=3),
            delta=f"p = {adf['pvalue']:.4f}",
            delta_color="off",
            help="Augmented Dickey-Fuller 单位根检验统计量，越负且 p 值越小，平稳性越强",
        )
    with k2:
        crit_5 = adf["critical_values"].get("5%", float("nan"))
        st.metric(
            label="平稳性结论",
            value="平稳序列" if adf["is_stationary"] else "非平稳",
            delta=f"5%临界值 {_format_float(crit_5, digits=2)}",
            delta_color="off",
            help=f"AIC 最优滞后阶数 {adf['used_lag']}，{adf['conclusion']}",
        )
    with k3:
        st.metric(
            label="Hurst 指数 (R/S)",
            value=_format_float(hurst_info["hurst"], digits=3),
            delta=hurst_info["regime"],
            delta_color="off",
            help="重标极差法估计：H > 0.55 倾向趋势持续，H < 0.45 倾向均值回归，H ≈ 0.50 近似随机游走",
        )
    with k4:
        st.metric(
            label="收益率偏度 (Skew)",
            value=_format_signed_number(dist_stats["skewness"], digits=3),
            delta=dist_stats["skew_label"],
            delta_color="off",
            help="样本偏度：正值表示右尾更长，负值表示左尾极端下跌风险更大",
        )
    with k5:
        st.metric(
            label="超额峰度 (Kurtosis)",
            value=_format_signed_number(dist_stats["excess_kurtosis"], digits=3),
            delta=dist_stats["kurt_label"],
            delta_color="off",
            help="Fisher 超额峰度（正态分布为 0）；大于 0 代表金融序列典型的尖峰厚尾特征",
        )
    with k6:
        if garch_res["converged"]:
            fc_mean_daily = float(garch_res["forecast_df"]["vol_daily_pct"].mean())
            pers = garch_res["persistence"]
            st.metric(
                label="未来5日预测日波动",
                value=f"{fc_mean_daily:.2f}%",
                delta=f"α+β = {_format_float(pers, digits=3)}",
                delta_color="off",
                help="GARCH(1,1) 未来 5 个交易日预测日度条件波动率均值；α+β 越接近 1 波动聚集持续性越强",
            )
        else:
            st.metric(
                label="未来5日预测日波动",
                value="--",
                delta="模型未收敛",
                delta_color="off",
            )

    # Chart 1: Log-return Histogram + Normal Distribution Fit
    st.markdown('<div class="qp-section-title">对数收益率分布与正态拟合检验</div>', unsafe_allow_html=True)
    dist_fig = build_return_distribution_figure(dist_stats=dist_stats, display_name=display_name)
    st.plotly_chart(dist_fig, use_container_width=True)

    # Chart 2: GARCH(1,1) Historical Conditional Volatility + 5-day Forecast
    st.markdown('<div class="qp-section-title">GARCH(1,1) 条件波动率与未来 5 日预测走势</div>', unsafe_allow_html=True)
    if not garch_res["converged"]:
        st.warning(garch_res.get("error", "GARCH(1,1) 拟合失败，请尝试切换样本区间或残差分布。"))
    else:
        if not garch_res.get("strict_converged", True):
            st.info(
                f"提示：优化器返回非零收敛标记（code={garch_res['convergence_flag']}），"
                "已展示当前最佳有效拟合结果，可切换至近 2 年样本或学生 t 分布以获得更稳定收敛。"
            )

        vol_unit_choice = st.radio(
            "波动率展示口径",
            options=["日度条件波动率 (%)", "年化条件波动率 (%)"],
            index=0,
            horizontal=True,
            key="qp_ts_vol_unit",
        )
        garch_fig = build_garch_volatility_figure(
            garch_res=garch_res,
            display_name=display_name,
            annualized=(vol_unit_choice == "年化条件波动率 (%)"),
        )
        st.plotly_chart(garch_fig, use_container_width=True)

        fc_col, param_col = st.columns([1.25, 1.0])
        with fc_col:
            fc_table = garch_res["forecast_df"].copy()
            fc_table["预计交易日"] = pd.to_datetime(fc_table["date"]).dt.strftime("%Y-%m-%d")
            fc_table["单日 95% 区间 (±1.96σ)"] = fc_table["vol_daily_pct"].apply(lambda v: f"±{1.96 * v:.2f}%")
            fc_display = fc_table[["step", "预计交易日", "vol_daily_pct", "vol_ann_pct", "单日 95% 区间 (±1.96σ)"]].rename(
                columns={
                    "step": "预测步长",
                    "vol_daily_pct": "预测日度波动率(%)",
                    "vol_ann_pct": "折算年化波动率(%)",
                }
            )
            st.markdown("**未来 5 个交易日 GARCH(1,1) 条件波动率预测明细**")
            st.dataframe(
                fc_display.style.format(
                    {"预测日度波动率(%)": "{:.3f}", "折算年化波动率(%)": "{:.2f}"},
                    na_rep="--",
                ),
                use_container_width=True,
                hide_index=True,
            )

        with param_col:
            st.markdown("**ADF / 正态性 / GARCH(1,1) 估计参数摘要**")
            diag_rows = [
                ("ADF 临界值 (1% / 5% / 10%)", f"{adf['critical_values'].get('1%', float('nan')):.2f} / {adf['critical_values'].get('5%', float('nan')):.2f} / {adf['critical_values'].get('10%', float('nan')):.2f}"),
                ("Jarque-Bera 正态性检验", f"JB={dist_stats['jb_stat']:.2f} (p={dist_stats['jb_pvalue']:.4f})"),
                ("GARCH ω (常数项)", _format_float(garch_res["omega"], digits=5)),
                ("GARCH α[1] (冲击项)", _format_float(garch_res["alpha"], digits=4)),
                ("GARCH β[1] (持续项)", _format_float(garch_res["beta"], digits=4)),
                ("波动持续性 (α + β)", _format_float(garch_res["persistence"], digits=4)),
                ("模型信息准则 (AIC / BIC)", f"{garch_res['aic']:.2f} / {garch_res['bic']:.2f}"),
            ]
            st.dataframe(
                pd.DataFrame(diag_rows, columns=["统计量 / 参数", "估计值"]),
                use_container_width=True,
                hide_index=True,
            )


def build_pcr_gauge_figure(
    composite_pcr: float,
    rating: str,
    underlying_name: str,
) -> go.Figure:
    """Build Plotly PCR sentiment gauge chart for ETF options."""
    gauge_val = float(composite_pcr) if math.isfinite(composite_pcr) else 1.0
    clamped_max = max(1.8, round(gauge_val + 0.3, 1))

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=gauge_val,
            number={
                "valueformat": ".3f",
                "font": {"size": 36, "color": "#F8FAFC", "family": "JetBrains Mono, Consolas, monospace"},
            },
            title={
                "text": (
                    f"{underlying_name} 综合 PCR 情绪仪表盘<br>"
                    f"<span style='font-size:13px;color:#38BDF8'>情绪评级：{rating}</span>"
                ),
                "font": {"size": 14, "color": "#CBD5E1"},
            },
            gauge={
                "axis": {
                    "range": [0.3, clamped_max],
                    "tickwidth": 1,
                    "tickcolor": "#64748B",
                    "tickfont": {"color": "#94A3B8", "size": 11},
                },
                "bar": {"color": "#38BDF8", "thickness": 0.24},
                "bgcolor": "rgba(11, 17, 30, 0.85)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.22)",
                "steps": [
                    {"range": [0.3, 0.7], "color": "rgba(239, 68, 68, 0.34)"},
                    {"range": [0.7, 0.9], "color": "rgba(245, 158, 11, 0.28)"},
                    {"range": [0.9, 1.1], "color": "rgba(56, 189, 248, 0.24)"},
                    {"range": [1.1, 1.3], "color": "rgba(16, 185, 129, 0.26)"},
                    {"range": [1.3, clamped_max], "color": "rgba(16, 185, 129, 0.48)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.8,
                    "value": gauge_val,
                },
            },
        )
    )
    fig.update_layout(
        height=355,
        margin={"l": 20, "r": 20, "t": 72, "b": 16},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        font={"color": "#CBD5E1"},
    )
    return fig


def build_volatility_smile_figure(
    chain_df: pd.DataFrame,
    spot_price: float,
    underlying_name: str,
    expiry_month: str,
    standard_only: bool = True,
) -> go.Figure:
    """Build Plotly Implied Volatility Smile curve (Call IV & Put IV across strikes)."""
    plot_df = chain_df.dropna(subset=["iv_pct"]).copy()
    if standard_only and "is_adjusted" in plot_df.columns and (~plot_df["is_adjusted"]).any():
        plot_df = plot_df.loc[~plot_df["is_adjusted"]]

    calls = (
        plot_df.loc[plot_df["option_type"] == "call"]
        .groupby("strike", as_index=False)["iv_pct"]
        .mean()
        .sort_values("strike")
    )
    puts = (
        plot_df.loc[plot_df["option_type"] == "put"]
        .groupby("strike", as_index=False)["iv_pct"]
        .mean()
        .sort_values("strike")
    )

    fig = go.Figure()
    if not calls.empty:
        fig.add_trace(
            go.Scatter(
                x=calls["strike"],
                y=calls["iv_pct"],
                mode="lines+markers",
                name="认购隐含波动率 (Call IV)",
                line={"color": "#EF4444", "width": 2.3},
                marker={"size": 7, "color": "#EF4444", "line": {"color": "#F8FAFC", "width": 0.8}},
                hovertemplate="行权价 K: %{x:.3f}<br>Call IV: %{y:.2f}%<extra></extra>",
            )
        )
    if not puts.empty:
        fig.add_trace(
            go.Scatter(
                x=puts["strike"],
                y=puts["iv_pct"],
                mode="lines+markers",
                name="认沽隐含波动率 (Put IV)",
                line={"color": "#10B981", "width": 2.3},
                marker={"size": 7, "color": "#10B981", "line": {"color": "#F8FAFC", "width": 0.8}},
                hovertemplate="行权价 K: %{x:.3f}<br>Put IV: %{y:.2f}%<extra></extra>",
            )
        )

    fig.add_vline(
        x=spot_price,
        line_width=1.6,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text=f"标的现价 {spot_price:.3f}",
        annotation_position="top right",
        annotation_font={"color": "#38BDF8", "size": 11},
    )

    fig.update_layout(
        title={
            "text": f"{underlying_name} ({expiry_month}) 隐含波动率微笑曲线（BSM + Brent 反解）",
            "font": {"size": 14, "color": "#F8FAFC"},
            "x": 0.01,
            "xanchor": "left",
        },
        height=390,
        margin={"l": 16, "r": 16, "t": 52, "b": 24},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        hovermode="x unified",
        xaxis={
            "title": "行权价 K (元)",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.09)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
        },
        yaxis={
            "title": "年化隐含波动率 IV (%)",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def build_bsm_sensitivity_figure(
    model: BlackScholesModel,
    spot: float,
    strike: float,
    time_to_maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
) -> go.Figure:
    """Build interactive BSM theoretical price & Delta profile across underlying spot levels."""
    low_s = max(0.5, spot * 0.78)
    high_s = spot * 1.22
    s_grid = [low_s + (high_s - low_s) * i / 60.0 for i in range(61)]
    prices = [model.price(s, strike, time_to_maturity, rate, volatility, option_type) for s in s_grid]
    deltas = [model.greeks(s, strike, time_to_maturity, rate, volatility, option_type)["delta"] for s in s_grid]
    payoffs = [
        max(s - strike, 0.0) if option_type == "call" else max(strike - s, 0.0)
        for s in s_grid
    ]

    cur_price = model.price(spot, strike, time_to_maturity, rate, volatility, option_type)
    dir_label = "看涨期权 (Call)" if option_type == "call" else "看跌期权 (Put)"

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=s_grid,
            y=prices,
            mode="lines",
            name="BSM 理论价格",
            line={"color": "#38BDF8", "width": 2.5},
            hovertemplate="标的现价 S: %{x:.3f}<br>理论价格: ¥%{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=s_grid,
            y=payoffs,
            mode="lines",
            name="到期内在价值",
            line={"color": "rgba(148, 163, 184, 0.65)", "width": 1.5, "dash": "dot"},
            hovertemplate="到期内在价值: ¥%{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=[spot],
            y=[cur_price],
            mode="markers",
            name="当前参数点",
            marker={"color": "#FB7185", "size": 10, "line": {"color": "#F8FAFC", "width": 1.5}},
            hovertemplate="当前 S=%{x:.3f}<br>理论价=¥%{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=s_grid,
            y=deltas,
            mode="lines",
            name="Delta (右轴)",
            line={"color": "#F59E0B", "width": 1.9, "dash": "dash"},
            hovertemplate="Delta: %{y:+.4f}<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.add_vline(
        x=strike,
        line_width=1.3,
        line_dash="dash",
        line_color="rgba(168, 85, 247, 0.70)",
        annotation_text=f"行权价 K={strike:.2f}",
        annotation_position="top left",
        annotation_font={"color": "#C084FC", "size": 11},
    )

    fig.update_layout(
        title={
            "text": f"BSM {dir_label} 价格与 Delta 敏感度曲线",
            "font": {"size": 14, "color": "#F8FAFC"},
            "x": 0.01,
            "xanchor": "left",
        },
        height=350,
        margin={"l": 16, "r": 16, "t": 48, "b": 22},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        hovermode="x unified",
        xaxis={
            "title": "标的资产价格 S (元)",
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.08)",
            "linecolor": "rgba(148, 163, 184, 0.22)",
            "tickfont": {"color": "#94A3B8"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    fig.update_yaxes(
        title_text="期权价格 (元)",
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        tickfont={"color": "#94A3B8"},
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Delta",
        showgrid=False,
        tickfont={"color": "#F59E0B"},
        secondary_y=True,
    )
    return fig


def _apply_live_atm_to_bsm(spot: float, strike: float, days: int, iv_pct: float, rate_pct: float) -> None:
    st.session_state["qp_bsm_spot"] = round(min(max(spot, 1.0), 10.0), 3)
    st.session_state["qp_bsm_strike"] = round(min(max(strike, 1.0), 10.0), 2)
    st.session_state["qp_bsm_days"] = int(min(max(days, 1), 365))
    if math.isfinite(iv_pct):
        st.session_state["qp_bsm_vol"] = round(min(max(iv_pct, 5.0), 80.0), 1)
    st.session_state["qp_bsm_rate"] = round(min(max(rate_pct, 0.0), 8.0), 1)


def render_options_sentiment_page() -> None:
    """Module 4: Live ETF option chain PCR sentiment, IV smile, and interactive BSM pricer."""
    render_page_header(MENU_OPTIONS_SENTIMENT, status_tag="DERIVATIVES · BSM + LIVE OPTION CHAIN")

    # Lazy import scipy-backed options pricing engine only when visiting Module 4
    from options_engine import BlackScholesModel, analyze_option_chain

    bsm_model = BlackScholesModel()

    # 1. Top option chain selector bar
    top_c1, top_c2, top_c3, top_c4 = st.columns([1.8, 1.3, 1.4, 1.1])
    with top_c1:
        underlying_label = st.selectbox(
            "期权标的 ETF",
            options=list(OPTION_UNDERLYING_LABELS.keys()),
            index=0,
            key="qp_opt_underlying",
        )
    underlying_code = OPTION_UNDERLYING_LABELS[underlying_label]

    expiries: list[str] = []
    expiry_error = ""
    try:
        expiries = fetch_etf_option_expiries(underlying_code)
    except Exception as exc:
        expiry_error = str(exc)

    with top_c2:
        if expiries:
            selected_expiry = st.selectbox(
                "合约到期月份",
                options=expiries,
                index=0,
                key=f"qp_opt_expiry_{underlying_code}",
            )
        else:
            selected_expiry = None
            st.selectbox("合约到期月份", options=["暂无可用月份"], index=0, disabled=True)
    with top_c3:
        chain_rf_pct = st.slider(
            "反解 IV 无风险利率 (%)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.1,
            key="qp_opt_rf",
        )
    with top_c4:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 刷新期权链", use_container_width=True, key="qp_opt_refresh"):
            fetch_etf_option_expiries.clear()
            fetch_etf_option_chain.clear()

    # 2. Upper Half: Online Option Chain PCR Sentiment Dashboard + IV Smile
    live_sync_params: tuple[float, float, int, float, float] | None = None

    if expiry_error or not selected_expiry:
        st.error(f"在线获取期权到期月份失败：{expiry_error or '无可用合约'}。下方交互式 BSM 计算器仍可正常使用。")
    else:
        with st.spinner(f"正在通过 AkShare 在线拉取 {underlying_label} {selected_expiry} 期权链并反解隐含波动率..."):
            try:
                chain_payload = fetch_etf_option_chain(
                    underlying_code=underlying_code,
                    expiry_month=selected_expiry,
                )
                analysis = analyze_option_chain(
                    chain_df=chain_payload["chain_df"],
                    spot_price=chain_payload["spot_price"],
                    days_to_expiry=chain_payload["days_to_expiry"],
                    risk_free_rate=chain_rf_pct / 100.0,
                    model=bsm_model,
                )
            except Exception as exc:
                st.error(f"在线期权链拉取或计算失败：{exc}")
                chain_payload = None
                analysis = None

        if chain_payload and analysis:
            spot_p = chain_payload["spot_price"]
            spot_pct = chain_payload["spot_pct_chg"]
            dte = chain_payload["days_to_expiry"]
            exp_date = chain_payload["expiry_date"]
            u_name = chain_payload["underlying_name"]
            sentiment = analysis["sentiment"]

            live_sync_params = (
                spot_p,
                analysis["atm_strike"],
                dte,
                analysis["atm_iv"] * 100.0 if math.isfinite(analysis["atm_iv"]) else 22.0,
                chain_rf_pct,
            )

            st.markdown(
                f"""
                <div class="qp-quote-banner">
                    <span class="qp-quote-title">
                        {html.escape(u_name)} ({underlying_code}) 现价 ¥{spot_p:.3f}
                        （{_format_signed_number(spot_pct, suffix="%")}）｜ 到期月份 {html.escape(selected_expiry)}
                    </span>
                    <span class="qp-quote-meta">
                        到期日 {html.escape(exp_date)} (剩余 {dte} 天) ｜ 合约 {len(analysis['chain_df'])} 个 (有效 IV {analysis['valid_iv_count']} 个) ｜ {html.escape(chain_payload['source'])}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 6 PCR & IV Sentiment KPI Cards
            o1, o2, o3, o4, o5, o6 = st.columns(6)
            with o1:
                st.metric(
                    label="成交量 PCR",
                    value=_format_float(analysis["volume_pcr"], digits=3),
                    delta=f"沽 {analysis['put_volume']:,.0f} / 购 {analysis['call_volume']:,.0f}",
                    delta_color="off",
                    help="认沽期权总成交量 / 认购期权总成交量",
                )
            with o2:
                st.metric(
                    label="持仓量 PCR",
                    value=_format_float(analysis["oi_pcr"], digits=3),
                    delta=f"沽 {analysis['put_oi']:,.0f} / 购 {analysis['call_oi']:,.0f}",
                    delta_color="off",
                    help="认沽期权总持仓量 / 认购期权总持仓量",
                )
            with o3:
                st.metric(
                    label="综合 PCR",
                    value=_format_float(analysis["composite_pcr"], digits=3),
                    delta="量仓等权均值",
                    delta_color="off",
                    help="成交量 PCR 与持仓量 PCR 的等权综合情绪指标",
                )
            with o4:
                st.metric(
                    label="市场情绪评级",
                    value=sentiment["rating"],
                    delta=f"剩余 {dte} 天",
                    delta_color="off",
                )
            with o5:
                st.metric(
                    label="平值隐含波动率",
                    value=_format_pct(analysis["atm_iv"]),
                    delta=f"ATM K={analysis['atm_strike']:.2f}",
                    delta_color="off",
                    help="最接近标的现价的平值合约年化隐含波动率（Brent 反解）",
                )
            with o6:
                st.metric(
                    label="虚值隐波偏度",
                    value=_format_pct(analysis["iv_skew"], signed=True),
                    delta="OTM Put - Call",
                    delta_color="off",
                    help="虚值认沽均隐波减去虚值认购均隐波，正值代表下行保护溢价更高",
                )

            st.markdown('<div class="qp-section-title">PCR 情绪仪表盘与隐含波动率微笑曲线</div>', unsafe_allow_html=True)
            g_col, s_col = st.columns([1.05, 1.75])
            with g_col:
                gauge_fig = build_pcr_gauge_figure(
                    composite_pcr=analysis["composite_pcr"],
                    rating=sentiment["rating"],
                    underlying_name=u_name,
                )
                st.plotly_chart(gauge_fig, use_container_width=True)
                st.info(f"情绪研判：{sentiment['summary']}")

            with s_col:
                has_adjusted = bool(analysis["chain_df"]["is_adjusted"].any())
                standard_only = st.checkbox(
                    "仅绘制标准合约（过滤分红调整 A/B 合约以保持微笑曲线平滑）",
                    value=True,
                    disabled=not has_adjusted,
                    key="qp_opt_std_only",
                )
                smile_fig = build_volatility_smile_figure(
                    chain_df=analysis["chain_df"],
                    spot_price=spot_p,
                    underlying_name=u_name,
                    expiry_month=selected_expiry,
                    standard_only=standard_only,
                )
                st.plotly_chart(smile_fig, use_container_width=True)

            with st.expander("📋 查看在线期权链合约行情、反解 IV 与 Greeks 明细", expanded=False):
                opt_tbl = analysis["chain_df"].copy()
                opt_tbl["类型"] = opt_tbl["option_type"].map({"call": "认购 (Call)", "put": "认沽 (Put)"})
                opt_display = opt_tbl[
                    [
                        "contract_code",
                        "contract_name",
                        "类型",
                        "strike",
                        "last_price",
                        "mid_price",
                        "volume",
                        "open_interest",
                        "iv_pct",
                        "delta",
                        "gamma",
                        "vega",
                        "theta",
                        "rho",
                    ]
                ].rename(
                    columns={
                        "contract_code": "合约代码",
                        "contract_name": "合约简称",
                        "strike": "行权价",
                        "last_price": "最新价",
                        "mid_price": "中间价",
                        "volume": "成交量",
                        "open_interest": "持仓量",
                        "iv_pct": "隐波IV(%)",
                        "delta": "Delta",
                        "gamma": "Gamma",
                        "vega": "Vega",
                        "theta": "Theta(日)",
                        "rho": "Rho",
                    }
                )
                st.dataframe(
                    opt_display.style.format(
                        {
                            "行权价": "{:.3f}",
                            "最新价": "{:.4f}",
                            "中间价": "{:.4f}",
                            "成交量": "{:,.0f}",
                            "持仓量": "{:,.0f}",
                            "隐波IV(%)": "{:.2f}",
                            "Delta": "{:+.4f}",
                            "Gamma": "{:.4f}",
                            "Vega": "{:.4f}",
                            "Theta(日)": "{:+.4f}",
                            "Rho": "{:+.4f}",
                        },
                        na_rep="--",
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    # 3. Lower Half: Interactive Black-Scholes-Merton Pricing & Greeks Calculator
    st.markdown('<div class="qp-section-title">交互式 Black-Scholes-Merton (BSM) 期权定价与 Greeks 计算器</div>', unsafe_allow_html=True)

    st.session_state.setdefault("qp_bsm_spot", 3.00)
    st.session_state.setdefault("qp_bsm_strike", 3.00)
    st.session_state.setdefault("qp_bsm_days", 30)
    st.session_state.setdefault("qp_bsm_vol", 22.0)
    st.session_state.setdefault("qp_bsm_rate", 2.0)

    if live_sync_params is not None:
        sync_col, _ = st.columns([1.6, 3.4])
        with sync_col:
            st.button(
                "📌 同步当前标的平值 (ATM) 参数到计算器",
                use_container_width=True,
                key="qp_bsm_sync_btn",
                on_click=_apply_live_atm_to_bsm,
                args=live_sync_params,
            )

    b_row1_1, b_row1_2, b_row1_3 = st.columns(3)
    with b_row1_1:
        bsm_spot = st.slider(
            "标的现价 S (元)",
            min_value=1.00,
            max_value=10.00,
            step=0.01,
            key="qp_bsm_spot",
        )
    with b_row1_2:
        bsm_strike = st.slider(
            "行权价 K (元)",
            min_value=1.00,
            max_value=10.00,
            step=0.05,
            key="qp_bsm_strike",
        )
    with b_row1_3:
        bsm_days = st.slider(
            "剩余到期时间 T (自然日)",
            min_value=1,
            max_value=365,
            step=1,
            key="qp_bsm_days",
        )

    b_row2_1, b_row2_2, b_row2_3 = st.columns(3)
    with b_row2_1:
        bsm_vol_pct = st.slider(
            "年化波动率 σ (%)",
            min_value=5.0,
            max_value=80.0,
            step=0.5,
            key="qp_bsm_vol",
        )
    with b_row2_2:
        bsm_rate_pct = st.slider(
            "无风险利率 r (%)",
            min_value=0.0,
            max_value=8.0,
            step=0.1,
            key="qp_bsm_rate",
        )
    with b_row2_3:
        bsm_dir_label = st.radio(
            "期权类型",
            options=["看涨期权 (Call)", "看跌期权 (Put)"],
            index=0,
            horizontal=True,
            key="qp_bsm_dir",
        )

    opt_type: OptionType = "call" if "Call" in bsm_dir_label else "put"
    t_years = bsm_days / 365.0
    sigma = bsm_vol_pct / 100.0
    rate = bsm_rate_pct / 100.0

    theo_price = bsm_model.price(bsm_spot, bsm_strike, t_years, rate, sigma, opt_type)
    greeks = bsm_model.greeks(bsm_spot, bsm_strike, t_years, rate, sigma, opt_type)
    intrinsic = max(bsm_spot - bsm_strike, 0.0) if opt_type == "call" else max(bsm_strike - bsm_spot, 0.0)
    time_value = max(theo_price - intrinsic, 0.0)

    g1, g2, g3, g4, g5, g6 = st.columns(6)
    with g1:
        st.metric(
            label=f"理论价格 ({'Call' if opt_type == 'call' else 'Put'})",
            value=f"¥{theo_price:.4f}",
            delta=f"时间价值 ¥{time_value:.4f}",
            delta_color="off",
            help=f"内在价值 ¥{intrinsic:.4f} + 时间价值 ¥{time_value:.4f}",
        )
    with g2:
        st.metric(
            label="Delta (Δ)",
            value=f"{greeks['delta']:+.4f}",
            help="标的资产价格每变动 1 元，期权理论价格的近似变动量",
        )
    with g3:
        st.metric(
            label="Gamma (Γ)",
            value=f"{greeks['gamma']:.4f}",
            help="标的资产价格每变动 1 元，Delta 的近似变动量",
        )
    with g4:
        st.metric(
            label="Vega (ν)",
            value=f"{greeks['vega']:.4f}",
            help="年化波动率 σ 每上升 +1%（0.01），期权价格的近似变动量",
        )
    with g5:
        st.metric(
            label="Theta (Θ / 日)",
            value=f"{greeks['theta']:+.4f}",
            help="每经过 1 个自然日的时间价值衰减量",
        )
    with g6:
        st.metric(
            label="Rho (ρ)",
            value=f"{greeks['rho']:+.4f}",
            help="无风险利率 r 每上升 +1%（0.01），期权价格的近似变动量",
        )

    sens_fig = build_bsm_sensitivity_figure(
        model=bsm_model,
        spot=bsm_spot,
        strike=bsm_strike,
        time_to_maturity=t_years,
        rate=rate,
        volatility=sigma,
        option_type=opt_type,
    )
    st.plotly_chart(sens_fig, use_container_width=True)


def render_watchlist_page() -> None:
    """Module 0: Live Watchlist quote board backed by 5-minute full-market snapshot."""
    render_page_header(MENU_WATCHLIST, status_tag="SNAPSHOT · LIVE WATCHLIST (TTL 5m)")

    watchlist_codes: list[str] = list(st.session_state.watchlist)
    with st.spinner("正在按需加载全 A 股最新行情快照（5 分钟内存缓存）..."):
        search_idx = get_global_stock_search_index(extra_codes=watchlist_codes, include_snapshot=True)

    snapshot_df: pd.DataFrame = search_idx["snapshot_df"]
    snap_err: str = search_idx["snapshot_error"]
    search_options: list[str] = search_idx["options"]

    # Top toolbar: quick fuzzy search add + refresh snapshot
    tb_search, tb_add, tb_refresh = st.columns([3.0, 1.05, 1.25])
    with tb_search:
        st.selectbox(
            "🔍 快捷搜索全 A 股并添加到自选池（支持代码或中文简称模糊匹配）",
            options=search_options,
            index=None,
            placeholder="输入代码片段（如 6005）或中文简称（如 茅台）...",
            key="qp_wl_add_search",
        )
    with tb_add:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        st.button(
            "⭐ 加入自选",
            use_container_width=True,
            key="qp_wl_add_btn",
            on_click=_add_to_watchlist_from_search,
        )
    with tb_refresh:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 刷新最新行情", use_container_width=True, key="qp_wl_refresh_btn"):
            get_market_snapshot.clear()
            st.rerun()

    feedback = st.session_state.pop("qp_wl_feedback", None)
    if feedback:
        level, msg = feedback
        getattr(st, level, st.info)(msg)

    if snap_err:
        st.error(f"拉取全 A 股行情快照失败：{snap_err}")

    if not watchlist_codes:
        st.info("自选池当前为空。请通过上方搜索框添加股票，或一键恢复默认代表性自选标的。")
        st.button("↺ 恢复默认自选股", on_click=_restore_default_watchlist, key="qp_wl_restore_btn")
        return

    # Build O(1) snapshot lookup dict for instant watchlist rendering
    snap_lookup: dict[str, dict[str, Any]] = {}
    if not snapshot_df.empty:
        matched_df = snapshot_df.loc[snapshot_df["代码"].isin(watchlist_codes)]
        for rec in matched_df.to_dict("records"):
            snap_lookup[str(rec["代码"])] = rec

    rows_data: list[dict[str, Any]] = []
    for code in watchlist_codes:
        rec = snap_lookup.get(code)
        if rec:
            rows_data.append(rec)
        else:
            rows_data.append(
                {
                    "代码": code,
                    "名称": KNOWN_STOCK_NAMES.get(code, code),
                    "最新价": float("nan"),
                    "涨跌幅": float("nan"),
                    "涨跌额": float("nan"),
                    "成交额": float("nan"),
                    "换手率": float("nan"),
                    "市盈率": float("nan"),
                }
            )

    valid_pcts = [float(r["涨跌幅"]) for r in rows_data if pd.notna(r["涨跌幅"])]
    valid_amts = [float(r["成交额"]) for r in rows_data if pd.notna(r["成交额"])]
    up_cnt = sum(1 for v in valid_pcts if v > 0)
    down_cnt = sum(1 for v in valid_pcts if v < 0)
    avg_pct = sum(valid_pcts) / len(valid_pcts) if valid_pcts else float("nan")
    total_amt = sum(valid_amts) if valid_amts else float("nan")

    source_label = snapshot_df.attrs.get("source", "AkShare 全市场快照") if not snapshot_df.empty else "暂未获取"
    updated_at = snapshot_df.attrs.get("updated_at", "--") if not snapshot_df.empty else "--"

    st.markdown(
        f"""
        <div class="qp-quote-banner">
            <span class="qp-quote-title">我的自选实时行情看板（共 {len(rows_data)} 只标的）</span>
            <span class="qp-quote-meta">
                全市场覆盖 {len(snapshot_df):,} 只 A 股 ｜ 快照时间 {html.escape(str(updated_at))} ｜ {html.escape(str(source_label))}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Summary KPI strip
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("自选标的数", f"{len(rows_data)} 只", delta=f"已匹配 {len(snap_lookup)}/{len(rows_data)}", delta_color="off")
    with s2:
        st.metric("涨跌家数", f"{up_cnt} 涨 / {down_cnt} 跌", delta=f"平盘 {len(valid_pcts) - up_cnt - down_cnt} 只", delta_color="off")
    with s3:
        st.metric(
            "自选平均涨跌幅",
            _format_signed_number(avg_pct, suffix="%"),
            delta="红涨绿跌实时快照",
            delta_color="off",
        )
    with s4:
        st.metric("自选合计成交额", _format_amount_cn(total_amt), delta="免逐只请求 · 单次快照", delta_color="off")

    st.markdown('<div class="qp-section-title">自选股实时行情列表</div>', unsafe_allow_html=True)

    # Table header row
    col_weights = [0.95, 1.35, 1.05, 1.2, 1.0, 1.25, 1.15, 1.25, 0.85]
    hdr_cols = st.columns(col_weights)
    headers = ["股票代码", "股票名称", "最新价", "涨跌幅", "涨跌额", "成交额", "换手 / PE", "行情详情", "管理"]
    for col_obj, title in zip(hdr_cols, headers):
        with col_obj:
            st.markdown(f'<div class="qp-wl-head">{title}</div>', unsafe_allow_html=True)

    # Interactive quote rows with per-stock Jump & Remove buttons
    for rec in rows_data:
        code = str(rec["代码"])
        name = str(rec["名称"])
        price = float(rec["最新价"]) if pd.notna(rec["最新价"]) else float("nan")
        pct = float(rec["涨跌幅"]) if pd.notna(rec["涨跌幅"]) else float("nan")
        chg = float(rec["涨跌额"]) if pd.notna(rec["涨跌额"]) else float("nan")
        amt = float(rec["成交额"]) if pd.notna(rec["成交额"]) else float("nan")
        hsl = float(rec["换手率"]) if pd.notna(rec["换手率"]) else float("nan")
        pe = float(rec["市盈率"]) if pd.notna(rec["市盈率"]) else float("nan")

        text_cls, pill_cls = _cn_trend_classes(pct)
        price_str = f"¥{price:,.2f}" if math.isfinite(price) else "--"
        pct_str = _format_signed_number(pct, suffix="%")
        chg_str = _format_signed_number(chg)
        amt_str = _format_amount_cn(amt)
        hsl_str = f"{hsl:.2f}%" if math.isfinite(hsl) else "--"
        pe_str = f"{pe:.1f}" if math.isfinite(pe) else "--"

        r_cols = st.columns(col_weights)
        with r_cols[0]:
            st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-code">{html.escape(code)}</div>', unsafe_allow_html=True)
        with r_cols[1]:
            st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-name">{html.escape(name)}</div>', unsafe_allow_html=True)
        with r_cols[2]:
            st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-num {text_cls}">{price_str}</div>', unsafe_allow_html=True)
        with r_cols[3]:
            st.markdown(f'<div style="padding-top:0.25rem;"><span class="qp-chg-pill {pill_cls}">{pct_str}</span></div>', unsafe_allow_html=True)
        with r_cols[4]:
            st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-num {text_cls}">{chg_str}</div>', unsafe_allow_html=True)
        with r_cols[5]:
            st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-sub">{amt_str}</div>', unsafe_allow_html=True)
        with r_cols[6]:
            st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-sub">{hsl_str} / {pe_str}</div>', unsafe_allow_html=True)
        with r_cols[7]:
            st.button(
                "📊 查看详情",
                key=f"qp_wl_view_{code}",
                use_container_width=True,
                on_click=_jump_to_stock_detail,
                args=(code,),
            )
        with r_cols[8]:
            st.button(
                "🗑️ 移出",
                key=f"qp_wl_del_{code}",
                use_container_width=True,
                on_click=_remove_from_watchlist,
                args=(code,),
            )
        st.markdown('<div class="qp-wl-divider"></div>', unsafe_allow_html=True)


def _reset_scoring_weights() -> None:
    from scoring_model import FACTOR_SPECS

    for spec in FACTOR_SPECS:
        st.session_state[f"qp_w_{spec['key']}"] = int(spec["default_weight"])


def _select_scoring_stock(code: str, code_to_label: dict[str, str]) -> None:
    st.session_state["qp_score_selected_code"] = code
    if code in code_to_label:
        st.session_state["qp_score_search_box"] = code_to_label[code]
    else:
        st.session_state.pop("qp_score_search_box", None)


def _sync_scoring_from_search_box(label_to_code: dict[str, str]) -> None:
    picked = st.session_state.get("qp_score_search_box", "")
    if picked:
        st.session_state["qp_score_selected_code"] = label_to_code.get(
            picked, str(picked).split(" - ", 1)[0].strip()
        )


def _rating_badge_style(tone: str) -> str:
    styles = {
        "strong_bull": "color:#FCA5A5;background:rgba(239,68,68,0.18);border:1px solid rgba(239,68,68,0.45);",
        "bull": "color:#FDE68A;background:rgba(245,158,11,0.18);border:1px solid rgba(245,158,11,0.45);",
        "neutral": "color:#BAE6FD;background:rgba(56,189,248,0.14);border:1px solid rgba(56,189,248,0.38);",
        "bear": "color:#6EE7B7;background:rgba(52,211,153,0.15);border:1px solid rgba(52,211,153,0.40);",
        "strong_bear": "color:#34D399;background:rgba(16,185,129,0.22);border:1px solid rgba(16,185,129,0.50);",
    }
    return styles.get(tone, styles["neutral"])


def build_score_gauge_figure(
    total_score: float,
    rating: str,
    rating_color: str,
    display_name: str,
) -> go.Figure:
    """Build Plotly 0-100 multi-factor bullish/bearish gauge chart."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(total_score),
            number={
                "valueformat": ".1f",
                "suffix": " 分",
                "font": {"size": 36, "color": "#F8FAFC", "family": "JetBrains Mono, Consolas, monospace"},
            },
            title={
                "text": (
                    f"{display_name} 多空综合评分<br>"
                    f"<span style='font-size:14px;color:{rating_color};font-weight:700;'>评级：{rating}</span>"
                ),
                "font": {"size": 14, "color": "#CBD5E1"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 30, 45, 65, 80, 100],
                    "tickwidth": 1,
                    "tickcolor": "#64748B",
                    "tickfont": {"color": "#94A3B8", "size": 11},
                },
                "bar": {"color": rating_color, "thickness": 0.25},
                "bgcolor": "rgba(11, 17, 30, 0.86)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.22)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.42)"},
                    {"range": [30, 45], "color": "rgba(52, 211, 153, 0.24)"},
                    {"range": [45, 65], "color": "rgba(56, 189, 248, 0.22)"},
                    {"range": [65, 80], "color": "rgba(245, 158, 11, 0.28)"},
                    {"range": [80, 100], "color": "rgba(239, 68, 68, 0.38)"},
                ],
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 3},
                    "thickness": 0.82,
                    "value": float(total_score),
                },
            },
        )
    )
    fig.update_layout(
        height=370,
        margin={"l": 20, "r": 20, "t": 76, "b": 16},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        font={"color": "#CBD5E1"},
    )
    return fig


def build_factor_radar_figure(
    factor_scores: dict[str, float],
    display_name: str,
    factor_specs: list[dict[str, Any]],
) -> go.Figure:
    """Build Plotly 5-dimension factor score radar chart with 50-pt neutral baseline."""
    labels = [spec["name"] for spec in factor_specs]
    values = [float(factor_scores.get(spec["key"], 50.0)) for spec in factor_specs]

    # Close the radar polygon cleanly
    theta_closed = [*labels, labels[0]]
    r_closed = [*values, values[0]]
    neutral_closed = [50.0] * len(theta_closed)

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=neutral_closed,
            theta=theta_closed,
            mode="lines",
            name="中性基准 (50分)",
            line={"color": "rgba(148, 163, 184, 0.55)", "width": 1.4, "dash": "dash"},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=r_closed,
            theta=theta_closed,
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.22)",
            line={"color": "#38BDF8", "width": 2.4},
            marker={"size": 7, "color": "#F8FAFC", "line": {"color": "#38BDF8", "width": 2}},
            name="分项因子得分",
            hovertemplate="%{theta}: %{r:.1f} 分<extra></extra>",
        )
    )

    fig.update_layout(
        title={
            "text": f"{display_name} 五维度因子得分雷达图",
            "font": {"size": 14, "color": "#F8FAFC"},
            "x": 0.02,
            "xanchor": "left",
        },
        height=370,
        margin={"l": 48, "r": 48, "t": 58, "b": 28},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        polar={
            "bgcolor": "rgba(11, 17, 30, 0.85)",
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "tickvals": [20, 40, 60, 80, 100],
                "tickfont": {"color": "#94A3B8", "size": 10},
                "gridcolor": "rgba(148, 163, 184, 0.16)",
                "linecolor": "rgba(148, 163, 184, 0.20)",
            },
            "angularaxis": {
                "tickfont": {"color": "#E2E8F0", "size": 12},
                "gridcolor": "rgba(148, 163, 184, 0.18)",
                "linecolor": "rgba(148, 163, 184, 0.25)",
            },
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.06,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def render_scoring_model_page() -> None:
    """Module 5: 5-Factor academic equity scoring model, watchlist leaderboard & diagnosis."""
    render_page_header(MENU_SCORING_MODEL, status_tag="QUANT SCORING · 5-FACTOR ENGINE")

    # Lazy import scoring engine (avoids loading statsmodels/arch/scipy at homepage startup)
    from scoring_model import (
        DEFAULT_FACTOR_WEIGHTS,
        FACTOR_SPECS,
        clear_scoring_cache,
        evaluate_stock_multifactor,
        evaluate_stocks_multifactor_concurrent,
        normalize_factor_weights,
    )

    watchlist_codes: list[str] = list(st.session_state.watchlist)
    default_diag_code = watchlist_codes[0] if watchlist_codes else "600519"
    st.session_state.setdefault("qp_score_selected_code", default_diag_code)

    # Initialize weight sliders to academic defaults
    for spec in FACTOR_SPECS:
        st.session_state.setdefault(f"qp_w_{spec['key']}", int(spec["default_weight"]))

    # 1. Collapsible Academic Weight Configuration Panel
    with st.expander("⚙️ 模型权重配置与金融学术依据（支持实时调权并自动归一化至 100%）", expanded=False):
        theory_df = pd.DataFrame(
            [
                {
                    "评价维度": spec["name"],
                    "学术默认权重": f"{int(spec['default_weight'])}%",
                    "学术与量化依据": spec["theory"],
                }
                for spec in FACTOR_SPECS
            ]
        )
        st.dataframe(theory_df, use_container_width=True, hide_index=True)

        w_cols = st.columns(5)
        raw_weights: dict[str, float] = {}
        for col_obj, spec in zip(w_cols, FACTOR_SPECS):
            with col_obj:
                raw_weights[spec["key"]] = float(
                    st.slider(
                        f"{spec['name']}权重",
                        min_value=0,
                        max_value=60,
                        step=5,
                        key=f"qp_w_{spec['key']}",
                    )
                )

        norm_weights = normalize_factor_weights(raw_weights)
        raw_sum = sum(raw_weights.values())

        norm_bar_col, reset_btn_col = st.columns([3.8, 1.2])
        with norm_bar_col:
            norm_summary = " ｜ ".join(
                f"{spec['name']} {norm_weights[spec['key']] * 100:.1f}%" for spec in FACTOR_SPECS
            )
            if raw_sum <= 0:
                st.warning("所有权重均为 0，已自动回退至学术默认权重（总和 100%）。")
            else:
                st.caption(f"当前归一化生效权重（总和 100.0%）：{norm_summary}")
        with reset_btn_col:
            st.button(
                "↺ 恢复学术默认权重",
                use_container_width=True,
                key="qp_score_reset_weights_btn",
                on_click=_reset_scoring_weights,
            )

    # Read normalized weights even when expander is collapsed
    active_raw_weights = {
        spec["key"]: float(st.session_state.get(f"qp_w_{spec['key']}", DEFAULT_FACTOR_WEIGHTS[spec["key"]]))
        for spec in FACTOR_SPECS
    }
    norm_weights = normalize_factor_weights(active_raw_weights)

    # Load lightweight 24h-cached stock list index (no heavy full-market snapshot needed!)
    diag_code = st.session_state["qp_score_selected_code"]
    with st.spinner("正在加载全 A 股代码/名称索引（24 小时内存缓存）..."):
        search_idx = get_global_stock_search_index(extra_codes=[diag_code, *watchlist_codes], include_snapshot=False)

    search_options: list[str] = search_idx["options"]
    label_to_code: dict[str, str] = search_idx["label_to_code"]
    code_to_label: dict[str, str] = search_idx["code_to_label"]
    code_to_name: dict[str, str] = search_idx["code_to_name"]

    # =========================================================================
    # Section 1: ⭐ 自选池每日最新评分榜
    # =========================================================================
    hdr_left, hdr_right = st.columns([4.0, 1.1])
    with hdr_left:
        st.markdown('<div class="qp-section-title">⭐ 自选池每日最新评分榜（按综合得分从高到低排序）</div>', unsafe_allow_html=True)
    with hdr_right:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 刷新当日评分", use_container_width=True, key="qp_score_refresh_btn"):
            clear_scoring_cache()
            st.rerun()

    if not watchlist_codes:
        st.info("当前自选池为空，可前往「⭐ 我的自选池」添加关注股票，或直接体验下方单股深度评分诊断。")
    else:
        with st.spinner(f"正在 5 线程并发计算自选池 {len(watchlist_codes)} 只标的当日 5 维度综合评分..."):
            scored_list, failed_codes = evaluate_stocks_multifactor_concurrent(
                symbols=watchlist_codes,
                weights=active_raw_weights,
                max_workers=5,
            )

        board_rows: list[dict[str, Any]] = [
            {
                "code": res["code"],
                "name": code_to_name.get(res["code"], KNOWN_STOCK_NAMES.get(res["code"], res["code"])),
                "price": float(res["latest_close"]),
                "pct_chg": float(res["latest_pct_chg"]),
                "total_score": res["total_score"],
                "rating": res["rating"],
                "rating_tone": res["rating_tone"],
                "rating_color": res["rating_color"],
                "core_driver": res["core_driver_short"],
                "latest_date": res["latest_date"],
            }
            for res in scored_list
        ]

        if failed_codes:
            st.warning(f"以下自选标的暂未能完成评分：{', '.join(failed_codes)}")

        if board_rows:
            board_rows.sort(key=lambda r: r["total_score"], reverse=True)
            avg_score = sum(r["total_score"] for r in board_rows) / len(board_rows)
            bull_cnt = sum(1 for r in board_rows if r["total_score"] >= 65.0)
            bear_cnt = sum(1 for r in board_rows if r["total_score"] < 45.0)
            top_item = board_rows[0]

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.metric("自选池均分", f"{avg_score:.1f} 分", delta=f"共 {len(board_rows)} 只标的", delta_color="off")
            with b2:
                st.metric("最高分领跑", f"{top_item['name']}", delta=f"{top_item['total_score']:.1f} 分 ({top_item['rating']})", delta_color="off")
            with b3:
                st.metric("看涨阵营 (≥65分)", f"{bull_cnt} 只", delta=f"占比 {bull_cnt / len(board_rows) * 100:.0f}%", delta_color="off")
            with b4:
                st.metric("偏空阵营 (<45分)", f"{bear_cnt} 只", delta=f"最新交易日 {top_item['latest_date']}", delta_color="off")

            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

            # High-craft terminal leaderboard rows with inline progress bar & quick diagnose button
            col_w = [0.55, 0.9, 1.15, 0.95, 1.0, 1.45, 1.15, 2.3, 0.9]
            hdrs = ["排名", "代码", "名称", "最新价", "涨跌幅", "综合评分 (0-100)", "多空评级", "核心驱动因子", "深度诊断"]
            for c_obj, h_txt in zip(st.columns(col_w), hdrs):
                with c_obj:
                    st.markdown(f'<div class="qp-wl-head">{h_txt}</div>', unsafe_allow_html=True)

            for rank_idx, item in enumerate(board_rows, start=1):
                t_cls, p_cls = _cn_trend_classes(item["pct_chg"])
                sc = float(item["total_score"])
                bar_color = item["rating_color"]
                badge_css = _rating_badge_style(item["rating_tone"])

                rc = st.columns(col_w)
                with rc[0]:
                    rank_color = "#F59E0B" if rank_idx == 1 else ("#38BDF8" if rank_idx <= 3 else "#94A3B8")
                    st.markdown(
                        f'<div style="padding-top:0.42rem;font-family:JetBrains Mono,Consolas,monospace;font-weight:800;color:{rank_color};">#{rank_idx}</div>',
                        unsafe_allow_html=True,
                    )
                with rc[1]:
                    st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-code">{html.escape(item["code"])}</div>', unsafe_allow_html=True)
                with rc[2]:
                    st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-name">{html.escape(item["name"])}</div>', unsafe_allow_html=True)
                with rc[3]:
                    st.markdown(f'<div style="padding-top:0.42rem;" class="qp-wl-cell-num {t_cls}">¥{item["price"]:,.2f}</div>', unsafe_allow_html=True)
                with rc[4]:
                    st.markdown(
                        f'<div style="padding-top:0.26rem;"><span class="qp-chg-pill {p_cls}">{_format_signed_number(item["pct_chg"], suffix="%")}</span></div>',
                        unsafe_allow_html=True,
                    )
                with rc[5]:
                    st.markdown(
                        f"""
                        <div class="qp-score-wrap">
                            <span class="qp-score-val" style="color:{bar_color};">{sc:.1f} 分</span>
                            <div class="qp-score-track">
                                <div class="qp-score-fill" style="width:{sc:.1f}%;background:{bar_color};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with rc[6]:
                    st.markdown(
                        f'<div style="padding-top:0.30rem;"><span class="qp-rating-pill" style="{badge_css}">{html.escape(item["rating"])}</span></div>',
                        unsafe_allow_html=True,
                    )
                with rc[7]:
                    st.markdown(
                        f'<div style="padding-top:0.42rem;font-size:0.83rem;color:#CBD5E1;">{html.escape(item["core_driver"])}</div>',
                        unsafe_allow_html=True,
                    )
                with rc[8]:
                    st.button(
                        "🔎 诊断",
                        key=f"qp_score_diag_btn_{item['code']}",
                        use_container_width=True,
                        on_click=_select_scoring_stock,
                        args=(item["code"], code_to_label),
                    )
                st.markdown('<div class="qp-wl-divider"></div>', unsafe_allow_html=True)

    # =========================================================================
    # Section 2: 单股深度评分诊断（Gauge + 5D Radar + 中文研判明细）
    # =========================================================================
    st.markdown('<div class="qp-section-title">🔎 单股深度评分诊断</div>', unsafe_allow_html=True)

    current_diag_code: str = st.session_state["qp_score_selected_code"]

    # Quick-switch watchlist buttons
    if watchlist_codes:
        per_row = min(6, max(1, len(watchlist_codes)))
        for row_start in range(0, len(watchlist_codes), per_row):
            chunk = watchlist_codes[row_start : row_start + per_row]
            b_cols = st.columns(per_row)
            for col_obj, wl_code in zip(b_cols, chunk):
                wl_name = code_to_name.get(wl_code, KNOWN_STOCK_NAMES.get(wl_code, wl_code))
                is_active = wl_code == current_diag_code
                with col_obj:
                    st.button(
                        f"● {wl_name} ({wl_code})" if is_active else f"{wl_name} ({wl_code})",
                        key=f"qp_score_wl_pick_{wl_code}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        on_click=_select_scoring_stock,
                        args=(wl_code, code_to_label),
                    )

    default_diag_label = code_to_label.get(current_diag_code, search_options[0])
    if "qp_score_search_box" not in st.session_state or st.session_state["qp_score_search_box"] not in search_options:
        st.session_state["qp_score_search_box"] = default_diag_label

    selected_diag_label = st.selectbox(
        "🔍 全 A 股代码 / 名称模糊搜索（切换任意股票进行 5 维度深度评分诊断）",
        options=search_options,
        key="qp_score_search_box",
        on_change=_sync_scoring_from_search_box,
        args=(label_to_code,),
    )
    target_code = label_to_code.get(selected_diag_label, current_diag_code)
    st.session_state["qp_score_selected_code"] = target_code
    target_name = code_to_name.get(target_code) or get_stock_short_name(target_code)
    target_display = f"{target_name} ({target_code})" if target_name != target_code else target_code

    with st.spinner(f"正在生成 {target_display} 5 维度量化深度诊断..."):
        try:
            diag_res = evaluate_stock_multifactor(target_code, weights=active_raw_weights)
        except Exception as exc:
            st.error(f"无法完成 {target_display} 多因子评分：{exc}")
            return

    # Left: 0-100 Bullish/Bearish Gauge | Right: 5-Factor Radar Chart
    chart_left, chart_right = st.columns([1.0, 1.25])
    with chart_left:
        gauge_fig = build_score_gauge_figure(
            total_score=diag_res["total_score"],
            rating=diag_res["rating"],
            rating_color=diag_res["rating_color"],
            display_name=target_display,
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

    with chart_right:
        radar_fig = build_factor_radar_figure(
            factor_scores=diag_res["factor_scores"],
            display_name=target_display,
            factor_specs=FACTOR_SPECS,
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    # Synthesized Chinese Conclusion Box
    st.markdown(
        f"""
        <div class="qp-diagnosis-box">
            <div style="font-weight:700;color:#38BDF8;margin-bottom:0.35rem;">
                📌 综合研判结论 · {html.escape(target_display)}（截至 {html.escape(diag_res['latest_date'])} · {html.escape(diag_res['data_source'])}）
            </div>
            <div>{html.escape(diag_res['summary_cn'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Detailed 5-Dimension Breakdown Table
    detail_rows: list[dict[str, Any]] = []
    for spec in FACTOR_SPECS:
        k = spec["key"]
        f_info = diag_res["factors"][k]
        metric_summary = " ｜ ".join(f"{mk}: {mv}" for mk, mv in f_info["metrics"].items())
        detail_rows.append(
            {
                "评价维度": spec["name"],
                "生效权重": f"{norm_weights[k] * 100:.1f}%",
                "分项得分": float(diag_res["factor_scores"][k]),
                "加权贡献": float(diag_res["weighted_contrib"][k]),
                "核心定量数值": metric_summary,
                "中文诊断依据": f_info["reason"],
            }
        )

    detail_df = pd.DataFrame(detail_rows)
    st.dataframe(
        detail_df.style.format({"分项得分": "{:.1f}", "加权贡献": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )


def _score_bar_color(score: float) -> str:
    if score >= 80.0:
        return "#EF4444"
    if score >= 65.0:
        return "#F59E0B"
    if score >= 45.0:
        return "#38BDF8"
    return "#10B981"


def _render_score_bar_html(val: float, suffix: str = " 分") -> str:
    v = max(0.0, min(100.0, float(val))) if math.isfinite(float(val)) else 0.0
    color = _score_bar_color(v)
    return (
        f'<div class="qp-bar-cell">'
        f'<div class="qp-bar-track"><div class="qp-bar-fill" style="width:{v:.1f}%;background:{color};"></div></div>'
        f'<span class="qp-tbl-num" style="color:{color};font-weight:700;">{v:.1f}{suffix}</span>'
        f"</div>"
    )


def _render_pct_span_html(val: Any) -> str:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return '<span class="qp-tbl-num qp-flat-text">--</span>'
    if not math.isfinite(num) or abs(num) < 0.005:
        return '<span class="qp-tbl-num qp-flat-text">0.00%</span>'
    cls = "qp-up-text" if num > 0 else "qp-down-text"
    sign = "+" if num > 0 else ""
    return f'<span class="qp-tbl-num {cls}" style="font-weight:700;">{sign}{num:.2f}%</span>'


def _render_rating_pill_html(rating: str) -> str:
    tone_map = {
        "强烈看涨": "strong_bull",
        "偏多看涨": "bull",
        "中性观望": "neutral",
        "偏空谨慎": "bear",
        "明显看跌": "strong_bear",
    }
    css = _rating_badge_style(tone_map.get(str(rating), "neutral"))
    return f'<span class="qp-rating-pill" style="{css}">{html.escape(str(rating))}</span>'


def _format_cn_pct_badge(val: Any) -> str:
    """Format percentage with Chinese red-up / green-down indicator (pure string, Styler-free)."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(num):
        return "--"
    if abs(num) < 0.005:
        return "⚪ 0.00%"
    if num > 0:
        return f"🔴 +{num:.2f}%"
    return f"🟢 {num:.2f}%"


def _format_rating_badge(val: Any) -> str:
    """Format 5-tier Chinese rating with visual color dot (pure string, Styler-free)."""
    icons = {
        "强烈看涨": "🔴 强烈看涨",
        "偏多看涨": "🟠 偏多看涨",
        "中性观望": "🔵 中性观望",
        "偏空谨慎": "🟢 偏空谨慎",
        "明显看跌": "💚 明显看跌",
    }
    text = str(val or "--")
    return icons.get(text, text)


_SECTOR_SCORE_COLORSCALE: list[list[Any]] = [
    [0.00, "#10B981"],
    [0.35, "#34D399"],
    [0.52, "#38BDF8"],
    [0.72, "#F59E0B"],
    [1.00, "#EF4444"],
]


def build_sector_bar_figure(sectors_df: pd.DataFrame, weighting_label: str) -> go.Figure:
    """Build horizontal Plotly bar chart of all 30 major industries sorted high-to-low."""
    df_plot = sectors_df.copy()
    scores = df_plot["行业综合评分"].astype(float)
    cmin = max(0.0, float(scores.min()) - 4.0) if not scores.empty else 0.0
    cmax = min(100.0, float(scores.max()) + 4.0) if not scores.empty else 100.0
    if cmax - cmin < 15.0:
        cmin, cmax = 20.0, 90.0

    y_labels = [f"#{int(r)}  {name}" for r, name in zip(df_plot["排名"], df_plot["大类行业"])]
    bar_text = [
        f" {sc:.1f}分  ({pct:+.2f}% · {int(cnt)}只)"
        for sc, pct, cnt in zip(df_plot["行业综合评分"], df_plot["平均涨跌幅"], df_plot["成分股数量"])
    ]

    customdata = list(
        zip(
            df_plot["大类行业"],
            df_plot["成分股数量"],
            df_plot["平均涨跌幅"],
            df_plot["高分股占比"],
            df_plot["最高分龙头"],
            df_plot["领涨标的"],
            df_plot["行业总市值(亿)"],
        )
    )

    fig = go.Figure(
        go.Bar(
            x=df_plot["行业综合评分"],
            y=y_labels,
            orientation="h",
            text=bar_text,
            textposition="outside",
            textfont={"size": 11, "color": "#CBD5E1", "family": "JetBrains Mono, Consolas, monospace"},
            marker={
                "color": df_plot["行业综合评分"],
                "colorscale": _SECTOR_SCORE_COLORSCALE,
                "cmin": cmin,
                "cmax": cmax,
                "line": {"color": "rgba(15, 23, 42, 0.75)", "width": 0.8},
                "colorbar": {
                    "title": {"text": "综合评分", "font": {"color": "#94A3B8", "size": 11}},
                    "tickfont": {"color": "#94A3B8", "size": 10},
                    "thickness": 12,
                    "len": 0.72,
                },
            },
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "行业综合评分: <b>%{x:.1f} 分</b><br>"
                "平均涨跌幅: <b>%{customdata[2]:+.2f}%</b><br>"
                "成分股数量: %{customdata[1]} 只（总市值 %{customdata[6]:,.0f} 亿）<br>"
                "高分股占比(≥70分): %{customdata[3]:.1f}%<br>"
                "最高分龙头: %{customdata[4]}<br>"
                "板块领涨: %{customdata[5]}"
                "<extra></extra>"
            ),
        )
    )

    max_x = max(100.0, float(scores.max()) + 22.0) if not scores.empty else 115.0
    fig.update_layout(
        title={
            "text": f"A 股 30 大类行业综合评分全景排行（{weighting_label} · 从高到低）",
            "font": {"size": 15, "color": "#F8FAFC"},
            "x": 0.01,
            "xanchor": "left",
        },
        height=780,
        margin={"l": 16, "r": 24, "t": 54, "b": 24},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        xaxis={
            "title": "行业综合评分 (0–100)",
            "range": [0, min(124.0, max_x)],
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "linecolor": "rgba(148, 163, 184, 0.20)",
            "tickfont": {"color": "#94A3B8"},
        },
        yaxis={
            "autorange": "reversed",
            "showgrid": False,
            "tickfont": {"color": "#E2E8F0", "size": 12},
        },
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.48)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def build_sector_treemap_figure(sectors_df: pd.DataFrame, weighting_label: str) -> go.Figure:
    """Build Plotly Treemap heatmap sized by industry market cap (or stock count) & colored by score."""
    df_plot = sectors_df.loc[sectors_df["成分股数量"] > 0].copy()
    use_mcap_size = bool((df_plot["行业总市值(亿)"] > 0).any())
    size_values = df_plot["行业总市值(亿)"].clip(lower=1.0) if use_mcap_size else df_plot["成分股数量"].clip(lower=1)
    size_desc = "面积=行业总市值" if use_mcap_size else "面积=成分股数"

    scores = df_plot["行业综合评分"].astype(float)
    cmin = max(0.0, float(scores.min()) - 4.0) if not scores.empty else 0.0
    cmax = min(100.0, float(scores.max()) + 4.0) if not scores.empty else 100.0
    if cmax - cmin < 15.0:
        cmin, cmax = 20.0, 90.0

    labels = df_plot["大类行业"].tolist()
    parents = [""] * len(labels)
    tile_text = [
        f"<b>#{int(r)} {name}</b><br>{sc:.1f}分 | {pct:+.2f}%<br>{int(cnt)}只"
        for r, name, sc, pct, cnt in zip(
            df_plot["排名"],
            df_plot["大类行业"],
            df_plot["行业综合评分"],
            df_plot["平均涨跌幅"],
            df_plot["成分股数量"],
        )
    ]
    customdata = list(
        zip(
            df_plot["排名"],
            df_plot["成分股数量"],
            df_plot["平均涨跌幅"],
            df_plot["高分股占比"],
            df_plot["最高分龙头"],
            df_plot["领涨标的"],
            df_plot["行业总市值(亿)"],
        )
    )

    fig = go.Figure(
        go.Treemap(
            labels=labels,
            parents=parents,
            values=size_values,
            text=tile_text,
            textinfo="text",
            textfont={"size": 12, "color": "#F8FAFC"},
            marker={
                "colors": df_plot["行业综合评分"],
                "colorscale": _SECTOR_SCORE_COLORSCALE,
                "cmin": cmin,
                "cmax": cmax,
                "line": {"color": "#0B111E", "width": 2},
                "colorbar": {
                    "title": {"text": "行业评分", "font": {"color": "#94A3B8", "size": 11}},
                    "tickfont": {"color": "#94A3B8", "size": 10},
                    "thickness": 12,
                },
            },
            customdata=customdata,
            hovertemplate=(
                "<b>#%{customdata[0]} %{label}</b><br>"
                "行业综合评分: <b>%{color:.1f} 分</b><br>"
                "平均涨跌幅: <b>%{customdata[2]:+.2f}%</b><br>"
                "成分股数量: %{customdata[1]} 只（总市值 %{customdata[6]:,.0f} 亿）<br>"
                "高分股占比(≥70分): %{customdata[3]:.1f}%<br>"
                "最高分龙头: %{customdata[4]}<br>"
                "板块领涨: %{customdata[5]}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title={
            "text": f"A 股 30 大类行业评分热力图（{weighting_label} · {size_desc} · 颜色=评分高低）",
            "font": {"size": 15, "color": "#F8FAFC"},
            "x": 0.01,
            "xanchor": "left",
        },
        height=600,
        margin={"l": 12, "r": 12, "t": 52, "b": 16},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        font={"color": "#CBD5E1"},
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.48)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
    )
    return fig


def render_industry_panorama_page() -> None:
    """Module 7: Full A-share 30-sector panorama, vectorized scoring & constituent drilldown."""
    render_page_header(MENU_INDUSTRY_PANORAMA, status_tag="FULL MARKET · 30 SECTORS")

    from sector_engine import SECTOR_FACTOR_SPECS, build_industry_panorama

    # Top controls: weighting toggle, chart view toggle, and live refresh button
    c_wt, c_viz, c_ref = st.columns([2.2, 2.2, 1.2])
    with c_wt:
        weighting_label = st.radio(
            "行业评分加权方式",
            options=["等权平均", "总市值加权"],
            horizontal=True,
            key="qp_sector_weighting",
        )
    with c_viz:
        chart_mode = st.radio(
            "全景图视图",
            options=["横向条形图", "行业热力图 (Treemap)"],
            horizontal=True,
            key="qp_sector_chart_mode",
        )
    with c_ref:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 刷新全市场评分", use_container_width=True, key="qp_sector_refresh_btn"):
            get_market_snapshot.clear()
            get_industry_mapping.clear()
            st.rerun()

    weighting_key = "mcap" if weighting_label == "总市值加权" else "equal"

    # Load cached online snapshot (5m) & 30-sector industry map (24h), then run vectorized scoring (~50ms)
    with st.spinner("正在拉取全 A 股实时截面快照与 30 大类行业映射（内存缓存加速 · 向量化极速评分）..."):
        try:
            snapshot_df = get_market_snapshot()
            industry_map_df = get_industry_mapping()
            panorama = build_industry_panorama(
                weighting=weighting_key,
                snapshot_df=snapshot_df,
                industry_map_df=industry_map_df,
            )
        except Exception as exc:
            st.error(f"无法构建全市场行业全景评分：{exc}")
            return

    stocks_df: pd.DataFrame = panorama["stocks_df"]
    sectors_df: pd.DataFrame = panorama["sectors_df"]
    meta: dict[str, Any] = panorama["meta"]

    if stocks_df.empty:
        st.warning("当前全市场行情快照为空，请点击「🔄 刷新全市场评分」重试。")
        return

    if meta["degraded_fields"]:
        st.info(
            f"当前在线快照缺少部分扩展字段（{', '.join(meta['degraded_fields'])}），"
            "评分引擎已自动按可用因子权重重新归一化兼容计算。"
        )

    if weighting_key == "mcap" and not meta["has_mcap"]:
        st.warning("当前快照源暂未提供总市值字段，已自动降级为等权平均分计算。")

    # Collapsible 4-dimension cross-sectional scoring methodology note
    with st.expander("📐 全市场截面极速评分模型说明（纯向量化分位数打分 · 4 维度 0–100 分）", expanded=False):
        method_df = pd.DataFrame(
            [
                {
                    "评分维度": spec["name"],
                    "权重": f"{int(spec['weight'] * 100)}%",
                    "向量化计算逻辑": spec["desc"],
                }
                for spec in SECTOR_FACTOR_SPECS
            ]
        )
        st.dataframe(method_df, use_container_width=True, hide_index=True)
        st.caption(
            "行业 100% 全覆盖兜底策略：将全 A 股实时快照代码与 30 大类行业映射表严格左连接（Left Join），"
            "每只股票仅归属一个主行业；北交所或新上市暂未纳入细分板块的标的自动归入「综合」类，"
            f"当前 30 大类行业合计 {meta['sum_sector_stocks']:,} 只 == 全市场 A 股总数 {meta['total_stocks']:,} 只。"
        )

    # Coverage & source banner
    st.markdown(
        f"""
        <div class="qp-quote-banner">
            <span class="qp-quote-title">
                全市场 30 大类行业实时全景（共覆盖 {meta['total_stocks']:,} 只 A 股 · 全市场均分 {meta['market_avg_score']:.1f} 分）
            </span>
            <span class="qp-quote-meta">
                行业直连 {meta['matched_count']:,} 只 + 综合兜底 {meta['fallback_count']:,} 只 ｜ 快照时间 {html.escape(meta['updated_at'])} ｜ {html.escape(meta['snapshot_source'])} ｜ {html.escape(meta['industry_source'])}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top 4 KPI summary cards
    strongest = meta.get("strongest_sector") or {}
    weakest = meta.get("weakest_sector") or {}
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "全 A 股覆盖总数",
            f"{meta['total_stocks']:,} 只",
            delta=f"30 行业合计 {meta['sum_sector_stocks']:,} 只 (100%)",
            delta_color="off",
        )
    with k2:
        high_pct = (meta["high_score_count"] / meta["total_stocks"] * 100.0) if meta["total_stocks"] else 0.0
        st.metric(
            "行业大类数",
            f"{meta['sector_count']} 类",
            delta=f"高分股(≥70分) {meta['high_score_count']:,} 只 ({high_pct:.1f}%)",
            delta_color="off",
        )
    with k3:
        st.metric(
            "最强行业（最高分）",
            str(strongest.get("大类行业", "--")),
            delta=f"{float(strongest.get('行业综合评分', 0.0)):.1f} 分 ｜ 均涨 {float(strongest.get('平均涨跌幅', 0.0)):+.2f}%",
            delta_color="off",
        )
    with k4:
        st.metric(
            "最弱行业（最低分）",
            str(weakest.get("大类行业", "--")),
            delta=f"{float(weakest.get('行业综合评分', 0.0)):.1f} 分 ｜ 均涨 {float(weakest.get('平均涨跌幅', 0.0)):+.2f}%",
            delta_color="off",
        )

    # =========================================================================
    # Area 1: 30 大行业板块评分全景（Plotly 图表 + 完整 30 行业排行榜）
    # =========================================================================
    st.markdown('<div class="qp-section-title">📊 区域一：30 大行业板块评分全景</div>', unsafe_allow_html=True)

    if chart_mode == "横向条形图":
        sector_fig = build_sector_bar_figure(sectors_df, weighting_label=weighting_label)
    else:
        sector_fig = build_sector_treemap_figure(sectors_df, weighting_label=weighting_label)
    st.plotly_chart(sector_fig, use_container_width=True)

    st.markdown('<div class="qp-section-title">🏆 30 大类行业综合评分完整排行榜</div>', unsafe_allow_html=True)

    # Pure HTML terminal table (zero column_config / ProgressColumn / Arrow compatibility issues on cloud hosts)
    sec_rows_html: list[str] = []
    for _, s_row in sectors_df.iterrows():
        rank_i = int(s_row["排名"])
        rank_clr = "#F59E0B" if rank_i <= 3 else ("#38BDF8" if rank_i <= 10 else "#94A3B8")
        mcap_val = float(s_row["行业总市值(亿)"]) if pd.notna(s_row["行业总市值(亿)"]) else 0.0
        sec_rows_html.append(
            "<tr>"
            f'<td class="qp-tbl-num" style="color:{rank_clr};font-weight:800;">#{rank_i}</td>'
            f'<td style="font-weight:700;color:#F8FAFC;white-space:nowrap;">{html.escape(str(s_row["大类行业"]))}</td>'
            f'<td>{_render_score_bar_html(float(s_row["行业综合评分"]), " 分")}</td>'
            f'<td>{_render_rating_pill_html(str(s_row["行业评级"]))}</td>'
            f'<td class="qp-tbl-num">{int(s_row["成分股数量"])} 只</td>'
            f'<td>{_render_pct_span_html(s_row["平均涨跌幅"])}</td>'
            f'<td>{_render_score_bar_html(float(s_row["高分股占比"]), "%")}</td>'
            f'<td class="qp-tbl-num">{mcap_val:,.1f}</td>'
            f'<td style="color:#CBD5E1;white-space:nowrap;">{html.escape(str(s_row["最高分龙头"]))}</td>'
            f'<td style="color:#CBD5E1;white-space:nowrap;">{html.escape(str(s_row["领涨标的"]))}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="qp-tbl-wrap"><table class="qp-tbl">'
        "<thead><tr>"
        "<th>排名</th><th>大类行业</th><th>行业综合评分</th><th>行业评级</th>"
        "<th>成分股数</th><th>平均涨跌幅</th><th>高分股占比(≥70分)</th>"
        "<th>总市值(亿)</th><th>最高分龙头</th><th>领涨标的</th>"
        "</tr></thead>"
        f"<tbody>{''.join(sec_rows_html)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )

    # =========================================================================
    # Area 2: 行业成分股明细钻取（全覆盖 + 搜索 + 快捷自选/跳转）
    # =========================================================================
    st.markdown('<div class="qp-section-title">🔍 区域二：行业成分股明细钻取（全覆盖）</div>', unsafe_allow_html=True)

    sector_options: list[str] = []
    option_to_industry: dict[str, str] = {}
    for _, s_row in sectors_df.iterrows():
        s_name = str(s_row["大类行业"])
        opt = f"{int(s_row['排名'])}. {s_name} (综合分: {float(s_row['行业综合评分']):.1f} | {int(s_row['成分股数量'])}只)"
        sector_options.append(opt)
        option_to_industry[opt] = s_name

    f_col1, f_col2, f_col3 = st.columns([2.3, 1.9, 1.3])
    with f_col1:
        selected_sector_opt = st.selectbox(
            "选择要钻取的大类行业（按行业综合评分从高到低排列）",
            options=sector_options,
            index=0,
            key="qp_sector_drill_select",
        )
    with f_col2:
        keyword = st.text_input(
            "关键词搜股（输入代码或简称，如 600519 / 茅台 / 银行）",
            value="",
            placeholder="留空展示所选行业全部成分股...",
            key="qp_sector_keyword_input",
        ).strip()
    with f_col3:
        search_scope = st.radio(
            "搜索范围",
            options=["当前行业", "全市场"],
            horizontal=True,
            key="qp_sector_search_scope",
        )

    selected_industry = option_to_industry[selected_sector_opt]
    sec_info = sectors_df.loc[sectors_df["大类行业"] == selected_industry].iloc[0]

    # Compact selected-sector factor profile strip
    st.markdown(
        f"""
        <div class="qp-quote-banner">
            <span class="qp-quote-title">
                #{int(sec_info['排名'])} {html.escape(selected_industry)} · 综合分 {float(sec_info['行业综合评分']):.1f}（{html.escape(str(sec_info['行业评级']))}）
            </span>
            <span class="qp-quote-meta">
                共 {int(sec_info['成分股数量'])} 只成分股 ｜ 量能承接 {float(sec_info['量价均分']):.1f} ｜ 估值性价比 {float(sec_info['估值均分']):.1f} ｜ 波动稳健 {float(sec_info['稳健均分']):.1f} ｜ 价格反转 {float(sec_info['动量均分']):.1f}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filter constituent DataFrame (preserving full coverage of chosen sector when keyword is empty)
    if search_scope == "全市场" and keyword:
        view_df = stocks_df.copy()
        scope_caption = f"全市场搜索结果（关键词：「{keyword}」）"
    elif search_scope == "全市场" and not keyword:
        view_df = stocks_df.copy()
        scope_caption = f"全市场全部 {len(stocks_df):,} 只 A 股（按综合评分从高到低排序）"
    else:
        view_df = stocks_df.loc[stocks_df["大类行业"] == selected_industry].copy()
        scope_caption = f"「{selected_industry}」行业全部成分股（共 {len(view_df)} 只，按个股评分从高到低排序）"

    if keyword:
        kw_lower = keyword.lower()
        match_mask = (
            view_df["代码"].astype(str).str.lower().str.contains(kw_lower, na=False, regex=False)
            | view_df["名称"].astype(str).str.lower().str.contains(kw_lower, na=False, regex=False)
            | view_df["大类行业"].astype(str).str.lower().str.contains(kw_lower, na=False, regex=False)
        )
        view_df = view_df.loc[match_mask].copy()
        scope_caption = f"{scope_caption} · 命中 {len(view_df):,} 只"

    view_df = view_df.reset_index(drop=True)
    st.caption(f"{scope_caption}（提示：可使用下方快捷操作栏一键加入自选或跳转 K 线与深度评分）")

    if view_df.empty:
        st.info("未找到匹配当前关键词的股票，请尝试更换关键词或切换至「全市场」搜索范围。")
        return

    rank_col = "全市场排名" if search_scope == "全市场" else "行业内排名"
    base_cols = [
        rank_col,
        "代码",
        "名称",
        *(["大类行业"] if search_scope == "全市场" else []),
        "最新价",
        "涨跌幅",
        "60日涨跌幅",
        "量比",
        "总市值(亿)",
        "综合评分",
        "多空评级",
    ]
    constituent_display = view_df[base_cols].rename(
        columns={
            rank_col: "排名",
            "综合评分": "个股评分",
            "多空评级": "评级",
        }
    ).copy()

    # Plain st.dataframe without column_config/on_select/Styler (100% compatible with ModelScope Streamlit)
    constituent_display["最新价"] = pd.to_numeric(constituent_display["最新价"], errors="coerce").map(
        lambda v: f"¥{v:.2f}" if pd.notna(v) and math.isfinite(float(v)) else "--"
    )
    constituent_display["涨跌幅"] = constituent_display["涨跌幅"].map(_format_cn_pct_badge)
    constituent_display["60日涨跌幅"] = constituent_display["60日涨跌幅"].map(_format_cn_pct_badge)
    constituent_display["量比"] = pd.to_numeric(constituent_display["量比"], errors="coerce").map(
        lambda v: f"{v:.2f}" if pd.notna(v) and math.isfinite(float(v)) else "--"
    )
    constituent_display["总市值(亿)"] = pd.to_numeric(constituent_display["总市值(亿)"], errors="coerce").map(
        lambda v: f"{v:,.1f}" if pd.notna(v) and math.isfinite(float(v)) else "--"
    )
    constituent_display["个股评分"] = pd.to_numeric(constituent_display["个股评分"], errors="coerce").round(1)
    constituent_display["评级"] = constituent_display["评级"].map(_format_rating_badge)

    st.dataframe(
        constituent_display,
        use_container_width=True,
        hide_index=True,
    )

    quick_options = [
        f"{row['代码']} - {row['名称']}（{row['大类行业']} · {float(row['综合评分']):.1f}分 · {row['多空评级']}）"
        for _, row in view_df.iterrows()
    ]
    quick_opt_to_code = {opt: str(code) for opt, code in zip(quick_options, view_df["代码"])}

    st.markdown('<div class="qp-section-title">⚡ 标的快捷操作（一键加自选 / 跳转深度分析）</div>', unsafe_allow_html=True)
    act_c1, act_c2, act_c3, act_c4 = st.columns([2.5, 1.15, 1.15, 1.15])

    with act_c1:
        picked_quick_label = st.selectbox(
            "选择目标标的（支持输入代码或简称联想切换）",
            options=quick_options,
            index=0,
            key=f"qp_sector_action_box_{selected_industry}_{search_scope}_{keyword}",
        )
        action_code = quick_opt_to_code[picked_quick_label]

    in_wl = action_code in st.session_state.watchlist
    with act_c2:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        wl_btn_text = "✅ 移出自选" if in_wl else "⭐ 加入自选"
        if st.button(wl_btn_text, use_container_width=True, key=f"qp_sector_wl_btn_{action_code}"):
            if in_wl:
                _set_watchlist([c for c in st.session_state.watchlist if c != action_code])
                st.toast(f"已将 {action_code} 移出自选池")
            else:
                _set_watchlist([*st.session_state.watchlist, action_code])
                st.toast(f"已将 {action_code} 加入自选池并持久化保存")
            st.rerun()

    with act_c3:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        st.button(
            "📈 查看个股K线",
            use_container_width=True,
            key=f"qp_sector_jump_kline_{action_code}",
            on_click=_jump_to_stock_detail,
            args=(action_code,),
        )

    with act_c4:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        st.button(
            "🏆 查看深度评分",
            use_container_width=True,
            key=f"qp_sector_jump_score_{action_code}",
            on_click=_jump_to_scoring_model,
            args=(action_code,),
        )


def build_short_term_kline_figure(
    kline_df: pd.DataFrame,
    hit_row: dict[str, Any],
) -> go.Figure:
    """Build 90-day interactive Plotly Candlestick + Volume chart with box ceiling & breakout marker."""
    df_plot = kline_df.tail(90).reset_index(drop=True).copy()
    dates = pd.to_datetime(df_plot["date"]).dt.strftime("%Y-%m-%d").tolist()
    close_s = pd.to_numeric(df_plot["close"], errors="coerce")
    open_s = pd.to_numeric(df_plot["open"], errors="coerce")
    high_s = pd.to_numeric(df_plot["high"], errors="coerce")
    low_s = pd.to_numeric(df_plot["low"], errors="coerce")
    vol_s = pd.to_numeric(df_plot["volume"], errors="coerce").fillna(0.0)

    ma5 = close_s.rolling(5, min_periods=5).mean()
    ma10 = close_s.rolling(10, min_periods=10).mean()
    ma20 = close_s.rolling(20, min_periods=15).mean()
    ma60 = close_s.rolling(60, min_periods=35).mean()

    box_high = float(hit_row["box_high"])
    box_low = float(hit_row["box_low"])
    box_start_date = str(hit_row.get("box_start_date", ""))
    box_end_date = str(hit_row.get("box_end_date", ""))
    breakout_date = str(hit_row.get("breakout_date", ""))
    breakout_vol_ratio = float(hit_row.get("breakout_vol_ratio", 1.5))

    is_up = close_s >= open_s
    vol_colors = []
    for dt_str, up in zip(dates, is_up):
        if dt_str == breakout_date:
            vol_colors.append("rgba(245, 158, 11, 0.95)")  # Highlight breakout volume bar in amber gold
        elif up:
            vol_colors.append("rgba(239, 68, 68, 0.72)")
        else:
            vol_colors.append("rgba(16, 185, 129, 0.72)")

    display_title = f"{hit_row['名称']} ({hit_row['代码']}) · {hit_row['形态标签']}（启动评分 {float(hit_row['启动信号评分']):.1f} 分）"
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"{display_title} — 近 90 日量价形态验证", "成交量 (手) · 金色柱=放量突破日"),
    )

    # Row 1: Candlestick
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=open_s,
            high=high_s,
            low=low_s,
            close=close_s,
            name="日K线",
            increasing_line_color="#EF4444",
            increasing_fillcolor="rgba(239, 68, 68, 0.88)",
            decreasing_line_color="#10B981",
            decreasing_fillcolor="rgba(16, 185, 129, 0.88)",
            whiskerwidth=0.4,
        ),
        row=1,
        col=1,
    )

    for series, label, color, width in (
        (ma5, "MA5", "#F59E0B", 1.25),
        (ma10, "MA10", "#EC4899", 1.35),
        (ma20, "MA20", "#38BDF8", 1.5),
        (ma60, "MA60", "#A855F7", 1.5),
    ):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=series,
                mode="lines",
                name=label,
                line={"color": color, "width": width},
                hovertemplate=f"{label}: %{{y:.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Shaded consolidation box background when dates fall within plotted window
    if box_start_date in dates and box_end_date in dates:
        fig.add_shape(
            type="rect",
            x0=box_start_date,
            x1=box_end_date,
            y0=box_low,
            y1=box_high,
            fillcolor="rgba(56, 189, 248, 0.08)",
            line={"color": "rgba(56, 189, 248, 0.35)", "width": 1, "dash": "dot"},
            row=1,
            col=1,
        )

    # Horizontal dashed support line at box ceiling (横盘箱体上沿支撑位)
    fig.add_hline(
        y=box_high,
        line_width=1.8,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"横盘箱体上沿支撑位 ¥{box_high:.2f}",
        annotation_position="top left",
        annotation_font={"color": "#FDE68A", "size": 12},
        annotation_bgcolor="rgba(15, 23, 42, 0.85)",
        row=1,
        col=1,
    )

    # Prominent marker + callout on the exact volume breakout day (放量突破日)
    if breakout_date in dates:
        b_idx = dates.index(breakout_date)
        b_low = float(low_s.iloc[b_idx])
        b_high = float(high_s.iloc[b_idx])
        price_span = max(float(high_s.max() - low_s.min()), 0.1)
        marker_y = b_low - price_span * 0.045

        fig.add_trace(
            go.Scatter(
                x=[breakout_date],
                y=[marker_y],
                mode="markers+text",
                name="放量突破日",
                marker={
                    "symbol": "triangle-up",
                    "size": 13,
                    "color": "#F59E0B",
                    "line": {"color": "#FEF3C7", "width": 1.4},
                },
                text=[f"🚀 突破 {breakout_vol_ratio:.1f}x量"],
                textposition="bottom center",
                textfont={"size": 11, "color": "#FDE68A"},
                hovertemplate=(
                    f"<b>放量突破日 {breakout_date}</b><br>"
                    f"突破收盘: ¥{float(hit_row['breakout_close']):.2f}<br>"
                    f"放量倍数: {breakout_vol_ratio:.2f}x 20日均量<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_vline(
            x=breakout_date,
            line_width=1.2,
            line_dash="dot",
            line_color="rgba(245, 158, 11, 0.55)",
            row=1,
            col=1,
        )
        fig.add_vline(
            x=breakout_date,
            line_width=1.2,
            line_dash="dot",
            line_color="rgba(245, 158, 11, 0.55)",
            row=2,
            col=1,
        )
        _ = b_high  # reserved for future range checks

    # Row 2: Volume bars
    fig.add_trace(
        go.Bar(
            x=dates,
            y=vol_s,
            name="成交量(手)",
            marker_color=vol_colors,
            hovertemplate="成交量: %{y:,.0f} 手<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=560,
        margin={"l": 16, "r": 16, "t": 48, "b": 18},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        xaxis_rangeslider_visible=False,
    )

    for annotation in fig.layout.annotations:
        if annotation.text and ("量价形态验证" in annotation.text or "成交量" in annotation.text):
            annotation.font.color = "#94A3B8"
            annotation.font.size = 12
            annotation.x = 0.01
            annotation.xanchor = "left"

    for r_idx in (1, 2):
        fig.update_xaxes(
            type="category",
            nticks=10,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            linecolor="rgba(148, 163, 184, 0.20)",
            tickfont={"color": "#94A3B8", "size": 11},
            row=r_idx,
            col=1,
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            linecolor="rgba(148, 163, 184, 0.20)",
            tickfont={"color": "#94A3B8", "size": 11},
            row=r_idx,
            col=1,
        )

    fig.update_yaxes(title_text="价格 (元)", title_font={"size": 11, "color": "#64748B"}, row=1, col=1)
    fig.update_yaxes(title_text="手", title_font={"size": 11, "color": "#64748B"}, row=2, col=1)
    return fig


def build_strategy_reversion_kline_figure(
    kline_df: pd.DataFrame,
    hit_row: dict[str, Any],
    mode: str = "ultrashort",
) -> go.Figure:
    """Build 90-day Bollinger + Volume verification chart for 超短选股 & 波段选股."""
    df_plot = kline_df.tail(90).reset_index(drop=True).copy()
    dates = pd.to_datetime(df_plot["date"]).dt.strftime("%Y-%m-%d").tolist()
    close_s = pd.to_numeric(df_plot["close"], errors="coerce")
    open_s = pd.to_numeric(df_plot["open"], errors="coerce")
    high_s = pd.to_numeric(df_plot["high"], errors="coerce")
    low_s = pd.to_numeric(df_plot["low"], errors="coerce")
    vol_s = pd.to_numeric(df_plot["volume"], errors="coerce").fillna(0.0)

    ma5 = close_s.rolling(5, min_periods=5).mean()
    ma20 = close_s.rolling(20, min_periods=15).mean()
    ma60 = close_s.rolling(60, min_periods=35).mean()
    std20 = close_s.rolling(20, min_periods=15).std()
    bb_up = ma20 + 2.0 * std20
    bb_lo = ma20 - 2.0 * std20
    vol_ma5 = vol_s.rolling(5, min_periods=3).mean()
    vol_ma20 = vol_s.rolling(20, min_periods=10).mean()

    score_key = "超短信号评分" if mode == "ultrashort" else "波段信号评分"
    score_val = float(hit_row.get(score_key, 0.0))
    sig_date = str(hit_row.get("signal_date", dates[-1] if dates else ""))
    target_px = float(hit_row.get("target_price", float("nan")))
    stop_px = float(hit_row.get("stop_loss", float("nan")))

    is_up = close_s >= open_s
    vol_colors = []
    for dt_str, up in zip(dates, is_up):
        if dt_str == sig_date:
            vol_colors.append("rgba(56, 189, 248, 0.95)")
        elif up:
            vol_colors.append("rgba(239, 68, 68, 0.68)")
        else:
            vol_colors.append("rgba(16, 185, 129, 0.68)")

    sub_vol_title = (
        "成交量 (手) · 蓝柱=尾盘冰点信号日"
        if mode == "ultrashort"
        else "成交量 (手) · 叠加 5日/20日均量线（直观检验地量筑底）"
    )
    title_prefix = "超短评分" if mode == "ultrashort" else "波段评分"
    display_title = f"{hit_row['名称']} ({hit_row['代码']}) · {hit_row['形态标签']}（{title_prefix} {score_val:.1f} 分）"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        subplot_titles=(f"{display_title} — 近 90 日布林通道与信号验证", sub_vol_title),
    )

    # Shaded Bollinger channel (Upper & Lower)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bb_up,
            mode="lines",
            name="BOLL上轨",
            line={"color": "rgba(148, 163, 184, 0.45)", "width": 1.1, "dash": "dot"},
            hovertemplate="BOLL上轨: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bb_lo,
            mode="lines",
            name="BOLL下轨",
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.06)",
            line={"color": "#38BDF8", "width": 1.4, "dash": "dot"},
            hovertemplate="BOLL下轨: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=dates,
            open=open_s,
            high=high_s,
            low=low_s,
            close=close_s,
            name="日K线",
            increasing_line_color="#EF4444",
            increasing_fillcolor="rgba(239, 68, 68, 0.88)",
            decreasing_line_color="#10B981",
            decreasing_fillcolor="rgba(16, 185, 129, 0.88)",
            whiskerwidth=0.4,
        ),
        row=1,
        col=1,
    )

    ma_specs = (
        ((ma5, "MA5", "#F59E0B", 1.3), (ma20, "MA20(中轨)", "#38BDF8", 1.5), (ma60, "MA60", "#A855F7", 1.4))
        if mode == "ultrashort"
        else ((ma20, "MA20(波段中轨)", "#F59E0B", 1.6), (ma60, "MA60", "#A855F7", 1.5))
    )
    for series, label, color, width in ma_specs:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=series,
                mode="lines",
                name=label,
                line={"color": color, "width": width},
                hovertemplate=f"{label}: %{{y:.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Horizontal target & stop-loss reference lines
    if math.isfinite(target_px):
        tgt_label = f"次日参考止盈 ¥{target_px:.2f}" if mode == "ultrashort" else f"波段中轨目标 ¥{target_px:.2f}"
        fig.add_hline(
            y=target_px,
            line_width=1.4,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=tgt_label,
            annotation_position="top left",
            annotation_font={"color": "#FDE68A", "size": 11},
            annotation_bgcolor="rgba(15, 23, 42, 0.85)",
            row=1,
            col=1,
        )
    if math.isfinite(stop_px):
        fig.add_hline(
            y=stop_px,
            line_width=1.3,
            line_dash="dash",
            line_color="#10B981",
            annotation_text=f"风控止损参考 ¥{stop_px:.2f}",
            annotation_position="bottom left",
            annotation_font={"color": "#6EE7B7", "size": 11},
            annotation_bgcolor="rgba(15, 23, 42, 0.85)",
            row=1,
            col=1,
        )

    # Signal day marker
    if sig_date in dates:
        s_idx = dates.index(sig_date)
        s_low = float(low_s.iloc[s_idx])
        price_span = max(float(high_s.max() - low_s.min()), 0.1)
        marker_text = "⚡ 尾盘冰点" if mode == "ultrashort" else "🌊 波段买点"
        fig.add_trace(
            go.Scatter(
                x=[sig_date],
                y=[s_low - price_span * 0.05],
                mode="markers+text",
                name="策略信号日",
                marker={
                    "symbol": "triangle-up",
                    "size": 13,
                    "color": "#38BDF8",
                    "line": {"color": "#E0F2FE", "width": 1.4},
                },
                text=[marker_text],
                textposition="bottom center",
                textfont={"size": 11, "color": "#7DD3FC"},
                hovertemplate=f"<b>信号日 {sig_date}</b><br>最新价: ¥{float(hit_row['最新价']):.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Row 2: Volume + VolMA5 / VolMA20
    fig.add_trace(
        go.Bar(
            x=dates,
            y=vol_s,
            name="成交量(手)",
            marker_color=vol_colors,
            hovertemplate="成交量: %{y:,.0f} 手<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=vol_ma5,
            mode="lines",
            name="5日均量",
            line={"color": "#F59E0B", "width": 1.3},
            hovertemplate="5日均量: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=vol_ma20,
            mode="lines",
            name="20日均量",
            line={"color": "#38BDF8", "width": 1.4},
            hovertemplate="20日均量: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=560,
        margin={"l": 16, "r": 16, "t": 48, "b": 18},
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(11, 17, 30, 0.88)",
        font={"color": "#CBD5E1", "size": 12},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "rgba(15, 23, 42, 0.96)",
            "bordercolor": "rgba(56, 189, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": "#CBD5E1"},
        },
        xaxis_rangeslider_visible=False,
    )

    for annotation in fig.layout.annotations:
        if annotation.text and ("信号验证" in annotation.text or "成交量" in annotation.text):
            annotation.font.color = "#94A3B8"
            annotation.font.size = 12
            annotation.x = 0.01
            annotation.xanchor = "left"

    for r_idx in (1, 2):
        fig.update_xaxes(
            type="category",
            nticks=10,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            linecolor="rgba(148, 163, 184, 0.20)",
            tickfont={"color": "#94A3B8", "size": 11},
            row=r_idx,
            col=1,
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            linecolor="rgba(148, 163, 184, 0.20)",
            tickfont={"color": "#94A3B8", "size": 11},
            row=r_idx,
            col=1,
        )

    fig.update_yaxes(title_text="价格 (元)", title_font={"size": 11, "color": "#64748B"}, row=1, col=1)
    fig.update_yaxes(title_text="手", title_font={"size": 11, "color": "#64748B"}, row=2, col=1)
    return fig


def _render_strategy_scan_status_banner(meta: dict[str, Any], title_text: str) -> None:
    """Shared scan summary banner + cloud network diagnostics."""
    elapsed_sec = float(meta.get("elapsed_sec", 0.0))
    kline_src_str = str(meta.get("kline_source", "多源自动探测"))
    st.markdown(
        f"""
        <div class="qp-quote-banner">
            <span class="qp-quote-title">{html.escape(title_text)}</span>
            <span class="qp-quote-meta">
                全市场 {meta['total_market']:,} 只 → 精准粗筛 {meta['coarse_candidates']} 只 → 历史K线校验 {meta['scanned_ok']} 只 ｜ K线源: {html.escape(kline_src_str)} ｜ 耗时 {elapsed_sec:.1f}s
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if meta.get("scanned_ok", 0) < 20:
        probe_info = meta.get("probe_status") or {}
        probe_txt = " ｜ ".join(f"{k}: {v}" for k, v in probe_info.items()) if probe_info else "无探测信息"
        err_txt = str(meta.get("sample_error", "")).strip()
        st.warning(
            f"当前环境仅成功拉取 {meta.get('scanned_ok', 0)}/{meta.get('coarse_candidates', 0)} 只 K 线（云端接口可能受限）。"
            f"数据源探测：{probe_txt}" + (f"；异常样本：{err_txt}" if err_txt else "")
        )
    elif meta.get("partial_timeout"):
        st.warning(
            f"当前云端网络响应偏慢，已在安全时限内完成 {meta['scanned_ok']}/{meta['coarse_candidates']} 只候选股校验并即时展示已命中结果；可点击「🔄 重新扫描」补全。"
        )


def _render_strategy_action_bar(
    filtered_df: pd.DataFrame,
    score_col: str,
    key_prefix: str,
    prompt_label: str,
) -> dict[str, Any]:
    """Shared stock selector + Watchlist / K-line / Scoring jump buttons for strategy verification."""
    pick_options = [
        f"#{int(r['排名'])} {r['代码']} - {r['名称']} ｜ {r['形态标签']} ｜ {float(r[score_col]):.1f}分"
        for _, r in filtered_df.iterrows()
    ]
    sel_col, btn_wl_col, btn_kline_col, btn_score_col = st.columns([2.6, 1.05, 1.15, 1.15])
    with sel_col:
        chosen_opt = st.selectbox(
            prompt_label,
            options=pick_options,
            index=0,
            key=f"{key_prefix}_pick",
        )
    chosen_idx = pick_options.index(chosen_opt) if chosen_opt in pick_options else 0
    hit_row = filtered_df.iloc[chosen_idx].to_dict()
    verify_code = str(hit_row["代码"])

    in_wl = verify_code in st.session_state.watchlist
    with btn_wl_col:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("✅ 移出自选" if in_wl else "⭐ 加入自选", use_container_width=True, key=f"{key_prefix}_wl_{verify_code}"):
            if in_wl:
                _set_watchlist([c for c in st.session_state.watchlist if c != verify_code])
                st.toast(f"已将 {verify_code} 移出自选池")
            else:
                _set_watchlist([*st.session_state.watchlist, verify_code])
                st.toast(f"已将 {verify_code} 加入自选池并持久化保存")
            st.rerun()
    with btn_kline_col:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        st.button(
            "📊 个股深度分析",
            use_container_width=True,
            key=f"{key_prefix}_kline_{verify_code}",
            on_click=_jump_to_stock_detail,
            args=(verify_code,),
        )
    with btn_score_col:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        st.button(
            "🏆 5维度评分",
            use_container_width=True,
            key=f"{key_prefix}_score_{verify_code}",
            on_click=_jump_to_scoring_model,
            args=(verify_code,),
        )
    return hit_row


def _render_breakout_strategy_tab() -> None:
    """Sub-module 1: 突破选股（横盘蓄势 + 放量突破 + 缩量回踩不破位 / 横盘放量首突）."""
    from short_term_engine import (
        PATTERN_BREAKOUT,
        PATTERN_PULLBACK,
        STARTUP_SCORE_SPECS,
        clear_short_term_cache,
        scan_short_term_opportunities,
    )

    ctrl1, ctrl2 = st.columns([3.6, 1.4])
    with ctrl1:
        pattern_filter = st.radio(
            "形态类型筛选",
            options=["全部", PATTERN_PULLBACK, PATTERN_BREAKOUT],
            horizontal=True,
            key="qp_st_pattern_filter",
        )
    with ctrl2:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 重新扫描突破机会", use_container_width=True, key="qp_st_rescan_btn"):
            clear_short_term_cache()
            get_market_snapshot.clear()
            st.rerun()

    with st.expander("⚙️ 突破选股参数微调与独立「启动信号评分」体系说明", expanded=False):
        p1, p2, p3, p4 = st.columns([1.2, 1.2, 1.2, 1.0])
        with p1:
            min_box_days = st.slider("最小横盘蓄势天数 (日)", 15, 45, 20, 5, key="qp_st_min_box_days")
        with p2:
            vol_mult = st.slider("突破日放量倍数阈值 (×20日均量)", 1.2, 2.5, 1.5, 0.1, key="qp_st_vol_mult")
        with p3:
            max_candidates = st.slider("粗筛进入形态扫描的候选股数", 120, 300, 260, 20, key="qp_st_max_candidates")
        with p4:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            exclude_bse = st.checkbox("排除北交所标的", value=True, key="qp_st_exclude_bse")

        spec_df = pd.DataFrame(
            [{"评分维度（独立体系）": s["name"], "满分": f"{s['max_pts']} 分", "量价形态评估逻辑": s["desc"]} for s in STARTUP_SCORE_SPECS]
        )
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

    progress_slot = st.empty()
    status_slot = st.empty()

    def _progress_cb(done: int, total: int, cur_code: str) -> None:
        if total > 0 and (done == 1 or done % 15 == 0 or done == total):
            progress_slot.progress(min(1.0, done / total))
            status_slot.caption(f"正在极速并发扫描突破形态 K 线：{done} / {total} 只（当前：{cur_code}）...")

    try:
        scan_res = scan_short_term_opportunities(
            min_box_days=min_box_days,
            vol_mult_threshold=vol_mult,
            max_candidates=max_candidates,
            exclude_bse=exclude_bse,
            on_progress=_progress_cb,
        )
    except Exception as exc:
        progress_slot.empty()
        status_slot.empty()
        st.error(f"突破选股扫描失败：{exc}")
        return
    finally:
        progress_slot.empty()
        status_slot.empty()

    results_df: pd.DataFrame = scan_res["results_df"]
    kline_map: dict[str, pd.DataFrame] = scan_res["kline_map"]
    meta: dict[str, Any] = scan_res["meta"]

    _render_strategy_scan_status_banner(
        meta,
        f"🚀 今日突破选股扫描（{meta.get('scan_date', '--')} · 命中 {meta['matched_total']} 只高潜力标的）",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("今日扫描日期", str(meta.get("scan_date", "--")), delta=f"候选池 {meta['coarse_candidates']} 只", delta_color="off")
    with k2:
        st.metric("命中突破标的", f"{meta['matched_total']} 只", delta="独立启动信号评分排序", delta_color="off")
    with k3:
        st.metric("🔥 突破回踩企稳", f"{meta['pullback_count']} 只", delta="横盘放量突破 + 缩量回踩", delta_color="off")
    with k4:
        st.metric("🚀 横盘放量首突", f"{meta['breakout_count']} 只", delta="近 1–2 日刚刚放量启动", delta_color="off")

    if results_df.empty:
        st.info("在当前严格参数下暂未筛选出满足全部突破形态条件的标的，可在上方参数折叠区适当调低阈值后重试。")
        return

    filtered_df = results_df.copy() if pattern_filter == "全部" else results_df.loc[results_df["形态类型"] == pattern_filter].copy().reset_index(drop=True)
    if pattern_filter != "全部":
        filtered_df["排名"] = range(1, len(filtered_df) + 1)
    if filtered_df.empty:
        st.info(f"当前「{pattern_filter}」形态暂无命中标的，可切换至「全部」查看另一类启动形态。")
        return

    st.markdown(
        f'<div class="qp-section-title">🏆 今日突破选股排行榜（{html.escape(pattern_filter)} · 共 {len(filtered_df)} 只 · 按启动信号评分降序）</div>',
        unsafe_allow_html=True,
    )
    st.caption("提示：下方「一键 K 线形态验证区」可切换任意标的查看箱体上沿支撑位与放量突破日标注。")

    st_rows_html: list[str] = []
    for _, row in filtered_df.iterrows():
        rank_i = int(row["排名"])
        rank_clr = "#F59E0B" if rank_i <= 3 else ("#38BDF8" if rank_i <= 10 else "#94A3B8")
        price_val = float(row["最新价"]) if pd.notna(row["最新价"]) else float("nan")
        price_str = f"¥{price_val:.2f}" if math.isfinite(price_val) else "--"
        badge_txt = str(row["形态标签"])
        badge_bg = (
            "color:#FCA5A5;background:rgba(239,68,68,0.16);border:1px solid rgba(239,68,68,0.40);"
            if "回踩" in badge_txt
            else "color:#FDE68A;background:rgba(245,158,11,0.16);border:1px solid rgba(245,158,11,0.42);"
        )
        st_rows_html.append(
            "<tr>"
            f'<td class="qp-tbl-num" style="color:{rank_clr};font-weight:800;">#{rank_i}</td>'
            f'<td class="qp-tbl-num" style="color:#38BDF8;font-weight:700;">{html.escape(str(row["代码"]))}</td>'
            f'<td style="font-weight:700;color:#F8FAFC;white-space:nowrap;">{html.escape(str(row["名称"]))}</td>'
            f'<td style="color:#94A3B8;white-space:nowrap;">{html.escape(str(row["所属行业"]))}</td>'
            f'<td class="qp-tbl-num">{price_str}</td>'
            f'<td>{_render_pct_span_html(row["涨跌幅"])}</td>'
            f'<td><span class="qp-rating-pill" style="{badge_bg}">{html.escape(badge_txt)}</span></td>'
            f'<td>{_render_score_bar_html(float(row["启动信号评分"]), " 分")}</td>'
            f'<td style="color:#CBD5E1;line-height:1.45;">{html.escape(str(row["触发详情"]))}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="qp-tbl-wrap"><table class="qp-tbl">'
        "<thead><tr>"
        "<th>排名</th><th>代码</th><th>名称</th><th>所属行业</th>"
        "<th>最新价</th><th>涨跌幅</th><th>形态类型标签</th>"
        "<th>启动信号评分</th><th>触发详情说明</th>"
        "</tr></thead>"
        f"<tbody>{''.join(st_rows_html)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="qp-section-title">🔎 一键 K 线形态验证区（自动标注箱体上沿支撑位与放量突破日）</div>', unsafe_allow_html=True)
    hit_row = _render_strategy_action_bar(
        filtered_df,
        score_col="启动信号评分",
        key_prefix=f"qp_st_brk_{pattern_filter}",
        prompt_label="选择要验证突破形态的标的（默认排名第 1，支持输入代码或名称）",
    )
    verify_code = str(hit_row["代码"])

    st.markdown(
        f"""
        <div class="qp-diagnosis-box">
            <div style="font-weight:700;color:#38BDF8;margin-bottom:0.35rem;">
                {html.escape(str(hit_row['形态标签']))} · {html.escape(str(hit_row['名称']))}（{html.escape(verify_code)} · {html.escape(str(hit_row['所属行业']))}） ｜ 启动信号评分 {float(hit_row['启动信号评分']):.1f} / 100
            </div>
            <div style="margin-bottom:0.3rem;">
                <strong>分项拆解：</strong>
                横盘蓄势 {float(hit_row['蓄势分']):.1f}/25 ｜
                突破力度 {float(hit_row['突破分']):.1f}/30 ｜
                回踩支撑 {float(hit_row['支撑分']):.1f}/25 ｜
                均线趋势 {float(hit_row['趋势分']):.1f}/20
            </div>
            <div style="color:#CBD5E1;">📌 触发依据：{html.escape(str(hit_row['触发详情']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k_df = kline_map.get(verify_code)
    if k_df is None or k_df.empty:
        try:
            k_df = fetch_stock_daily(symbol=verify_code, days=155, adjust="qfq")
        except Exception as exc:
            st.warning(f"暂未能加载 {verify_code} 历史 K 线图：{exc}")
            k_df = None
    if k_df is not None and not k_df.empty:
        try:
            st.plotly_chart(build_short_term_kline_figure(k_df, hit_row), use_container_width=True)
        except Exception as exc:
            st.warning(f"K 线形态验证图渲染异常：{exc}")


def _render_ultrashort_strategy_tab() -> None:
    """Sub-module 2: 超短选股（一夜持股法 · 尾盘超卖冰点低吸反转）."""
    from short_term_engine import (
        ULTRASHORT_BACKTEST_STATS,
        ULTRASHORT_BB_FREEZE,
        ULTRASHORT_BIAS_WASH,
        ULTRASHORT_SCORE_SPECS,
        clear_short_term_cache,
        scan_ultrashort_opportunities,
    )

    bt = ULTRASHORT_BACKTEST_STATS
    st.markdown(
        f"""
        <div class="qp-diagnosis-box" style="border-left: 3px solid #38BDF8; margin-bottom: 0.9rem;">
            <div style="font-weight:700;color:#38BDF8;margin-bottom:0.35rem;">
                📊 实证回测优选策略：{html.escape(bt['strategy_title'])}
            </div>
            <div style="color:#E2E8F0;margin-bottom:0.30rem;">
                <strong>3年历史回测验证</strong>（{html.escape(bt['window'])} · 触发 <strong>{bt['sample_n']:,} 笔</strong>）：
                <span style="color:#FCA5A5;font-weight:700;">T+1 收盘胜率 {bt['t1_close_win_rate']:.2f}%</span>
                （样本内 {bt['is_win_rate']:.1f}% / 样本外 {bt['oos_win_rate']:.1f}%）｜
                <span style="color:#FDE68A;font-weight:700;">次日冲高≥0.5% 概率 {bt['t1_high_05_rate']:.2f}%</span>（均最高 +{bt['t1_mean_high']:.2f}%）｜
                T+1 均收益 <strong>+{bt['t1_mean_ret']:.3f}%</strong> ｜ 盈亏比 <strong>{bt['plr']:.2f}</strong>
            </div>
            <div style="color:#94A3B8;font-size:0.86rem;margin-bottom:0.25rem;">🔬 文献与对照：{html.escape(bt['baseline_note'])}</div>
            <div style="color:#CBD5E1;font-size:0.86rem;">⏱️ 交易纪律：{html.escape(bt['exit_discipline'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2 = st.columns([3.6, 1.4])
    with ctrl1:
        sub_filter = st.radio(
            "超短信号筛选",
            options=["全部", ULTRASHORT_BB_FREEZE, ULTRASHORT_BIAS_WASH],
            horizontal=True,
            key="qp_us_pattern_filter",
        )
    with ctrl2:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 重新扫描超短机会", use_container_width=True, key="qp_us_rescan_btn"):
            clear_short_term_cache()
            get_market_snapshot.clear()
            st.rerun()

    with st.expander("⚙️ 超短选股参数微调与独立「超短信号评分」体系说明", expanded=False):
        p1, p2, p3, p4 = st.columns([1.2, 1.2, 1.2, 1.0])
        with p1:
            z_thr = st.slider("布林 Z-Score 破轨阈值", -2.6, -1.6, -2.0, 0.1, key="qp_us_z_thr")
        with p2:
            rsi2_max = st.slider("Connors RSI(2) 上限", 5.0, 18.0, 10.0, 1.0, key="qp_us_rsi2_max")
        with p3:
            max_vr20 = st.slider("防踩踏最大量比 (×20日均量)", 1.1, 2.4, 1.8, 0.1, key="qp_us_max_vr20")
        with p4:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            exclude_bse = st.checkbox("排除北交所标的", value=True, key="qp_us_exclude_bse")

        spec_df = pd.DataFrame(
            [{"评分维度（独立体系）": s["name"], "满分": f"{s['max_pts']} 分", "一夜持股量价逻辑": s["desc"]} for s in ULTRASHORT_SCORE_SPECS]
        )
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

    progress_slot = st.empty()
    status_slot = st.empty()

    def _progress_cb(done: int, total: int, cur_code: str) -> None:
        if total > 0 and (done == 1 or done % 15 == 0 or done == total):
            progress_slot.progress(min(1.0, done / total))
            status_slot.caption(f"正在并发校验超短尾盘冰点信号：{done} / {total} 只（当前：{cur_code}）...")

    try:
        scan_res = scan_ultrashort_opportunities(
            zscore_threshold=z_thr,
            rsi2_max=rsi2_max,
            max_vr20=max_vr20,
            max_candidates=260,
            exclude_bse=exclude_bse,
            on_progress=_progress_cb,
        )
    except Exception as exc:
        progress_slot.empty()
        status_slot.empty()
        st.error(f"超短选股扫描失败：{exc}")
        return
    finally:
        progress_slot.empty()
        status_slot.empty()

    results_df: pd.DataFrame = scan_res["results_df"]
    kline_map: dict[str, pd.DataFrame] = scan_res["kline_map"]
    meta: dict[str, Any] = scan_res["meta"]

    _render_strategy_scan_status_banner(
        meta,
        f"⚡ 今日超短选股扫描（{meta.get('scan_date', '--')} · 命中 {meta['matched_total']} 只一夜持股标的）",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("今日扫描日期", str(meta.get("scan_date", "--")), delta=f"候选池 {meta['coarse_candidates']} 只", delta_color="off")
    with k2:
        st.metric("命中超短标的", f"{meta['matched_total']} 只", delta="T+1 实证胜率 57.5%", delta_color="off")
    with k3:
        st.metric("🧊 破轨冰点低吸", f"{meta.get('bb_freeze_count', 0)} 只", delta="T+1 收盘胜率 58.4%", delta_color="off")
    with k4:
        st.metric("⚡ 深乖离急杀低吸", f"{meta.get('bias_wash_count', 0)} 只", delta="次日冲高≥0.5% 85.6%", delta_color="off")

    if results_df.empty:
        st.info("今日普涨或市场情绪偏暖，严格冰点超卖条件暂未触发；可在上方参数折叠区适度放宽「布林 Z-Score 阈值」或「RSI(2) 上限」后重扫。")
        return

    filtered_df = results_df.copy() if sub_filter == "全部" else results_df.loc[results_df["形态类型"] == sub_filter].copy().reset_index(drop=True)
    if sub_filter != "全部":
        filtered_df["排名"] = range(1, len(filtered_df) + 1)
    if filtered_df.empty:
        st.info(f"当前「{sub_filter}」信号暂无命中标的，可切换至「全部」查看另一类超短信号。")
        return

    st.markdown(
        f'<div class="qp-section-title">🏆 今日超短选股排行榜（{html.escape(sub_filter)} · 共 {len(filtered_df)} 只 · 按超短信号评分降序）</div>',
        unsafe_allow_html=True,
    )
    st.caption("提示：下方「一键布林冰点 K 线验证区」自动标注布林下轨、次日参考止盈位与风控止损线。")

    rows_html: list[str] = []
    for _, row in filtered_df.iterrows():
        rank_i = int(row["排名"])
        rank_clr = "#F59E0B" if rank_i <= 3 else ("#38BDF8" if rank_i <= 10 else "#94A3B8")
        price_val = float(row["最新价"]) if pd.notna(row["最新价"]) else float("nan")
        price_str = f"¥{price_val:.2f}" if math.isfinite(price_val) else "--"
        badge_txt = str(row["形态标签"])
        badge_bg = (
            "color:#7DD3FC;background:rgba(56,189,248,0.16);border:1px solid rgba(56,189,248,0.42);"
            if "破轨" in badge_txt
            else "color:#FDE68A;background:rgba(245,158,11,0.16);border:1px solid rgba(245,158,11,0.42);"
        )
        osc_txt = f"RSI2 {float(row['RSI(2)']):.1f} / J {float(row['KDJ_J']):.1f}"
        rows_html.append(
            "<tr>"
            f'<td class="qp-tbl-num" style="color:{rank_clr};font-weight:800;">#{rank_i}</td>'
            f'<td class="qp-tbl-num" style="color:#38BDF8;font-weight:700;">{html.escape(str(row["代码"]))}</td>'
            f'<td style="font-weight:700;color:#F8FAFC;white-space:nowrap;">{html.escape(str(row["名称"]))}</td>'
            f'<td style="color:#94A3B8;white-space:nowrap;">{html.escape(str(row["所属行业"]))}</td>'
            f'<td class="qp-tbl-num">{price_str}</td>'
            f'<td>{_render_pct_span_html(row["涨跌幅"])}</td>'
            f'<td><span class="qp-rating-pill" style="{badge_bg}">{html.escape(badge_txt)}</span></td>'
            f'<td>{_render_score_bar_html(float(row["超短信号评分"]), " 分")}</td>'
            f'<td class="qp-tbl-num" style="color:#CBD5E1;white-space:nowrap;">{osc_txt}</td>'
            f'<td style="color:#CBD5E1;line-height:1.45;">{html.escape(str(row["触发详情"]))}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="qp-tbl-wrap"><table class="qp-tbl">'
        "<thead><tr>"
        "<th>排名</th><th>代码</th><th>名称</th><th>所属行业</th>"
        "<th>最新价</th><th>涨跌幅</th><th>策略信号标签</th>"
        "<th>超短信号评分</th><th>超卖指标</th><th>触发详情说明</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="qp-section-title">🔎 一键 K 线验证区（自动标注布林下轨、次日止盈与止损参考位）</div>', unsafe_allow_html=True)
    hit_row = _render_strategy_action_bar(
        filtered_df,
        score_col="超短信号评分",
        key_prefix=f"qp_us_ver_{sub_filter}",
        prompt_label="选择要验证尾盘冰点形态的标的（默认排名第 1，支持输入代码或名称）",
    )
    verify_code = str(hit_row["代码"])

    st.markdown(
        f"""
        <div class="qp-diagnosis-box">
            <div style="font-weight:700;color:#38BDF8;margin-bottom:0.35rem;">
                {html.escape(str(hit_row['形态标签']))} · {html.escape(str(hit_row['名称']))}（{html.escape(verify_code)} · {html.escape(str(hit_row['所属行业']))}） ｜ 超短信号评分 {float(hit_row['超短信号评分']):.1f} / 100
            </div>
            <div style="margin-bottom:0.3rem;">
                <strong>分项拆解：</strong>
                冰点超卖 {float(hit_row['冰点分']):.1f}/35 ｜
                控量防踩踏 {float(hit_row['控量分']):.1f}/25 ｜
                KDJ共振 {float(hit_row['共振分']):.1f}/20 ｜
                尾盘承接 {float(hit_row['承接分']):.1f}/20 ｜
                次日参考止盈 ¥{float(hit_row['target_price']):.2f} / 止损 ¥{float(hit_row['stop_loss']):.2f}
            </div>
            <div style="color:#CBD5E1;">📌 触发依据：{html.escape(str(hit_row['触发详情']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k_df = kline_map.get(verify_code)
    if k_df is None or k_df.empty:
        try:
            k_df = fetch_stock_daily(symbol=verify_code, days=155, adjust="qfq")
        except Exception as exc:
            st.warning(f"暂未能加载 {verify_code} 历史 K 线图：{exc}")
            k_df = None
    if k_df is not None and not k_df.empty:
        try:
            st.plotly_chart(build_strategy_reversion_kline_figure(k_df, hit_row, mode="ultrashort"), use_container_width=True)
        except Exception as exc:
            st.warning(f"超短 K 线验证图渲染异常：{exc}")


def _render_swing_strategy_tab() -> None:
    """Sub-module 3: 波段选股（1周–1月 · 地量超跌反转 + 布林下轨企稳首阳）."""
    from short_term_engine import (
        SWING_BACKTEST_STATS,
        SWING_BB_RECLAIM,
        SWING_LOW_VOL_REV,
        SWING_SCORE_SPECS,
        clear_short_term_cache,
        scan_swing_opportunities,
    )

    bt = SWING_BACKTEST_STATS
    st.markdown(
        f"""
        <div class="qp-diagnosis-box" style="border-left: 3px solid #10B981; margin-bottom: 0.9rem;">
            <div style="font-weight:700;color:#34D399;margin-bottom:0.35rem;">
                📊 实证回测优选策略：{html.escape(bt['strategy_title'])}
            </div>
            <div style="color:#E2E8F0;margin-bottom:0.30rem;">
                <strong>3年历史回测验证</strong>（{html.escape(bt['window'])} · 触发 <strong>{bt['sample_n']:,} 笔</strong>）：
                5日胜率 <strong>{bt['win_5d']:.1f}%</strong> ｜
                10日胜率 <strong>{bt['win_10d']:.1f}%</strong>（均+{bt['mean_10d']:.2f}%）｜
                <span style="color:#FCA5A5;font-weight:700;">20日胜率 {bt['win_20d']:.1f}%</span>
                （样本内 {bt['is_win_20d']:.1f}% / 样本外 {bt['oos_win_20d']:.1f}%）｜
                <span style="color:#FDE68A;font-weight:700;">20日均收益 +{bt['mean_20d']:.2f}%</span> ｜
                20日波段冲高≥5% <strong>{bt['max_5pct_rate']:.1f}%</strong> ｜ 盈亏比 <strong>{bt['plr_20d']:.2f}</strong>
            </div>
            <div style="color:#94A3B8;font-size:0.86rem;margin-bottom:0.25rem;">🔬 文献与对照：{html.escape(bt['baseline_note'])}</div>
            <div style="color:#CBD5E1;font-size:0.86rem;">⏱️ 交易纪律：{html.escape(bt['exit_discipline'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl1, ctrl2 = st.columns([3.6, 1.4])
    with ctrl1:
        sub_filter = st.radio(
            "波段信号筛选",
            options=["全部", SWING_LOW_VOL_REV, SWING_BB_RECLAIM],
            horizontal=True,
            key="qp_sw_pattern_filter",
        )
    with ctrl2:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 重新扫描波段机会", use_container_width=True, key="qp_sw_rescan_btn"):
            clear_short_term_cache()
            get_market_snapshot.clear()
            st.rerun()

    with st.expander("⚙️ 波段选股参数微调与独立「波段信号评分」体系说明", expanded=False):
        p1, p2, p3, p4 = st.columns([1.2, 1.2, 1.2, 1.0])
        with p1:
            min_ret20 = st.slider("20日累计回调门槛 (%)", -22.0, -6.0, -12.0, 1.0, key="qp_sw_min_ret20")
        with p2:
            max_dry = st.slider("地量阈值 (5日/20日均量上限)", 0.55, 0.95, 0.78, 0.02, key="qp_sw_max_dry")
        with p3:
            max_rsi14 = st.slider("RSI(14) 超卖上限", 28.0, 46.0, 38.0, 1.0, key="qp_sw_max_rsi14")
        with p4:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            exclude_bse = st.checkbox("排除北交所标的", value=True, key="qp_sw_exclude_bse")

        spec_df = pd.DataFrame(
            [{"评分维度（独立体系）": s["name"], "满分": f"{s['max_pts']} 分", "波段量价评估逻辑": s["desc"]} for s in SWING_SCORE_SPECS]
        )
        st.dataframe(spec_df, use_container_width=True, hide_index=True)

    progress_slot = st.empty()
    status_slot = st.empty()

    def _progress_cb(done: int, total: int, cur_code: str) -> None:
        if total > 0 and (done == 1 or done % 15 == 0 or done == total):
            progress_slot.progress(min(1.0, done / total))
            status_slot.caption(f"正在并发校验波段地量超跌与下轨企稳信号：{done} / {total} 只（当前：{cur_code}）...")

    try:
        scan_res = scan_swing_opportunities(
            min_ret20_drop=min_ret20,
            max_vol_dry_ratio=max_dry,
            max_rsi14=max_rsi14,
            max_candidates=260,
            exclude_bse=exclude_bse,
            on_progress=_progress_cb,
        )
    except Exception as exc:
        progress_slot.empty()
        status_slot.empty()
        st.error(f"波段选股扫描失败：{exc}")
        return
    finally:
        progress_slot.empty()
        status_slot.empty()

    results_df: pd.DataFrame = scan_res["results_df"]
    kline_map: dict[str, pd.DataFrame] = scan_res["kline_map"]
    meta: dict[str, Any] = scan_res["meta"]

    _render_strategy_scan_status_banner(
        meta,
        f"🌊 今日波段选股扫描（{meta.get('scan_date', '--')} · 命中 {meta['matched_total']} 只 1周–1月波段标的）",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("今日扫描日期", str(meta.get("scan_date", "--")), delta=f"候选池 {meta['coarse_candidates']} 只", delta_color="off")
    with k2:
        st.metric("命中波段标的", f"{meta['matched_total']} 只", delta="20日实证胜率 62.3%", delta_color="off")
    with k3:
        st.metric("📉 地量超跌反转", f"{meta.get('low_vol_rev_count', 0)} 只", delta="左侧潜伏 · 20日胜率 63.1%", delta_color="off")
    with k4:
        st.metric("🌅 下轨企稳首阳", f"{meta.get('bb_reclaim_count', 0)} 只", delta="右侧确认 · +6/-5胜率 52.5%", delta_color="off")

    if results_df.empty:
        st.info("在当前严格波段参数下暂未筛选出满足条件的标的，可在上方参数折叠区适度放宽「20日回调门槛」或「地量阈值」后重试。")
        return

    filtered_df = results_df.copy() if sub_filter == "全部" else results_df.loc[results_df["形态类型"] == sub_filter].copy().reset_index(drop=True)
    if sub_filter != "全部":
        filtered_df["排名"] = range(1, len(filtered_df) + 1)
    if filtered_df.empty:
        st.info(f"当前「{sub_filter}」信号暂无命中标的，可切换至「全部」查看另一类波段信号。")
        return

    st.markdown(
        f'<div class="qp-section-title">🏆 今日波段选股排行榜（{html.escape(sub_filter)} · 共 {len(filtered_df)} 只 · 按波段信号评分降序）</div>',
        unsafe_allow_html=True,
    )
    st.caption("提示：下方「一键波段 K 线验证区」自动叠加布林通道、MA20 目标位、风控止损线及 5日/20日均量线。")

    rows_html: list[str] = []
    for _, row in filtered_df.iterrows():
        rank_i = int(row["排名"])
        rank_clr = "#F59E0B" if rank_i <= 3 else ("#38BDF8" if rank_i <= 10 else "#94A3B8")
        price_val = float(row["最新价"]) if pd.notna(row["最新价"]) else float("nan")
        price_str = f"¥{price_val:.2f}" if math.isfinite(price_val) else "--"
        badge_txt = str(row["形态标签"])
        badge_bg = (
            "color:#6EE7B7;background:rgba(16,185,129,0.16);border:1px solid rgba(16,185,129,0.42);"
            if "地量" in badge_txt
            else "color:#FCA5A5;background:rgba(239,68,68,0.16);border:1px solid rgba(239,68,68,0.40);"
        )
        dry_txt = f"地量 {float(row['地量比']) * 100:.0f}% / RSI {float(row['RSI(14)']):.1f}"
        rows_html.append(
            "<tr>"
            f'<td class="qp-tbl-num" style="color:{rank_clr};font-weight:800;">#{rank_i}</td>'
            f'<td class="qp-tbl-num" style="color:#38BDF8;font-weight:700;">{html.escape(str(row["代码"]))}</td>'
            f'<td style="font-weight:700;color:#F8FAFC;white-space:nowrap;">{html.escape(str(row["名称"]))}</td>'
            f'<td style="color:#94A3B8;white-space:nowrap;">{html.escape(str(row["所属行业"]))}</td>'
            f'<td class="qp-tbl-num">{price_str}</td>'
            f'<td>{_render_pct_span_html(row["涨跌幅"])}</td>'
            f'<td>{_render_pct_span_html(row["20日涨跌幅"])}</td>'
            f'<td><span class="qp-rating-pill" style="{badge_bg}">{html.escape(badge_txt)}</span></td>'
            f'<td>{_render_score_bar_html(float(row["波段信号评分"]), " 分")}</td>'
            f'<td class="qp-tbl-num" style="color:#CBD5E1;white-space:nowrap;">{dry_txt}</td>'
            f'<td style="color:#CBD5E1;line-height:1.45;">{html.escape(str(row["触发详情"]))}</td>'
            "</tr>"
        )

    st.markdown(
        '<div class="qp-tbl-wrap"><table class="qp-tbl">'
        "<thead><tr>"
        "<th>排名</th><th>代码</th><th>名称</th><th>所属行业</th>"
        "<th>最新价</th><th>今日涨跌</th><th>20日涨跌</th><th>策略信号标签</th>"
        "<th>波段信号评分</th><th>量价/RSI</th><th>触发详情说明</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="qp-section-title">🔎 一键 K 线验证区（自动标注布林下轨、MA20 波段目标位与地量均量线）</div>', unsafe_allow_html=True)
    hit_row = _render_strategy_action_bar(
        filtered_df,
        score_col="波段信号评分",
        key_prefix=f"qp_sw_ver_{sub_filter}",
        prompt_label="选择要验证波段形态的标的（默认排名第 1，支持输入代码或名称）",
    )
    verify_code = str(hit_row["代码"])

    st.markdown(
        f"""
        <div class="qp-diagnosis-box">
            <div style="font-weight:700;color:#34D399;margin-bottom:0.35rem;">
                {html.escape(str(hit_row['形态标签']))} · {html.escape(str(hit_row['名称']))}（{html.escape(verify_code)} · {html.escape(str(hit_row['所属行业']))}） ｜ 波段信号评分 {float(hit_row['波段信号评分']):.1f} / 100
            </div>
            <div style="margin-bottom:0.3rem;">
                <strong>分项拆解：</strong>
                地量筹码 {float(hit_row['地量分']):.1f}/30 ｜
                超跌空间 {float(hit_row['空间分']):.1f}/30 ｜
                指标共振 {float(hit_row['共振分']):.1f}/20 ｜
                企稳风控 {float(hit_row['企稳分']):.1f}/20 ｜
                波段目标 ¥{float(hit_row['target_price']):.2f} / 止损参考 ¥{float(hit_row['stop_loss']):.2f}
            </div>
            <div style="color:#CBD5E1;">📌 触发依据：{html.escape(str(hit_row['触发详情']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k_df = kline_map.get(verify_code)
    if k_df is None or k_df.empty:
        try:
            k_df = fetch_stock_daily(symbol=verify_code, days=155, adjust="qfq")
        except Exception as exc:
            st.warning(f"暂未能加载 {verify_code} 历史 K 线图：{exc}")
            k_df = None
    if k_df is not None and not k_df.empty:
        try:
            st.plotly_chart(build_strategy_reversion_kline_figure(k_df, hit_row, mode="swing"), use_container_width=True)
        except Exception as exc:
            st.warning(f"波段 K 线验证图渲染异常：{exc}")


def render_short_term_page() -> None:
    """Module 8: 策略选股（突破选股 / 超短选股·一夜持股 / 波段选股·1周–1月）."""
    render_page_header(MENU_SHORT_TERM, status_tag="MULTI-STRATEGY · BACKTEST-VERIFIED ENGINE")

    # On-demand horizontal module switcher (runs ONLY the active strategy so cloud hosts stay fast!)
    strategy_module = st.radio(
        "选择策略选股模块（按需极速扫描，当日内切换秒开）",
        options=[
            "🚀 突破选股（横盘放量/回踩）",
            "⚡ 超短选股（一夜持股·T+1）",
            "🌊 波段选股（1周–1月）",
        ],
        horizontal=True,
        key="qp_strategy_active_module",
    )

    if strategy_module.startswith("🚀"):
        _render_breakout_strategy_tab()
    elif strategy_module.startswith("⚡"):
        _render_ultrashort_strategy_tab()
    else:
        _render_swing_strategy_tab()

    st.divider()
    st.caption("⚠️ 风险提示：策略选股信号与历史回测统计均基于公开历史量价数据计算，过往胜率不代表未来收益，仅供量化学习与研究参考，不构成任何投资建议。")


PAGE_ROUTES: dict[str, Callable[[], None]] = {
    MENU_STOCK_PROFILE: render_stock_profile_page,
    MENU_WATCHLIST: render_watchlist_page,
    MENU_SCORING_MODEL: render_scoring_model_page,
    MENU_POOL_MONITOR: render_pool_monitor_page,
    MENU_TIMESERIES_LAB: render_timeseries_lab_page,
    MENU_OPTIONS_SENTIMENT: render_options_sentiment_page,
    MENU_INDUSTRY_PANORAMA: render_industry_panorama_page,
    MENU_SHORT_TERM: render_short_term_page,
}


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | 量化金融分析终端",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = load_watchlist()
    st.session_state.setdefault("qp_active_menu", MENU_STOCK_PROFILE)
    st.session_state.setdefault("qp_selected_stock_code", "600519")

    inject_custom_css()
    active_menu = render_sidebar()
    PAGE_ROUTES[active_menu]()


if __name__ == "__main__":
    main()
