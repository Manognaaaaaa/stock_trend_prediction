"""Backtester (docs/STEPS.md, Step 3).

Each week: drop stocks at the +10% limit on the rebalance day, that did not
trade on it, or that traded fewer than 3 days; buy the top 10% by score, equal
weight, long only; invest `exposure` of capital and hold the rest in cash at 0%;
hold one week; cost = cost_bps x turnover. Benchmarks: TASI buy and hold and
the equal-weight universe.
"""
import logging
import math

import numpy as np
import pandas as pd

from src.utils import get_path, load_config, setup_logging, write_table

logger = logging.getLogger(__name__)

KEYS = ["week_end", "symbol"]


def tradable_universe(model_table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows that can be bought on week_end, with the realised next-week simple return."""
    min_days = cfg["universe"]["min_days_traded_per_week"]
    ok = model_table["traded_on_week_end"] & ~model_table["limit_up_on_week_end"] & (model_table["days_traded"] >= min_days)
    out = model_table.loc[ok, [*KEYS, "fwd_ret"]].copy()
    # fwd_ret is NaN when the next week has no clean price (suspension, flagged day, end of data).
    # The position is then counted at 0% for that week; the share of such holdings is reported.
    out["ret_missing"] = out["fwd_ret"].isna()
    out["ret"] = np.expm1(out["fwd_ret"]).fillna(0.0)
    return out.drop(columns="fwd_ret")


def run_backtest(scores: pd.DataFrame, model_table: pd.DataFrame, cfg: dict,
                 exposure: pd.Series | None = None, cost_bps: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest the original rule: rebalance weekly into the top top_pct; return (weekly results, holdings)."""
    return run_backtest_rules(scores, model_table, cfg, exposure=exposure, cost_bps=cost_bps)


def smooth_scores(scores: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Each stock's score as the mean of its within-week percentile rank over its last `weeks` scored weeks."""
    out = scores[[*KEYS, "score"]].sort_values(["symbol", "week_end"]).copy()
    out["score"] = out.groupby("week_end")["score"].rank(pct=True)
    if weeks > 1:
        out["score"] = out.groupby("symbol")["score"].transform(lambda s: s.rolling(weeks, min_periods=1).mean())
    return out


def rule_universe(scores: pd.DataFrame, model_table: pd.DataFrame, cfg: dict, smooth_weeks: int) -> pd.DataFrame:
    """Every eligible row with its (smoothed) score, buyable flag and next-week simple return."""
    min_days = cfg["universe"]["min_days_traded_per_week"]
    mt = model_table[[*KEYS, "fwd_ret", "traded_on_week_end", "limit_up_on_week_end", "days_traded"]]
    out = mt.merge(smooth_scores(scores, smooth_weeks), on=KEYS, how="inner")
    out["buyable"] = out["traded_on_week_end"] & ~out["limit_up_on_week_end"] & (out["days_traded"] >= min_days)
    out["ret_missing"] = out["fwd_ret"].isna()
    out["ret"] = np.expm1(out["fwd_ret"]).fillna(0.0)
    return out


def choose_holdings(week: pd.DataFrame, held: set[str], top_pct: float, keep_pct: float | None) -> set[str]:
    """Rebalance: keep held stocks still ranked inside keep_pct, then fill with the best buyable stocks."""
    buyable = week.loc[week["buyable"]].sort_values("score", ascending=False)
    if buyable.empty:  # nothing can be bought (e.g. a holiday week end): keep what is still listed
        return held & set(week["symbol"])
    n = max(1, math.ceil(top_pct * len(buyable)))
    keep = set()
    if keep_pct is not None and held:
        cut = math.ceil(keep_pct * len(week))
        ranked = week.sort_values("score", ascending=False).head(cut)
        keep = set(ranked.loc[ranked["symbol"].isin(held), "symbol"][:n])
    new = [s for s in buyable["symbol"] if s not in keep][: n - len(keep)]
    return keep | set(new)


def run_backtest_rules(scores: pd.DataFrame, model_table: pd.DataFrame, cfg: dict, hold_weeks: int = 1,
                       keep_pct: float | None = None, smooth_weeks: int = 1, exposure: pd.Series | None = None,
                       cost_bps: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest with lower-turnover rules: rebalance every hold_weeks, a keep band, smoothed scores.

    Between rebalances the holdings are kept (a stock that leaves the eligible universe is sold).
    At a rebalance, held stocks still ranked inside the top keep_pct are kept and the rest of the
    top_pct slots go to the best buyable stocks. With the defaults this equals run_backtest.
    """
    port = cfg["portfolio"]
    cost_bps = port["cost_bps_base"] if cost_bps is None else cost_bps
    uni = rule_universe(scores, model_table, cfg, smooth_weeks)
    weeks = pd.DatetimeIndex(sorted(scores["week_end"].unique()), name="week_end")
    exp = pd.Series(1.0, index=weeks) if exposure is None else exposure.reindex(weeks).fillna(1.0)
    by_week = dict(tuple(uni.groupby("week_end")))
    held, prev_w, rows, holds = set(), {}, [], []
    for i, week_end in enumerate(weeks):
        week = by_week.get(week_end, uni.iloc[0:0])
        present = set(week["symbol"])
        if i % hold_weeks == 0:
            held = choose_holdings(week, held, port["top_pct"], keep_pct)
        else:
            held = held & present
        w = {s: exp[week_end] / len(held) for s in held} if held else {}
        turnover = sum(abs(w.get(s, 0.0) - prev_w.get(s, 0.0)) for s in set(w) | set(prev_w))
        h = week.loc[week["symbol"].isin(held), [*KEYS, "ret", "ret_missing"]].assign(weight=lambda x: x["symbol"].map(w))
        holds.append(h)
        gross = float((h["ret"] * exp[week_end] / max(len(held), 1)).sum())
        rows.append({"week_end": week_end, "exposure": exp[week_end], "gross": gross, "turnover": turnover,
                     "n_holdings": len(held), "missing_ret_share": float(h["ret_missing"].mean()) if len(h) else 0.0})
        prev_w = w
    weekly = pd.DataFrame(rows)
    weekly["cost"] = cost_bps / 1e4 * weekly["turnover"]
    weekly["net"] = weekly["gross"] - weekly["cost"]
    cols = ["week_end", "exposure", "gross", "turnover", "cost", "net", "n_holdings", "missing_ret_share"]
    return weekly[cols], pd.concat(holds, ignore_index=True)


def equal_weight_universe(model_table: pd.DataFrame, cfg: dict, weeks: pd.DatetimeIndex | None = None) -> pd.Series:
    """Weekly return of an equal-weight portfolio of every tradable stock (gross, before costs)."""
    uni = tradable_universe(model_table, cfg)
    ret = uni.groupby("week_end")["ret"].mean().rename("ew_universe")
    return ret if weeks is None else ret.reindex(weeks)


def tasi_weekly(market_daily: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.Series:
    """TASI buy-and-hold return from each week_end close to the next week_end close."""
    tasi = market_daily.loc[market_daily["series"] == "tasi"].set_index("date")["close"]
    close = tasi.reindex(weeks)
    return (close.shift(-1) / close - 1).rename("tasi")


def summarize(net: pd.Series, cfg: dict) -> dict:
    """Annualised return, volatility and Sharpe of a weekly return series."""
    r = net.dropna()
    n = cfg["portfolio"]["weeks_per_year"]
    ann_ret = (1 + r).prod() ** (n / len(r)) - 1 if len(r) else np.nan
    ann_vol = r.std() * math.sqrt(n)
    return {"weeks": len(r), "ann_return": ann_ret, "ann_vol": ann_vol,
            "sharpe": r.mean() / r.std() * math.sqrt(n) if r.std() > 0 else np.nan}


def sanity_scores(model_table: pd.DataFrame, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Scores for the three sanity checks: random, perfect foresight and 12-month momentum."""
    base = model_table[KEYS].copy()
    rng = np.random.default_rng(seed)
    return {"random": base.assign(score=rng.random(len(base))),
            "perfect_foresight": base.assign(score=model_table["target"].to_numpy()),
            "momentum_12m": base.assign(score=model_table["ret_12m"].to_numpy())}


def sanity_table(model_table: pd.DataFrame, market_daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run the three sanity checks and the two benchmarks over all weeks with a target."""
    mt = model_table.loc[model_table["target"].notna()]
    weeks = pd.DatetimeIndex(sorted(mt["week_end"].unique()))
    ew = equal_weight_universe(model_table, cfg, weeks)
    rows = []
    for name, scores in sanity_scores(mt).items():
        weekly, _ = run_backtest(scores, model_table, cfg)
        net = weekly.set_index("week_end")["net"]
        excess = net - ew
        rows.append({"method": name, **summarize(net, cfg),
                     "mean_weekly_excess_vs_ew": excess.mean(), "mean_weekly_cost": weekly["cost"].mean(),
                     "mean_turnover": weekly["turnover"].mean()})
    for name, series in [("ew_universe", ew), ("tasi", tasi_weekly(market_daily, weeks))]:
        rows.append({"method": name, **summarize(series, cfg)})
    return pd.DataFrame(rows)


def main() -> None:
    """Run the backtester sanity checks on the real model table."""
    setup_logging()
    cfg = load_config()
    processed = get_path("processed")
    model_table = pd.read_parquet(processed / "model_table.parquet")
    market_daily = pd.read_parquet(processed / "market_daily.parquet")
    table = sanity_table(model_table, market_daily, cfg)
    logger.info("backtest sanity checks:\n%s", table.round(4).to_string(index=False))
    write_table(table, "backtest_sanity")


if __name__ == "__main__":
    main()
