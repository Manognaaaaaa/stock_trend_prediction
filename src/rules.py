"""Lower-turnover trading rules, chosen without looking at the test year.

The original rule (rebalance every week into the top 10%) trades away most of the
ranking edge: weekly turnover near 100% costs about 23 bps a week. This module
backtests a grid of lower-turnover rules (config `rules`): rebalance every 1, 2 or
4 weeks; keep a held stock while it stays inside a wider band; smooth each
stock's score over its last few weeks.

To avoid fitting the rule to the test data, the rule for test year T is the one
with the best net Sharpe over the earlier test years only (walk-forward); the
first test year uses the original rule. The full grid over all test years is
also saved, for information only (it is in-sample for the rule choice).
"""
import itertools
import logging

import numpy as np
import pandas as pd

from src.backtest import equal_weight_universe, run_backtest_rules, summarize
from src.utils import get_path, load_config, setup_logging, write_table

logger = logging.getLogger(__name__)

ORIGINAL = (1, None, 1)


def rule_grid(cfg: dict) -> list[tuple[int, float | None, int]]:
    """Every (hold_weeks, keep_pct, smooth_weeks) combination in the config."""
    r = cfg["rules"]
    keep = [None if k is None or k <= cfg["portfolio"]["top_pct"] else k for k in r["keep_pct"]]
    return list(itertools.product(r["hold_weeks"], keep, r["smooth_weeks"]))


def rule_name(rule: tuple) -> str:
    """Readable label of a rule."""
    hold, keep, smooth = rule
    return f"hold{hold}_keep{int(keep * 100) if keep else 'none'}_smooth{smooth}"


def run_grid(scores: pd.DataFrame, model_table: pd.DataFrame, cfg: dict,
             exposure: pd.Series | None = None) -> dict[tuple, pd.DataFrame]:
    """Weekly backtest of every rule in the grid."""
    return {rule: run_backtest_rules(scores, model_table, cfg, hold_weeks=rule[0], keep_pct=rule[1],
                                     smooth_weeks=rule[2], exposure=exposure)[0].set_index("week_end")
            for rule in rule_grid(cfg)}


def walk_forward(runs: dict[tuple, pd.DataFrame], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick each year's rule by net Sharpe on earlier years only; return (weekly results, choices)."""
    weeks = runs[ORIGINAL].index
    years = sorted(set(weeks.year))
    parts, choices = [], []
    for year in years:
        past = weeks.year < year
        if past.sum() < cfg["rules"]["min_past_weeks"]:
            best = ORIGINAL
        else:
            sharpe = {r: summarize(w.loc[past, "net"], cfg)["sharpe"] for r, w in runs.items()}
            best = max(sharpe, key=lambda r: -np.inf if np.isnan(sharpe[r]) else sharpe[r])
        parts.append(runs[best].loc[weeks.year == year])
        choices.append({"year": year, "rule": rule_name(best)})
    return pd.concat(parts), pd.DataFrame(choices)


def method_rows(name: str, runs: dict, wf: pd.DataFrame, ew: pd.Series, cfg: dict) -> list[dict]:
    """Summary rows: original rule, walk-forward rule, and the grid (in-sample)."""
    def row(label: str, w: pd.DataFrame) -> dict:
        """Performance of one weekly series."""
        return {"method": name, "rule": label, **summarize(w["net"], cfg), "turnover": w["turnover"].mean(),
                "gross_excess_vs_ew": (w["gross"] - ew.reindex(w.index)).mean(),
                "net_excess_vs_ew": (w["net"] - ew.reindex(w.index)).mean()}
    rows = [row("original_weekly", runs[ORIGINAL]), row("walk_forward", wf)]
    rows += [{**row(rule_name(r), w), "in_sample": True} for r, w in runs.items()]
    return rows


def significance_table(cfg: dict) -> pd.DataFrame:
    """Block-bootstrap Sharpe differences: walk-forward rule vs the original rule, the equal-weight universe and TASI."""
    from src.backtest import run_backtest, tasi_weekly
    from src.evaluate import bootstrap_sharpe_diff, method_scores

    processed = get_path("processed")
    model_table = pd.read_parquet(processed / "model_table.parquet")
    market_daily = pd.read_parquet(processed / "market_daily.parquet")
    weekly = pd.read_parquet(processed / "rules_weekly.parquet")
    scores = method_scores()
    rows = []
    for name, grp in weekly.groupby("method"):
        wf = grp.set_index("week_end")["net"]
        weeks = pd.DatetimeIndex(wf.index)
        base = {"original_rule": run_backtest(scores[name], model_table, cfg)[0].set_index("week_end")["net"],
                "original_simple_avg": run_backtest(scores["simple_avg"], model_table, cfg)[0].set_index("week_end")["net"],
                "ew_universe": equal_weight_universe(model_table, cfg, weeks), "tasi": tasi_weekly(market_daily, weeks)}
        for vs, r in base.items():
            rows.append({"method": name, "vs": vs, **bootstrap_sharpe_diff(wf, r, cfg)})
    return pd.DataFrame(rows)


def main() -> None:
    """Grid and walk-forward rule results for the main methods."""
    from src.evaluate import method_scores

    setup_logging()
    cfg = load_config()
    processed, tables = get_path("processed"), get_path("tables")
    model_table = pd.read_parquet(processed / "model_table.parquet")
    scores = {m: s for m, s in method_scores().items() if m in cfg["rules"]["methods"]}
    weeks = None
    rows, choice_rows, weekly_parts = [], [], []
    for name, s in scores.items():
        runs = run_grid(s, model_table, cfg)
        weeks = runs[ORIGINAL].index if weeks is None else weeks
        ew = equal_weight_universe(model_table, cfg, runs[ORIGINAL].index)
        wf, choices = walk_forward(runs, cfg)
        rows += method_rows(name, runs, wf, ew, cfg)
        choice_rows.append(choices.assign(method=name))
        weekly_parts.append(wf[["net", "gross", "turnover"]].assign(method=name).reset_index())
        logger.info("%s: original Sharpe %.2f, walk-forward Sharpe %.2f", name,
                    summarize(runs[ORIGINAL]["net"], cfg)["sharpe"], summarize(wf["net"], cfg)["sharpe"])
    ew = equal_weight_universe(model_table, cfg, weeks)
    rows.append({"method": "ew_universe", "rule": "buy_and_hold_universe", **summarize(ew, cfg)})
    table = pd.DataFrame(rows)
    table["in_sample"] = table["in_sample"].fillna(False).astype(bool) if "in_sample" in table else False
    write_table(table, "rules_results")
    write_table(pd.concat(choice_rows, ignore_index=True), "rules_choices")
    pd.concat(weekly_parts, ignore_index=True).to_parquet(processed / "rules_weekly.parquet", index=False)
    main_rows = table.loc[table["rule"].isin(["original_weekly", "walk_forward", "buy_and_hold_universe"])]
    logger.info("rules:\n%s", main_rows[["method", "rule", "ann_return", "sharpe", "turnover"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
