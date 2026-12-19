"""Target (docs/SPEC_STEPS_0_2.md, Section 4.3).

target = next-week return (week_end close to next week_end close, D8) minus the
mean next-week return of the stock's sector group that week. Small industry
groups are pooled by broad group. python -m src.features builds and saves it.
"""
import pandas as pd

from src.clean import week_end_list, week_end_map
from src.features import main as build_all
from src.features import rank_scale

KEYS = ["week_end", "symbol"]
OTHER = "Other"


def assign_sector_groups(panel_week: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add sector_group to eligible rows; return (rows, mapping week_end/industry_group/sector_group/n_stocks)."""
    min_n = cfg["universe"]["min_sector_size"]
    elig = panel_week.loc[panel_week["eligible"], [*KEYS, "industry_group", "broad_group"]]
    counts = (elig.groupby(["week_end", "industry_group", "broad_group"]).size()
              .rename("n_stocks").reset_index())
    small = counts["n_stocks"] < min_n
    pool_n = counts["n_stocks"].where(small, 0).groupby([counts["week_end"], counts["broad_group"]]).transform("sum")
    counts["sector_group"] = counts["industry_group"].where(~small, counts["broad_group"].where(pool_n >= min_n, OTHER))
    counts["sector_group"] = counts["sector_group"].astype("string")
    mapping = counts[["week_end", "industry_group", "sector_group", "n_stocks"]]
    rows = elig.merge(mapping[["week_end", "industry_group", "sector_group"]], on=["week_end", "industry_group"])
    return rows, mapping.sort_values(["week_end", "industry_group"]).reset_index(drop=True)


def compute_forward_returns(daily: pd.DataFrame, panel: pd.DataFrame, calendar: pd.DatetimeIndex,
                            horizon: int = 1) -> pd.DataFrame:
    """Return fwd_ret, target_end_date and target_days over the next `horizon` weeks (D8, D9, D13).

    The window is (W, W_h] where W_h is the h-th week_end after W. fwd_ret is NaN if the stock
    did not trade on W, has no trading row in any of the h weeks, or any daily ret in it is NaN.
    """
    weeks = week_end_list(calendar)
    target_end = pd.Series(weeks[horizon:], index=weeks[:-horizon])
    cal = week_end_map(calendar)[["date", "week_end"]]
    days_in_week = cal.groupby("week_end").size()
    # Dates in (W, W'] are exactly the trading days of week W'.
    d = daily[["symbol", "date", "ret"]].merge(cal, on="date")
    d["is_nan"] = d["ret"].isna()
    agg = d.groupby(["symbol", "week_end"]).agg(
        fwd_sum=("ret", "sum"), n_rows=("ret", "size"), n_nan=("is_nan", "sum"),
    ).reset_index().rename(columns={"week_end": "w"})
    out = panel[[*KEYS, "traded_on_week_end"]].copy()
    out["target_end_date"] = out["week_end"].map(target_end)
    out["fwd_ret"], out["target_days"], ok = 0.0, 0, out["traded_on_week_end"] & out["target_end_date"].notna()
    for k in range(1, horizon + 1):
        wk = out["week_end"].map(pd.Series(weeks[k:], index=weeks[:-k]))
        part = out[["symbol"]].assign(w=wk).merge(agg, on=["symbol", "w"], how="left")
        ok &= ((part["n_rows"] > 0) & (part["n_nan"] == 0)).to_numpy()
        out["fwd_ret"] += part["fwd_sum"].fillna(0.0).to_numpy()
        out["target_days"] += wk.map(days_in_week).fillna(0).astype(int).to_numpy()
    out["fwd_ret"] = out["fwd_ret"].where(ok)
    out["target_days"] = out["target_days"].where(out["target_end_date"].notna()).astype("Int64")
    return out[[*KEYS, "fwd_ret", "target_end_date", "target_days"]]


def make_target(panel: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """target = fwd_ret minus its (week_end, sector_group) mean; target_rank in [-1, 1], NaN kept."""
    out = panel.merge(fwd, on=KEYS, how="left")
    sector_mean = out.groupby(["week_end", "sector_group"])["fwd_ret"].transform("mean")
    out["target"] = out["fwd_ret"] - sector_mean
    out["target_rank"] = out["target"]
    return rank_scale(out, ["target_rank"], fill=False)


TARGET_COLS = ["fwd_ret", "target", "target_rank", "target_end_date", "target_days"]


def horizon_suffix(horizon: int) -> str:
    """Column suffix of a target horizon ("" for the main one-week target)."""
    return "" if horizon == 1 else f"_h{horizon}"


def build_target(daily: pd.DataFrame, panel: pd.DataFrame, calendar: pd.DatetimeIndex,
                 cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return target columns for eligible rows (main horizon plus target.extra_horizons) and the sector mapping."""
    rows, mapping = assign_sector_groups(panel, cfg)
    out = rows[[*KEYS, "sector_group"]]
    for h in [1, *cfg["target"].get("extra_horizons", [])]:
        fwd = compute_forward_returns(daily, panel.loc[panel["eligible"]], calendar, horizon=h)
        tgt = make_target(rows, fwd)[[*KEYS, *TARGET_COLS]]
        out = out.merge(tgt.rename(columns={c: c + horizon_suffix(h) for c in TARGET_COLS}), on=KEYS)
    return out, mapping


def main() -> None:
    """The target is built with the rest of Step 2: run python -m src.features."""
    build_all()


if __name__ == "__main__":
    main()
