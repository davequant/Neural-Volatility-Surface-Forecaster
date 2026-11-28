"""OptionsDX parsing and gap-safe surface datasets, on fabricated data (no vendor files)."""

import numpy as np
import pandas as pd
import pytest

from nvsf.data.base import CHAIN_COLUMNS
from nvsf.data.optionsdx import OptionsDXArchive, parse_month
from nvsf.features import build_dataset
from nvsf.pipeline import mask_calendar_gaps

HEADER = ("[QUOTE_UNIXTIME], [QUOTE_READTIME], [QUOTE_DATE], [QUOTE_TIME_HOURS], [UNDERLYING_LAST], "
          "[EXPIRE_DATE], [EXPIRE_UNIX], [DTE], [C_DELTA], [C_GAMMA], [C_VEGA], [C_THETA], [C_RHO], "
          "[C_IV], [C_VOLUME], [C_LAST], [C_SIZE], [C_BID], [C_ASK], [STRIKE], [P_BID], [P_ASK], "
          "[P_SIZE], [P_LAST], [P_DELTA], [P_GAMMA], [P_VEGA], [P_THETA], [P_RHO], [P_IV], "
          "[P_VOLUME], [STRIKE_DISTANCE], [STRIKE_DISTANCE_PCT]")


def _row(date, expiry, strike, cb, ca, pb, pa, civ="", piv="0.2"):
    return (f"0, {date} 16:00, {date}, 16.0, 4000.0, {expiry}, 0, 30.0, 0.5, 0, 0, 0, 0, {civ}, 1.0, "
            f"0.0, 1 x 1, {cb}, {ca}, {strike}, {pb}, {pa}, 1 x 1, 0.0, -0.5, 0, 0, 0, 0, {piv}, , 0, 0")


def _month_text():
    rows = [HEADER]
    for d in ("2023-01-04", "2023-01-05"):
        rows.append(_row(d, "2023-02-17", 3900, 150.0, 151.0, 40.0, 41.0))
        rows.append(_row(d, "2023-02-17", 4100, 45.0, 46.0, 140.0, 141.0, civ="0.18"))
    return "\n".join(rows) + "\n"


def test_parse_month_to_long_schema():
    df = parse_month(_month_text())
    assert list(df.columns) == CHAIN_COLUMNS
    assert len(df) == 8                                  # 2 days x 2 strikes x call/put
    assert set(df["option_type"]) == {"C", "P"}
    c = df[(df.option_type == "C") & (df.strike == 4100)].iloc[0]
    assert (c.bid, c.ask, c.spot) == (45.0, 46.0, 4000.0)
    assert c.vendor_iv == pytest.approx(0.18)
    p = df[(df.option_type == "P") & (df.strike == 3900)].iloc[0]
    assert (p.bid, p.ask) == (40.0, 41.0)
    assert np.isnan(df[(df.option_type == "C") & (df.strike == 3900)].vendor_iv).all()  # blank IV
    assert df["quote_date"].dt.date.astype(str).unique().tolist() == ["2023-01-04", "2023-01-05"]


def test_parse_rejects_other_files():
    with pytest.raises(ValueError):
        parse_month("a,b\n1,2\n")


def test_archive_reads_plain_txt_and_reports_gaps(tmp_path):
    for key in ("202301", "202303"):
        (tmp_path / f"spx_eod_{key}.txt").write_text(_month_text())
    arch = OptionsDXArchive(tmp_path)
    assert arch.months == ["202301", "202303"]
    assert arch.missing_months() == ["202302"]
    days = list(arch.iter_days(["202301"]))
    assert len(days) == 2 and all(d["quote_date"].nunique() == 1 for d in days)


def test_missing_folder_has_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="optionsdx_dir"):
        OptionsDXArchive(tmp_path / "nope")


def test_targets_and_features_never_span_a_gap():
    cal = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    levels = pd.DataFrame({"A": 20 * np.exp(np.cumsum(rng.normal(0, 0.02, len(cal))))}, index=cal)
    holed = levels.drop(cal[100:120])                    # a 20-day hole
    ds = mask_calendar_gaps(build_dataset(holed, [1, 5]), cal)
    pos = pd.Series(cal.get_indexer(ds.X.index), index=ds.X.index)
    # no feature row whose 22-day lookback crosses the hole
    assert not ((pos >= 100) & (pos < 120 + 22)).any()
    # every surviving target is realised exactly h trading days later
    full = build_dataset(levels, [1, 5])
    for col in ds.Y.columns:
        ok = ds.Y[col].dropna()
        assert np.allclose(ok, full.Y.loc[ok.index, col])
    # the last rows before the hole lose their 5-day target, not their 1-day one
    assert np.isnan(ds.Y.loc[cal[97], (5, "A")]) and not np.isnan(ds.Y.loc[cal[98], (1, "A")])
