import numpy as np
import pandas as pd

from nvsf.data.cboe_futures import constant_maturity, parse_vx_csv, vx_expiry
from nvsf.evaluation.trading import deflated_sharpe, probabilistic_sharpe, run_rule


def test_vx_expiry_known_dates():
    assert str(vx_expiry(2023, 1).date()) == "2023-01-18"
    assert str(vx_expiry(2020, 3).date()) == "2020-03-18"
    assert str(vx_expiry(2026, 12).date()) == "2026-12-16"


def test_parse_falls_back_to_close_when_settle_is_zero():
    text = ("Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
            "2013-04-22,F (Jan 2014),19.65,19.7,19.55,19.55,0,0,4,0,4\n"
            "2013-04-23,F (Jan 2014),19.7,20.2,19.2,19.35,19.40,0,363,0,303\n")
    df = parse_vx_csv(text)
    assert list(df.price) == [19.55, 19.40]


def _toy_contracts():
    dates = pd.bdate_range("2024-01-02", periods=40)
    e1, e2 = pd.Timestamp("2024-01-17"), pd.Timestamp("2024-02-14")
    e3 = pd.Timestamp("2024-03-20")
    rows = []
    for i, d in enumerate(dates):
        for e, base in ((e1, 14.0), (e2, 15.0), (e3, 16.0)):
            if d <= e:
                rows.append({"date": d, "expiry": e, "price": base + 0.1 * i})
    return pd.DataFrame(rows)


def test_constant_maturity_weights_bracket_30_days():
    cm = constant_maturity(_toy_contracts())
    assert np.allclose(cm.w1 + cm.w2, 1) and (cm.w1 >= 0).all() and (cm.w2 >= 0).all()
    d = cm.index[0]
    dte1, dte2 = (cm.loc[d, "e1"] - d).days, (cm.loc[d, "e2"] - d).days
    assert dte1 <= 30 <= dte2


def test_rule_pnl_and_costs():
    c = _toy_contracts()
    cm = constant_maturity(c)
    prices = c.pivot_table(index="date", columns="expiry", values="price")
    long_ = run_rule(pd.Series(1.0, index=cm.index), cm, prices, cost=0.05)
    # every contract rises 0.1 a day: a long earns about 0.1 a day before costs
    assert np.allclose(long_["gross"].iloc[1:10], 0.1)
    assert long_["cost"].iloc[0] == 0.05            # opening one contract
    flip = pd.Series(np.where(np.arange(len(cm)) % 2 == 0, 1.0, -1.0), index=cm.index)
    f = run_rule(flip, cm, prices, cost=0.05)
    assert (f["cost"].iloc[1:5] > 0.09).all()        # reversing costs two contracts


def test_psr_and_dsr_behave():
    rng = np.random.default_rng(0)
    good = pd.Series(rng.normal(0.1, 1, 2000))
    noise = pd.Series(rng.normal(0.0, 1, 2000))
    assert probabilistic_sharpe(good) > 0.99 and 0.05 < probabilistic_sharpe(noise) < 0.95
    many = [s * np.sqrt(252) for s in rng.normal(0, 0.03, 50)]
    assert deflated_sharpe(good, many) < probabilistic_sharpe(good)
