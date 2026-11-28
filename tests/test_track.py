import numpy as np
import pandas as pd

from nvsf.track import score, summary


def test_score_uses_the_close_h_trading_days_later():
    idx = pd.bdate_range("2026-01-05", periods=10)
    levels = pd.DataFrame({"VIX": np.arange(10, 20, dtype=float)}, index=idx)
    track = pd.DataFrame({"made_on": [str(idx[2].date()), str(idx[8].date())], "model": ["HAR", "HAR"],
                          "h": [5, 5], "series": ["VIX", "VIX"], "level": [12.0, 18.0],
                          "forecast": [13.0, 17.0]})
    s = score(track, levels)
    assert s.loc[0, "target_date"] == idx[7] and s.loc[0, "actual"] == 17.0
    assert np.isnan(s.loc[1, "actual"])                  # outcome not known yet
    sm = summary(s)
    assert sm.loc[0, "scored"] == 1 and sm.loc[0, "hit_rate"] == 1.0
