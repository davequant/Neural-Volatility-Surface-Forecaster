# Development runs (pre-2021 data only)

Output of `scripts/dev_tune.py`, kept as the record of every neural variant
tried. Each run truncates the data at `walkforward.holdout_start` (2021-01-01),
refits every 63 days and averages 3 seeds (cheaper than the final study). The
numbers are out-of-sample R² vs the random walk in percent, over 2014-04 to
2020-12.

Round 1 (plain wide-and-deep MLPs: base, small_reg, tiny_strong, wide_drop):
none beat HAR on average. Round 2 (networks trained on HAR residuals): better,
but still behind HAR. `har_resid_small` scored best and was frozen in
`configs/default.toml` before the full run.
