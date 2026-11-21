"""Offline unit tests for the inference helpers.

These tests deliberately avoid loading model weights so they run without network
access. They cover two regressions that the golden tests cannot catch because the
golden tests always call `.eval()` and pass `top_p=1.0`:

* ``top_k_top_p_filtering`` used to return early in the top-k branch, silently
  ignoring ``top_p``.
* ``calc_time_stamps`` only accepted a ``pd.Series`` although the public
  docstrings advertise ``pd.DatetimeIndex``.
"""

import pandas as pd
import torch

from model.kronos import calc_time_stamps, top_k_top_p_filtering


def test_top_p_is_applied_even_when_top_k_is_set():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    filtered = top_k_top_p_filtering(logits.clone(), top_k=5, top_p=0.5)

    kept = int((filtered > -1e9).sum().item())
    assert kept < 5, "top_p must truncate the distribution even when top_k > 0"
    assert kept >= 1, "at least one token must survive filtering"


def test_top_p_alone_matches_expected_kept_mass():
    logits = torch.zeros(1, 10)
    filtered = top_k_top_p_filtering(logits.clone(), top_k=0, top_p=0.3)
    probs = torch.softmax(filtered, dim=-1)
    # Nucleus sampling keeps the smallest prefix whose mass reaches top_p.
    assert probs.sum().item() > 0.99
    kept = int((filtered > -1e9).sum().item())
    assert 1 <= kept <= 4, f"top_p=0.3 on a uniform 10-way distribution kept {kept} tokens"


def test_calc_time_stamps_accepts_datetimeindex():
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    stamps = calc_time_stamps(index)

    assert list(stamps.columns) == ["minute", "hour", "weekday", "day", "month"]
    assert len(stamps) == 3
    assert int(stamps["day"].iloc[0]) == 1


def test_calc_time_stamps_accepts_series():
    series = pd.Series(pd.date_range("2024-03-05 09:30", periods=2, freq="h"))
    stamps = calc_time_stamps(series)
    assert int(stamps["hour"].iloc[0]) == 9
    assert int(stamps["minute"].iloc[0]) == 30
