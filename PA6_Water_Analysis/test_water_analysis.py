"""Test PA6 data extraction and statistics with small known datasets.

Programmer: Michael Friesen
Course: ENSC 201, Fall 2026; Programming Assignment #6
Version: 1.0; Date: 2026-11-03
Sources: PA6; OpenAI ChatGPT assisted with test design and verification.
"""

import pytest
from water_analysis import extract_values, calculate_statistics, is_valid_date


def test_extract_correct_column():
    """Select conductivity instead of adjacent measurements."""
    rows = [["1/1/20 0:00", "10", "2", "0.3"],
            ["1/2/20 0:00", "11", "4", "0.5"]]
    assert extract_values(rows, 3) == [0.3, 0.5]


def test_missing_and_invalid():
    """Skip blanks, text, nonfinite numbers, error codes, and short rows."""
    rows = [["1/1/20 0:00", text] for text in
            ["", " ", "missing", "nan", "inf", "-1310.72", "-131.072", "-1", "0", "10.5"]]
    rows.append([])
    assert extract_values(rows, 1) == [0.0, 10.5]


def test_bad_period_filter():
    """Exclude unreliable sensor dates but retain battery readings."""
    rows = [["1/1/19 0:00", "10", "2"],
            ["9/10/19 0:00", "11", "3"],
            ["1/1/20 0:00", "12", "4"]]
    assert extract_values(rows, 2) == [4.0]
    assert extract_values(rows, 1) == [10.0, 11.0, 12.0]


@pytest.mark.parametrize("date", ["11/16/18 0:00", "7/25/19 23:00",
                                  "9/3/19 0:00", "9/16/19 23:00", "bad"])
def test_invalid_dates(date):
    """Exclude documented endpoints and malformed dates."""
    assert not is_valid_date(date)


@pytest.mark.parametrize("date", ["11/15/18 23:00", "7/26/19 0:00",
                                  "9/2/19 23:00", "9/17/19 0:00"])
def test_valid_dates(date):
    """Retain dates immediately outside the excluded periods."""
    assert is_valid_date(date)


def test_negative_temperature():
    """Retain real negative temperatures while rejecting upload codes."""
    rows = [["1/1/20 0:00"] + [""] * 6 + [value]
            for value in ["-2", "0", "-1310.72"]]
    assert extract_values(rows, 7) == [-2.0, 0.0]


def test_non_numeric_column():
    """Reject date and notes columns."""
    for column in [0, 8]:
        with pytest.raises(ValueError):
            extract_values([], column)


def test_statistics_known_population():
    """Verify a known population with mean five and deviation two."""
    result = calculate_statistics([2, 4, 4, 4, 5, 5, 7, 9])
    assert result == {"count": 8, "mean": 5, "minimum": 2,
                      "maximum": 9, "standard_deviation": 2}


def test_statistics_fractional():
    """Check mixed signs and fractional values."""
    result = calculate_statistics([-1.5, 0, 1.5])
    assert result["count"] == 3
    assert result["mean"] == 0
    assert result["minimum"] == -1.5
    assert result["maximum"] == 1.5
    assert result["standard_deviation"] == pytest.approx(1.22474487139)


@pytest.mark.parametrize("values", [[3.5], [3.5, 3.5, 3.5]])
def test_constant_statistics(values):
    """Single and repeated constant readings have zero deviation."""
    result = calculate_statistics(values)
    assert result["mean"] == 3.5
    assert result["standard_deviation"] == 0


def test_empty_statistics():
    """Empty data produces a clear error rather than division by zero."""
    assert extract_values([], 1) == []
    with pytest.raises(ValueError):
        calculate_statistics([])
