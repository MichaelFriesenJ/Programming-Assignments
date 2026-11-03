"""Verify calculations, stress boundaries, and load-test loop behavior.

Programmer: Michael Friesen
Course: ENSC 201, Fall 2026
Programming Assignment #5
Version: 1.0
Date: 2026-10-27
Sources: PA5 assignment specifications; OpenAI ChatGPT assisted with
test design and verification.
"""

import pytest

from load_test import calculate_stress, classify_stress, run_load_test


def test_calculate_stress_common():
    """Check stress for an ordinary force and area."""
    assert calculate_stress(100, 10) == pytest.approx(10.0)


def test_calculate_stress_zero_force():
    """Check the permitted zero-force boundary."""
    assert calculate_stress(0, 10) == pytest.approx(0.0)


def test_calculate_stress_decimal_result():
    """Check fractional inputs and a noninteger result."""
    assert calculate_stress(10.5, 4.0) == pytest.approx(2.625)


def test_classify_stress_safe():
    """Check zero stress and a value just below the warning threshold."""
    assert classify_stress(0, 100) == "SAFE"
    assert classify_stress(79.9, 100) == "SAFE"


def test_classify_stress_warning_threshold():
    """Verify that exactly 80 percent is WARNING, not SAFE."""
    assert classify_stress(80, 100) == "WARNING"


def test_classify_stress_warning_interior():
    """Check a stress strictly inside the warning interval."""
    assert classify_stress(90, 100) == "WARNING"


def test_classify_stress_at_limit():
    """Verify that exactly 100 percent is still WARNING."""
    assert classify_stress(100, 100) == "WARNING"


def test_classify_stress_failure():
    """Check a value just beyond the allowable stress."""
    assert classify_stress(100.1, 100) == "FAILURE"


def test_run_load_test_no_failure(capsys):
    """Check successful completion and display of every requested cycle."""
    assert run_load_test(50, 25, 3, 10, 25) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "Cycle 1: Stress = 5.0 - SAFE",
        "Cycle 2: Stress = 7.5 - SAFE",
        "Cycle 3: Stress = 10.0 - SAFE",
    ]


def test_run_load_test_first_cycle_failure(capsys):
    """Ensure failure on cycle one prevents all later output."""
    assert run_load_test(300, 100, 5, 10, 25) == 1
    assert capsys.readouterr().out.splitlines() == [
        "Cycle 1: Stress = 30.0 - FAILURE"
    ]


def test_run_load_test_later_failure(capsys):
    """Verify increasing force and early termination on the third cycle."""
    assert run_load_test(100, 100, 5, 10, 25) == 3
    assert capsys.readouterr().out.splitlines() == [
        "Cycle 1: Stress = 10.0 - SAFE",
        "Cycle 2: Stress = 20.0 - WARNING",
        "Cycle 3: Stress = 30.0 - FAILURE",
    ]


def test_run_load_test_single_cycle_at_limit(capsys):
    """Check the one-cycle edge case with stress exactly at the limit."""
    assert run_load_test(250, 100, 1, 10, 25) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Cycle 1: Stress = 25.0 - WARNING"
    ]


def test_run_load_test_final_cycle_failure(capsys):
    """Ensure failure on the last requested cycle is still reported."""
    assert run_load_test(100, 100, 3, 10, 25) == 3
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert lines[-1] == "Cycle 3: Stress = 30.0 - FAILURE"
