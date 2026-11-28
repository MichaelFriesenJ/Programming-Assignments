"""Verify PA7 numerical helpers and simulation boundary behavior.

Programmer: Michael Friesen
Course: ENSC 201, Fall 2026; Programming Assignment #7
Version: 1.0; Date: 2026-11-26
Sources: PA7 model and bouncing-ball example; OpenAI ChatGPT assisted
with test design and verification.
"""

import math
import pytest
from pendulum import (step_pendulum, crossed_equilibrium, count_swings,
                      stop_condition_met, simulate_pendulum)


@pytest.mark.parametrize("angle,velocity,expected_angle,expected_velocity", [
    (0.1, 0, 0.09021632516861084, -0.0978367483138916),
    (-0.1, 0, -0.09021632516861084, 0.0978367483138916),
    (0, 2, 0.18, 1.8),
    (math.pi / 6, 1, math.pi / 6 + 0.041, 0.41),
    (0, 0, 0, 0),
])
def test_step_pendulum(angle, velocity, expected_angle, expected_velocity):
    """Check independent values, both angle signs, damping, and rest."""
    new_angle, new_velocity = step_pendulum(angle, velocity, 0.1, 9.8, 1, 0.9)
    assert new_angle == pytest.approx(expected_angle)
    assert new_velocity == pytest.approx(expected_velocity)


def test_length_and_no_damping():
    """A two-meter pendulum at pi/2 has acceleration -5 for gravity 10."""
    angle, velocity = step_pendulum(math.pi / 2, 1, 0.2, 10, 2, 1)
    assert velocity == pytest.approx(0)
    assert angle == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("previous,current,expected", [
    (1, -1, True), (-1, 1, True), (1, 2, False),
    (-1, -2, False), (0, 1, False), (1, 0, False), (0, 0, False)
])
def test_crossings(previous, current, expected):
    """Apply the strict sign-change rule including zero endpoints."""
    assert crossed_equilibrium(previous, current) is expected


@pytest.mark.parametrize("crossed,speed,expected", [
    (True, 0.01, True), (True, -0.01, True), (True, 0.02, True),
    (True, -0.02, True), (True, 0.0201, False),
    (False, 0, False), (False, 0.01, False)
])
def test_threshold(crossed, speed, expected):
    """Check magnitude, equality, and rejection of turning-point stops."""
    assert stop_condition_met(crossed, speed, 0.02) is expected


@pytest.mark.parametrize("crossings,swings", [(0, 0), (1, 0), (2, 1), (3, 1), (8, 4)])
def test_swings(crossings, swings):
    """Count only full pairs of equilibrium crossings."""
    assert count_swings(crossings) == swings


@pytest.fixture
def parameters():
    """Return a fresh controlled simulation configuration."""
    return dict(length=1, initial_angle_degrees=30, gravity=9.8,
                time_step=0.05, maximum_time=2,
                minimum_angular_velocity=0, friction_coefficient=0.99,
                initial_angular_velocity=0)


def test_time_limit(parameters):
    """Retain the initial state and stop exactly at a partial final step."""
    parameters['maximum_time'] = 0.12
    result = simulate_pendulum(parameters)
    assert result['times'] == pytest.approx([0, 0.05, 0.1, 0.12])
    assert result['angles'][0] == pytest.approx(math.pi / 6)
    assert result['velocities'][0] == 0
    assert result['time_to_threshold'] is None


def test_first_qualifying_crossing(parameters):
    """A large threshold stops at the first crossing, not at initial rest."""
    parameters['minimum_angular_velocity'] = 100
    result = simulate_pendulum(parameters)
    assert result['time_to_threshold'] > 0.05
    assert result['angles'][-2] * result['angles'][-1] < 0
    assert result['crossings'] == 1
    assert result['swings'] == 0
    assert result['times'][-1] == result['time_to_threshold']


def test_complete_swing(parameters):
    """A two-second run completes two crossings and one full swing."""
    result = simulate_pendulum(parameters)
    assert result['crossings'] == 2
    assert result['swings'] == 1
    assert result['time_to_threshold'] is None
