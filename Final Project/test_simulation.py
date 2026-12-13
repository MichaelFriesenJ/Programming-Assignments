"""Focused tests for robot-arm geometry, dynamics, events, and stopping."""

import math

import numpy as np
import pytest

from simulation import (
    calculate_endpoint,
    calculate_torques,
    create_arrival_tracker,
    create_settle_tracker,
    forward_kinematics,
    run_simulation,
    step_state,
    update_arrivals,
    update_settling,
    validate_parameters,
)


@pytest.fixture
def parameters():
    """Return small valid settings that make event rules easy to inspect."""
    return {
        "lengths_m": [0.8, 0.6, 0.4],
        "inertias_kg_m2": [0.30, 0.18, 0.08],
        "stiffnesses_Nm_per_rad": [2.0, 3.0, 4.0],
        "damping_Nm_s_per_rad": [0.5, 0.25, 0.1],
        "initial_angles_rad": [0.0, 0.0, 0.0],
        "initial_angular_velocities_rad_per_s": [0.0, 0.0, 0.0],
        "target_angles_rad": [0.0, 0.0, 0.0],
        "time_step_s": 0.01,
        "total_time_s": 2.0,
        "coupling_Nm_per_rad": 0.2,
        "angle_threshold_rad": 0.01,
        "angular_speed_threshold_rad_per_s": 0.02,
        "endpoint_threshold_m": 0.01,
        "arrival_duration_s": 0.25,
        "settle_duration_s": 0.75,
    }


def test_straight_arm_geometry_and_fixed_link_lengths():
    """Straight links end at their summed length and preserve each length."""
    lengths = [0.8, 0.6, 0.4]
    points = forward_kinematics([0.0, 0.0, 0.0], lengths)
    assert points[0] == (0.0, 0.0)
    assert points[-1] == pytest.approx((1.8, 0.0))
    for index, length in enumerate(lengths):
        x_change = points[index + 1][0] - points[index][0]
        y_change = points[index + 1][1] - points[index][1]
        assert math.hypot(x_change, y_change) == pytest.approx(length)


def test_bent_arm_uses_cumulative_relative_angles():
    """q=[90,-90,90] degrees gives absolute link angles [90,0,90]."""
    angles = [math.pi / 2, -math.pi / 2, math.pi / 2]
    lengths = [0.8, 0.6, 0.4]
    points = forward_kinematics(angles, lengths)
    assert points[1] == pytest.approx((0.0, 0.8), abs=1e-12)
    assert points[2] == pytest.approx((0.6, 0.8), abs=1e-12)
    assert points[3] == pytest.approx((0.6, 1.2), abs=1e-12)
    assert calculate_endpoint(angles, lengths) == points[-1]
    for index, length in enumerate(lengths):
        x_change = points[index + 1][0] - points[index][0]
        y_change = points[index + 1][1] - points[index][1]
        assert math.hypot(x_change, y_change) == pytest.approx(length)


def test_equilibrium_has_zero_torque(parameters):
    """Matching stationary angles create no restoring or damping torque."""
    assert calculate_torques([0.2, -0.1, 0.3], [0, 0, 0],
                             [0.2, -0.1, 0.3], parameters) == pytest.approx(
                                 [0.0, 0.0, 0.0]
                             )


def test_damping_torque_opposes_positive_velocity(parameters):
    """With zero position error, viscous torque opposes every positive speed."""
    torques = calculate_torques(
        [0, 0, 0], [1, 1, 1], [0, 0, 0], parameters
    )
    assert torques == pytest.approx([-0.5, -0.25, -0.1])


def test_hand_calculated_neighbor_coupled_torques_and_one_step(parameters):
    """Known errors produce independently hand-calculated torques and states."""
    angles = [0.1, -0.2, 0.3]
    velocities = [0.4, -0.5, 0.2]
    torques = calculate_torques(angles, velocities, [0, 0, 0], parameters)
    assert torques == pytest.approx([-0.46, 0.885, -1.32])

    new_angles, new_velocities = step_state(
        angles, velocities, [0, 0, 0], 0.01, parameters
    )
    # alpha=tau/J; update velocity first, then angle using new velocity.
    assert new_velocities == pytest.approx(
        [0.38466666666666666, -0.4508333333333333, 0.035]
    )
    assert new_angles == pytest.approx(
        [0.10384666666666666, -0.20450833333333333, 0.30035]
    )


@pytest.mark.parametrize("key,value", [
    ("lengths_m", [0.8, 0.6]),
    ("lengths_m", [0.8, 0.6, float("nan")]),
    ("inertias_kg_m2", [0.3, 0.18, 0]),
    ("stiffnesses_Nm_per_rad", [3, -1, 1]),
    ("damping_Nm_s_per_rad", [2, -0.1, 0.6]),
    ("time_step_s", 0),
    ("total_time_s", float("inf")),
    ("coupling_Nm_per_rad", -0.1),
    ("angle_threshold_rad", 0),
])
def test_invalid_parameters_are_rejected(parameters, key, value):
    """Invalid vector sizes, signs, or non-finite numbers are not accepted."""
    parameters[key] = value
    with pytest.raises(ValueError):
        validate_parameters(parameters)


def test_unknown_parameter_is_rejected(parameters):
    """A misspelled setting cannot silently be ignored."""
    parameters["time_stpe_s"] = 0.01
    with pytest.raises(ValueError, match="Unknown parameters"):
        validate_parameters(parameters)


def test_zero_coupling_is_valid(parameters):
    """Controller coordination may be disabled with a nonnegative gain."""
    parameters["coupling_Nm_per_rad"] = 0.0
    assert validate_parameters(parameters)


def test_arrival_threshold_equality_and_dwell(parameters):
    """Angle and speed equality are inside; confirmation waits for dwell."""
    tracker = create_arrival_tracker()
    target = [0.0, 0.5, -0.5]
    angle = [0.01, 0.0, 0.0]
    speed = [0.02, 0.0, 0.0]
    assert update_arrivals(0.0, angle, speed, target, parameters, tracker) == 0
    assert update_arrivals(0.24, angle, speed, target, parameters, tracker) == 0
    assert update_arrivals(0.25, angle, speed, target, parameters, tracker) == 1
    assert tracker["confirmation_times_s"][0] == pytest.approx(0.25)


def test_arrival_timer_resets_when_either_condition_fails(parameters):
    """A brief out-of-band sample restarts, rather than pauses, the timer."""
    tracker = create_arrival_tracker()
    target = [0.0, 0.5, -0.5]
    inside_angles = [0.0, 0.0, 0.0]
    inside_speeds = [0.0, 0.0, 0.0]
    update_arrivals(0.0, inside_angles, inside_speeds, target, parameters, tracker)
    update_arrivals(0.2, inside_angles, inside_speeds, target, parameters, tracker)
    update_arrivals(
        0.21, inside_angles, [0.021, 0.0, 0.0], target, parameters, tracker
    )
    update_arrivals(0.4, inside_angles, inside_speeds, target, parameters, tracker)
    assert tracker["counted"][0] is False
    assert update_arrivals(
        0.65, inside_angles, inside_speeds, target, parameters, tracker
    ) == 1


def test_arrival_counts_once_and_all_three_can_arrive(parameters):
    """Three joints can each count, but a counted joint never counts twice."""
    tracker = create_arrival_tracker()
    target = [0.0, 0.0, 0.0]
    inside = [0.0, 0.0, 0.0]
    update_arrivals(0.0, inside, inside, target, parameters, tracker)
    assert update_arrivals(
        0.25, inside, inside, target, parameters, tracker
    ) == 3
    update_arrivals(0.26, [0.2, 0.2, 0.2], inside, target, parameters, tracker)
    assert update_arrivals(
        0.51, inside, inside, target, parameters, tracker
    ) == 3
    assert tracker["counted"] == [True, True, True]


def test_initially_in_bounds_joint_counts_only_after_dwell(parameters):
    """Time zero begins the clock; it does not skip the dwell requirement."""
    tracker = create_arrival_tracker()
    state = [0.0, 0.0, 0.0]
    assert update_arrivals(
        0, state, state, state, parameters, tracker
    ) == 0
    assert update_arrivals(
        0.25, state, state, state, parameters, tracker
    ) == 3


def test_settling_needs_dwell_and_accepts_threshold_equality(parameters):
    """All joint and endpoint boundaries are inclusive for the settle rule."""
    parameters["angle_threshold_rad"] = 0.1
    parameters["angular_speed_threshold_rad_per_s"] = 0.02
    parameters["endpoint_threshold_m"] = 0.2
    tracker = create_settle_tracker()
    angles = [0.1, 0.0, 0.0]
    speeds = [0.02, 0.0, 0.0]
    targets = [0.0, 0.0, 0.0]
    assert not update_settling(0, angles, speeds, targets, parameters, tracker)
    assert not update_settling(
        0.74, angles, speeds, targets, parameters, tracker
    )
    assert update_settling(
        0.75, angles, speeds, targets, parameters, tracker
    )


def test_settle_timer_resets_after_one_joint_leaves_bounds(parameters):
    """One failed joint breaks the uninterrupted whole-arm interval."""
    tracker = create_settle_tracker()
    state = [0.0, 0.0, 0.0]
    update_settling(0.0, state, state, state, parameters, tracker)
    update_settling(0.5, state, state, state, parameters, tracker)
    update_settling(
        0.6, [0, 0, 0], [0, 0, 0.03], state, parameters, tracker
    )
    assert not update_settling(
        1.0, state, state, state, parameters, tracker
    )
    assert update_settling(
        1.75, state, state, state, parameters, tracker
    )


def test_endpoint_threshold_can_prevent_settlement(parameters):
    """Good joint bands alone do not override an endpoint-distance failure."""
    parameters["angle_threshold_rad"] = 0.1
    parameters["endpoint_threshold_m"] = 0.001
    tracker = create_settle_tracker()
    current = [0.05, 0.0, 0.0]
    zero = [0.0, 0.0, 0.0]
    assert not update_settling(
        0.0, current, zero, zero, parameters, tracker
    )
    assert tracker["in_bounds_since_s"] is None


def test_complete_simulation_uses_partial_final_step_and_keeps_initial_row(parameters):
    """The loop includes time zero, finite terminal data, and an exact limit."""
    parameters["total_time_s"] = 0.025
    parameters["time_step_s"] = 0.01
    parameters["target_angles_rad"] = [0.5, -0.2, 0.1]
    result = run_simulation(parameters)
    data = result["history"]
    assert data[0, 0] == 0.0
    assert data[-1, 0] == pytest.approx(0.025)
    assert result["metrics"]["stop_reason"] == "maximum_time_reached"
    assert np.all(np.isfinite(data))
    assert np.all(np.diff(data[:, 0]) > 0)
    assert len(result["columns"]) == data.shape[1]


def test_settled_wins_if_confirmed_at_the_time_limit(parameters):
    """A dwell confirmation on the final sample has the settled stop reason."""
    parameters["initial_angles_rad"] = [0.0, 0.0, 0.0]
    parameters["target_angles_rad"] = [0.0, 0.0, 0.0]
    parameters["initial_angular_velocities_rad_per_s"] = [0.0, 0.0, 0.0]
    parameters["total_time_s"] = 0.75
    parameters["time_step_s"] = 0.25
    parameters["settle_duration_s"] = 0.75
    parameters["arrival_duration_s"] = 0.25
    result = run_simulation(parameters)
    assert result["metrics"]["stop_reason"] == "settled"
    assert result["metrics"]["threshold_time_s"] == pytest.approx(0.75)
    assert result["metrics"]["arrival_count"] == 3

