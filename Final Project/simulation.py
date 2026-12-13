"""Three-joint arm physics, drawings, report tools, and simple controls.

Model and units
---------------
The state has three relative joint angles q_i (rad) and three angular
velocities w_i (rad/s). Each joint follows a fixed target r_i (rad). Define
the target error as e_i = q_i - r_i. The controller applies spring torque,
viscous damping, and a small neighboring-error term:

    tau_1 = -k_1*e_1 - b_1*w_1 - k_c*(e_1-e_2)
    tau_2 = -k_2*e_2 - b_2*w_2 - k_c*(2*e_2-e_1-e_3)
    tau_3 = -k_3*e_3 - b_3*w_3 - k_c*(e_3-e_2)
    alpha_i = tau_i / J_i

Torque uses N*m, stiffness and coupling use N*m/rad, damping uses
N*m*s/rad, effective inertia uses kg*m^2, and angular acceleration uses
rad/s^2. Link lengths use m; time_step_s, total_time_s, and both dwell times
use s; angle thresholds use rad, speed thresholds use rad/s, and the endpoint
threshold uses m. The model updates all velocities first, then all angles:

    w_i,new = w_i + alpha_i*dt
    q_i,new = q_i + w_i,new*dt

The simulation shortens its last time step when needed to stop at
total_time_s. It counts a joint arrival after its angle and speed errors stay
within their thresholds for arrival_duration_s. It stops earlier than the
time limit only after every joint and the endpoint stay within their stop
thresholds for settle_duration_s.

Forward kinematics adds the relative angles to find each link's absolute
direction, then sums link vectors L_i*(cos(phi_i), sin(phi_i)) in metres.
This is a simplified planar model with ideal gravity compensation and
constant independent effective inertias. It omits changing mass matrices,
Coriolis effects, collisions, hard stops, backlash, and torque saturation.
The neighboring-error term is controller coordination, not full rigid-body
coupling. Numerical time stepping is approximate.
"""

import csv
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider


JOINT_COUNT = 3
VECTOR_KEYS = (
    "lengths_m",
    "inertias_kg_m2",
    "stiffnesses_Nm_per_rad",
    "damping_Nm_s_per_rad",
    "initial_angles_rad",
    "initial_angular_velocities_rad_per_s",
    "target_angles_rad",
)
POSITIVE_VECTOR_KEYS = (
    "lengths_m",
    "inertias_kg_m2",
    "stiffnesses_Nm_per_rad",
)
NONNEGATIVE_VECTOR_KEYS = ("damping_Nm_s_per_rad",)
POSITIVE_SCALAR_KEYS = (
    "time_step_s",
    "total_time_s",
    "angle_threshold_rad",
    "angular_speed_threshold_rad_per_s",
    "endpoint_threshold_m",
    "arrival_duration_s",
    "settle_duration_s",
)
NONNEGATIVE_SCALAR_KEYS = ("coupling_Nm_per_rad",)
REQUIRED_KEYS = set(VECTOR_KEYS + POSITIVE_SCALAR_KEYS + NONNEGATIVE_SCALAR_KEYS)
HISTORY_COLUMNS = (
    "time_s",
    "q1_rad",
    "q2_rad",
    "q3_rad",
    "w1_rad_per_s",
    "w2_rad_per_s",
    "w3_rad_per_s",
    "endpoint_x_m",
    "endpoint_y_m",
    "endpoint_error_m",
    "arrival_count",
)
COLORS = ("#167D8D", "#D47B35", "#76446D")


# Read the simple settings file before doing any physics.
def read_parameters(filename):
    """Read and validate a documented key=value parameter file.

    Vector settings are comma-separated numbers; scalar settings contain one
    number. Lines beginning with # are comments. The reader parses numbers;
    it doesn't run file contents as Python code.
    """
    parameters = {}
    with open(filename, encoding="utf-8-sig") as source:
        for line_number, original_line in enumerate(source, start=1):
            line = original_line.split("#", maxsplit=1)[0].strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"Line {line_number} must contain '='.")
            key, text = line.split("=", maxsplit=1)
            key = key.strip()
            if key in parameters:
                raise ValueError(f"Duplicate parameter on line {line_number}: {key}")
            pieces = [piece.strip() for piece in text.split(",")]
            if not all(pieces):
                raise ValueError(f"Empty value on line {line_number}: {key}")
            try:
                numbers = [float(piece) for piece in pieces]
            except ValueError as error:
                raise ValueError(
                    f"Parameter {key!r} on line {line_number} must be numeric."
                ) from error
            parameters[key] = numbers if key in VECTOR_KEYS else numbers[0]
            if key not in VECTOR_KEYS and len(numbers) != 1:
                raise ValueError(f"Parameter {key!r} must contain one number.")
    validate_parameters(parameters)
    return parameters


def validate_parameters(parameters):
    """Check parameter names, finite values, and physical sign limits.

    Lengths use metres, inertia kg*m^2, stiffness and coupling N*m/rad,
    damping N*m*s/rad, angles radians, and time seconds.
    """
    missing = REQUIRED_KEYS.difference(parameters)
    extra = set(parameters).difference(REQUIRED_KEYS)
    if missing:
        raise ValueError("Missing parameters: " + ", ".join(sorted(missing)))
    if extra:
        raise ValueError("Unknown parameters: " + ", ".join(sorted(extra)))

    for key in VECTOR_KEYS:
        values = parameters[key]
        if not isinstance(values, (list, tuple, np.ndarray)):
            raise ValueError(f"{key} must contain three comma-separated values.")
        if len(values) != JOINT_COUNT:
            raise ValueError(f"{key} must contain exactly three values.")
        for value in values:
            if not math.isfinite(float(value)):
                raise ValueError(f"{key} values must all be finite.")
    for key in POSITIVE_SCALAR_KEYS + NONNEGATIVE_SCALAR_KEYS:
        if not math.isfinite(float(parameters[key])):
            raise ValueError(f"{key} must be finite.")

    for key in POSITIVE_VECTOR_KEYS:
        if any(float(value) <= 0 for value in parameters[key]):
            raise ValueError(f"{key} values must be positive.")
    for key in NONNEGATIVE_VECTOR_KEYS:
        if any(float(value) < 0 for value in parameters[key]):
            raise ValueError(f"{key} values cannot be negative.")
    for key in POSITIVE_SCALAR_KEYS:
        if float(parameters[key]) <= 0:
            raise ValueError(f"{key} must be positive.")
    for key in NONNEGATIVE_SCALAR_KEYS:
        if float(parameters[key]) < 0:
            raise ValueError(f"{key} cannot be negative.")
    return True


def forward_kinematics(relative_angles_rad, lengths_m):
    """Return all four joint/base points, from (0, 0) to the endpoint.

    Args:
        relative_angles_rad: Three relative joint angles q1, q2, q3 in radians.
        lengths_m: Three link lengths in metres.

    Returns:
        A list of four (x, y) tuples in metres. Assumes rigid links in a
        vertical 2D plane, with x rightward and y upward.
    """
    if len(relative_angles_rad) != JOINT_COUNT or len(lengths_m) != JOINT_COUNT:
        raise ValueError("Forward kinematics requires three angles and lengths.")
    if not all(math.isfinite(float(value))
               for value in list(relative_angles_rad) + list(lengths_m)):
        raise ValueError("Angles and lengths must be finite.")

    # Start at the fixed base, then add one link at a time.
    points = [(0.0, 0.0)]
    absolute_angle = 0.0
    for joint_index in range(JOINT_COUNT):
        # Add each local turn to get that link's direction from the base.
        absolute_angle += float(relative_angles_rad[joint_index])
        previous_x, previous_y = points[-1]
        x = previous_x + float(lengths_m[joint_index]) * math.cos(absolute_angle)
        y = previous_y + float(lengths_m[joint_index]) * math.sin(absolute_angle)
        points.append((x, y))
    return points


def calculate_endpoint(relative_angles_rad, lengths_m):
    """Return the end-effector (x, y) location in metres.

    Args:
        relative_angles_rad: Three relative joint angles in radians.
        lengths_m: Three rigid link lengths in metres.
    """
    return forward_kinematics(relative_angles_rad, lengths_m)[-1]


def calculate_torques(angles_rad, angular_velocities_rad_per_s,
                      target_angles_rad, parameters):
    """Calculate all three motor torques in N*m from one old state.

    Angles and targets are relative radians; velocities are rad/s. The small
    neighboring-error term coordinates the controller; it is not full
    mechanical link coupling. Targets are held fixed during a step.
    """
    errors = [
        float(angles_rad[index]) - float(target_angles_rad[index])
        for index in range(JOINT_COUNT)
    ]
    # The spring term pulls toward the target; damping pushes against motion.
    damping = parameters["damping_Nm_s_per_rad"]
    stiffness = parameters["stiffnesses_Nm_per_rad"]
    coupling = float(parameters["coupling_Nm_per_rad"])
    velocity = angular_velocities_rad_per_s

    # Use one old-state snapshot so one joint's update can't affect another.
    torque_1 = (
        -stiffness[0] * errors[0]
        - damping[0] * velocity[0]
        - coupling * (errors[0] - errors[1])
    )
    torque_2 = (
        -stiffness[1] * errors[1]
        - damping[1] * velocity[1]
        - coupling * (2 * errors[1] - errors[0] - errors[2])
    )
    torque_3 = (
        -stiffness[2] * errors[2]
        - damping[2] * velocity[2]
        - coupling * (errors[2] - errors[1])
    )
    return [torque_1, torque_2, torque_3]


def calculate_accelerations(torques_Nm, parameters):
    """Convert three torques in N*m into angular accelerations in rad/s^2.

    Effective inertias come from parameters in kg*m^2; assumes constant
    independent joint inertias for this simplified actuator model.
    """
    inertias = parameters["inertias_kg_m2"]
    return [
        float(torques_Nm[index]) / float(inertias[index])
        for index in range(JOINT_COUNT)
    ]


def step_state(angles_rad, angular_velocities_rad_per_s, target_angles_rad,
               time_step_s, parameters):
    """Advance the six states once with semi-implicit Euler integration.

    The torque and acceleration use the old state. First update all velocities
    by alpha*dt, then update all angles by the new velocity*dt. The final dt may
    be shorter than the usual step. This elementary method is approximate.
    """
    # First find every push from the current pose and speed.
    torques = calculate_torques(
        angles_rad, angular_velocities_rad_per_s, target_angles_rad, parameters
    )
    accelerations = calculate_accelerations(torques, parameters)
    # Update all speeds before moving any joint to its next angle.
    new_velocities = [
        float(angular_velocities_rad_per_s[index])
        + accelerations[index] * time_step_s
        for index in range(JOINT_COUNT)
    ]
    new_angles = [
        float(angles_rad[index]) + new_velocities[index] * time_step_s
        for index in range(JOINT_COUNT)
    ]
    return new_angles, new_velocities


def create_arrival_tracker():
    """Create three empty dwell timers, confirmation flags, and event times.

    Time fields are in seconds. Call once at the beginning of each run.
    """
    return {
        "in_bounds_since_s": [None, None, None],
        "counted": [False, False, False],
        "confirmation_times_s": [None, None, None],
    }


def update_arrivals(time_s, angles_rad, angular_velocities_rad_per_s,
                    target_angles_rad, parameters, tracker):
    """Update independent joint arrival events and return count (0 to 3).

    A joint must meet both absolute angle and speed thresholds continuously
    for arrival_duration_s. Leaving either band resets its current timer;
    a previously confirmed event remains counted for the rest of the run.
    Time is seconds; angles are radians; angular velocities are rad/s.
    """
    angle_limit = float(parameters["angle_threshold_rad"])
    speed_limit = float(parameters["angular_speed_threshold_rad_per_s"])
    dwell = float(parameters["arrival_duration_s"])
    for index in range(JOINT_COUNT):
        error = abs(float(angles_rad[index]) - float(target_angles_rad[index]))
        speed = abs(float(angular_velocities_rad_per_s[index]))
        in_bounds = error <= angle_limit and speed <= speed_limit
        if not in_bounds:
            # A quick pass doesn't count. Start the full timer over.
            tracker["in_bounds_since_s"][index] = None
        else:
            if tracker["in_bounds_since_s"][index] is None:
                # Remember when this joint first entered both safe bands.
                tracker["in_bounds_since_s"][index] = time_s
            elapsed = time_s - tracker["in_bounds_since_s"][index]
            if not tracker["counted"][index] and elapsed >= dwell:
                tracker["counted"][index] = True
                tracker["confirmation_times_s"][index] = time_s
    return sum(tracker["counted"])


def create_settle_tracker():
    """Create the whole-arm dwell timer and confirmation field.

    Stored timer and confirmation values are seconds; call once per run.
    """
    return {"in_bounds_since_s": None, "confirmation_time_s": None}


def update_settling(time_s, angles_rad, angular_velocities_rad_per_s,
                    target_angles_rad, parameters, settle_tracker):
    """Return True once all state and endpoint conditions dwell long enough.

    The endpoint error uses the same forward-kinematics calculation for the
    current and target poses. Time is seconds, angles radians, velocities
    rad/s, and endpoint distance metres. Confirmation is a sampled time.
    """
    angle_limit = float(parameters["angle_threshold_rad"])
    speed_limit = float(parameters["angular_speed_threshold_rad_per_s"])
    current_endpoint = calculate_endpoint(angles_rad, parameters["lengths_m"])
    target_endpoint = calculate_endpoint(target_angles_rad, parameters["lengths_m"])
    endpoint_error = math.hypot(
        current_endpoint[0] - target_endpoint[0],
        current_endpoint[1] - target_endpoint[1],
    )
    all_joints_in_bounds = True
    for index in range(JOINT_COUNT):
        angle_ok = (
            abs(float(angles_rad[index]) - float(target_angles_rad[index]))
            <= angle_limit
        )
        speed_ok = (
            abs(float(angular_velocities_rad_per_s[index])) <= speed_limit
        )
        if not angle_ok or not speed_ok:
            all_joints_in_bounds = False
    # Small joint errors alone aren't enough; check the real endpoint too.
    whole_arm_in_bounds = (
        all_joints_in_bounds
        and endpoint_error <= float(parameters["endpoint_threshold_m"])
    )

    if not whole_arm_in_bounds:
        # One failed joint or a far-away tip restarts the full-arm clock.
        settle_tracker["in_bounds_since_s"] = None
        return False
    if settle_tracker["in_bounds_since_s"] is None:
        # Start timing only when every whole-arm check passes.
        settle_tracker["in_bounds_since_s"] = time_s
    elapsed = time_s - settle_tracker["in_bounds_since_s"]
    if (settle_tracker["confirmation_time_s"] is None
            and elapsed >= float(parameters["settle_duration_s"])):
        settle_tracker["confirmation_time_s"] = time_s
    return settle_tracker["confirmation_time_s"] is not None


def run_simulation(parameters, target_angles_rad=None, initial_angles_rad=None,
                   initial_angular_velocities_rad_per_s=None):
    """Return full trajectory and event metrics without performing file I/O.

    Optional state/target overrides are three-element radian or rad/s lists.
    The function reads but doesn't change the parameter dictionary. Physics
    assumes ideal gravity compensation and constant effective inertias; it
    omits full rigid-link dynamics and actuator saturation.

    Returns:
        A dictionary containing the unit-labeled NumPy trajectory, parameters,
        target angles, arrival confirmations, stop reason, and other metrics.
    """
    validate_parameters(parameters)
    target = list(target_angles_rad if target_angles_rad is not None
                  else parameters["target_angles_rad"])
    angles = list(initial_angles_rad if initial_angles_rad is not None
                  else parameters["initial_angles_rad"])
    velocities = list(
        initial_angular_velocities_rad_per_s
        if initial_angular_velocities_rad_per_s is not None
        else parameters["initial_angular_velocities_rad_per_s"]
    )
    for name, values in (
        ("target_angles_rad", target),
        ("initial_angles_rad", angles),
        ("initial_angular_velocities_rad_per_s", velocities),
    ):
        if len(values) != JOINT_COUNT or not all(
                math.isfinite(float(value)) for value in values):
            raise ValueError(f"{name} must contain three finite numbers.")

    # Calculate the target tip once; every later tip can use this same point.
    target_endpoint = calculate_endpoint(target, parameters["lengths_m"])
    arrival_tracker = create_arrival_tracker()
    settle_tracker = create_settle_tracker()
    time_s = 0.0
    # Check the starting pose too. It can start a dwell, but can't skip it.
    arrival_count = update_arrivals(
        time_s, angles, velocities, target, parameters, arrival_tracker
    )
    update_settling(
        time_s, angles, velocities, target, parameters, settle_tracker
    )

    def make_row(sample_time, state_angles, state_velocities, count):
        """Store one complete state and the matching endpoint measurements."""
        endpoint = calculate_endpoint(state_angles, parameters["lengths_m"])
        endpoint_error = math.hypot(
            endpoint[0] - target_endpoint[0],
            endpoint[1] - target_endpoint[1],
        )
        return [
            sample_time,
            *state_angles,
            *state_velocities,
            endpoint[0],
            endpoint[1],
            endpoint_error,
            count,
        ]

    history = [make_row(time_s, angles, velocities, arrival_count)]
    stop_reason = None
    total_time = float(parameters["total_time_s"])
    time_step = float(parameters["time_step_s"])
    maximum_steps = math.ceil(total_time / time_step)
    for step_number in range(1, maximum_steps + 1):
        # Multiplication avoids a drifting clock. The final step may be shorter.
        next_time = min(step_number * time_step, total_time)
        actual_time_step = next_time - time_s
        angles, velocities = step_state(
            angles, velocities, target, actual_time_step, parameters
        )
        time_s = next_time
        arrival_count = update_arrivals(
            time_s, angles, velocities, target, parameters, arrival_tracker
        )
        settled = update_settling(
            time_s, angles, velocities, target, parameters, settle_tracker
        )
        # Record events only after this step has confirmed them.
        history.append(make_row(time_s, angles, velocities, arrival_count))

        # Settlement wins a tie with the maximum-time boundary.
        if settled:
            stop_reason = "settled"
            break
        if time_s >= total_time:
            stop_reason = "maximum_time_reached"
            break

    data = np.asarray(history, dtype=float)
    maximum_endpoint_error = float(np.max(data[:, 9]))
    metrics = {
        "threshold_time_s": settle_tracker["confirmation_time_s"],
        "arrival_count": sum(arrival_tracker["counted"]),
        "arrival_confirmation_times_s": list(
            arrival_tracker["confirmation_times_s"]
        ),
        "final_time_s": float(data[-1, 0]),
        "stop_reason": stop_reason,
        "maximum_endpoint_error_m": maximum_endpoint_error,
        "target_endpoint_m": target_endpoint,
    }
    return {
        "columns": HISTORY_COLUMNS,
        "history": data,
        "metrics": metrics,
        "target_angles_rad": target,
    }


def write_summary(filename, parameters, results):
    """Write parameter values with units and run metrics to a text file.

    Args:
        filename: Destination text path.
        parameters: Validated settings in SI units or radians.
        results: Dictionary returned by run_simulation.
    """
    metrics = results["metrics"]
    threshold_time = metrics["threshold_time_s"]
    threshold_text = (
        "not reached" if threshold_time is None else f"{threshold_time:.6f} s"
    )
    with open(filename, "w", encoding="utf-8") as output:
        output.write("Three-Joint Robot Arm Simulation Summary\n")
        output.write("ENSC 201 Final Project | Michael Friesen | December 13, 2026\n\n")
        output.write("Parameters and units:\n")
        for key in VECTOR_KEYS:
            unit = {
                "lengths_m": "m",
                "inertias_kg_m2": "kg*m^2",
                "stiffnesses_Nm_per_rad": "N*m/rad",
                "damping_Nm_s_per_rad": "N*m*s/rad",
                "initial_angles_rad": "rad",
                "initial_angular_velocities_rad_per_s": "rad/s",
                "target_angles_rad": "rad",
            }[key]
            output.write(f"  {key} ({unit}): {parameters[key]}\n")
        for key in POSITIVE_SCALAR_KEYS + NONNEGATIVE_SCALAR_KEYS:
            unit = {
                "time_step_s": "s",
                "total_time_s": "s",
                "coupling_Nm_per_rad": "N*m/rad",
                "angle_threshold_rad": "rad",
                "angular_speed_threshold_rad_per_s": "rad/s",
                "endpoint_threshold_m": "m",
                "arrival_duration_s": "s",
                "settle_duration_s": "s",
            }[key]
            output.write(f"  {key} ({unit}): {parameters[key]}\n")
        output.write("\nResults:\n")
        output.write(f"  Whole-arm threshold time: {threshold_text}\n")
        output.write(f"  Arrival count: {metrics['arrival_count']} / 3\n")
        for index, event_time in enumerate(
                metrics["arrival_confirmation_times_s"], start=1):
            text = "not reached" if event_time is None else f"{event_time:.6f} s"
            output.write(f"  Joint {index} arrival confirmation: {text}\n")
        output.write(f"  Final simulation time: {metrics['final_time_s']:.6f} s\n")
        output.write(f"  Stop reason: {metrics['stop_reason']}\n")
        output.write(
            "  Maximum endpoint error: "
            f"{metrics['maximum_endpoint_error_m']:.6f} m\n"
        )
        output.write(
            "  Endpoint target (x, y): "
            f"({metrics['target_endpoint_m'][0]:.6f}, "
            f"{metrics['target_endpoint_m'][1]:.6f}) m\n"
        )


def write_trajectory(filename, results):
    """Save every accepted time/state sample with unit-bearing CSV headers."""
    with open(filename, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(results["columns"])
        for row in results["history"]:
            writer.writerow([f"{value:.12g}" for value in row])


def plot_scenario(results, scenario_name="Scenario"):
    """Return the report's angle, velocity, and joint-1 phase-space figure.

    Args:
        results: run_simulation output with times in seconds and states in
            radians and rad/s.
        scenario_name: Short label used in the figure title.

    Returns:
        A Matplotlib Figure with the three required report panels.
    """
    data = results["history"]
    times = data[:, 0]
    angles = data[:, 1:4]
    velocities = data[:, 4:7]
    targets_degrees = np.degrees(results["target_angles_rad"])
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    fig.suptitle(f"{scenario_name}: three-joint motion", fontsize=16,
                 fontweight="bold")
    for index in range(JOINT_COUNT):
        axes[0].plot(
            times, np.degrees(angles[:, index]), color=COLORS[index],
            label=f"Joint {index + 1}", linewidth=1.5
        )
        axes[0].axhline(
            targets_degrees[index], color=COLORS[index], linestyle="--",
            linewidth=0.9, alpha=0.65,
            label=f"Joint {index + 1} target"
        )
        axes[1].plot(
            times, velocities[:, index], color=COLORS[index],
            label=f"Joint {index + 1}", linewidth=1.4
        )
    axes[0].scatter(
        [times[0]] * JOINT_COUNT, np.degrees(angles[0]),
        color=COLORS, marker="o", zorder=3
    )
    axes[0].scatter(
        [times[-1]] * JOINT_COUNT, np.degrees(angles[-1]),
        color=COLORS, marker="X", zorder=3
    )
    axes[0].set(title="A. Relative joint angles", xlabel="Time (s)",
                ylabel="Angle (degrees)")
    axes[1].scatter(
        [times[0]] * JOINT_COUNT, velocities[0],
        color=COLORS, marker="o", zorder=3
    )
    axes[1].scatter(
        [times[-1]] * JOINT_COUNT, velocities[-1],
        color=COLORS, marker="X", zorder=3
    )
    axes[1].set(title="B. Angular velocities", xlabel="Time (s)",
                ylabel="Angular velocity (rad/s)")
    axes[2].plot(
        angles[:, 0], velocities[:, 0], color=COLORS[0],
        linewidth=1.3, label="Joint 1 path"
    )
    axes[2].scatter(
        angles[0, 0], velocities[0, 0], color="#76446D", marker="o",
        s=55, zorder=3, label="Initial state"
    )
    axes[2].scatter(
        angles[-1, 0], velocities[-1, 0], color="#B53649", marker="X",
        s=70, zorder=3, label="Final state"
    )
    axes[2].set(
        title="C. Joint 1 phase portrait: speed versus position",
        xlabel="Joint 1 angle (rad)", ylabel="Joint 1 angular velocity (rad/s)"
    )
    axes[0].legend(fontsize=8, ncol=3, loc="upper right")
    axes[1].legend(fontsize=8, ncol=3, loc="upper right")
    axes[2].legend(fontsize=8, loc="upper right")
    for axis in axes:
        axis.grid(True, alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def make_report_animation(parameters, results, scenario_name="Scenario",
                          maximum_frames=180):
    """Return a FuncAnimation and figure using stored simulation samples.

    The animation does not re-simulate or interpolate between physics states.
    It displays a downsampled subset of the stored trajectory; all physics
    samples and reported metrics remain unchanged.
    """
    data = results["history"]
    # Keep the saved notebook light; every physics sample stays in data.
    if len(data) <= maximum_frames:
        frame_indices = np.arange(len(data))
    else:
        frame_indices = np.linspace(
            0, len(data) - 1, maximum_frames, dtype=int
        )
    lengths = parameters["lengths_m"]
    target_points = forward_kinematics(
        results["target_angles_rad"], lengths
    )
    total_length = sum(lengths)
    fig, (arm_axis, history_axis) = plt.subplots(
        1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.suptitle(f"{scenario_name}: stored physical trajectory", fontsize=15,
                 fontweight="bold")
    arm_axis.set_facecolor("#FBF8F1")
    arm_axis.plot(
        [point[0] for point in target_points],
        [point[1] for point in target_points],
        color="#9AA2A8", linestyle="--", linewidth=3, alpha=0.35,
        label="Target pose"
    )
    arm_axis.scatter([0], [0], color="#303943", marker="s", s=95, zorder=5)
    arm_axis.set(
        xlabel="x (m)", ylabel="y (m)",
        title="Front view - ideal gravity compensation"
    )
    arm_axis.set_xlim(-total_length - 0.15, total_length + 0.15)
    arm_axis.set_ylim(-total_length - 0.15, total_length + 0.15)
    arm_axis.set_aspect("equal", adjustable="box")
    arm_axis.grid(True, alpha=0.2)
    arm_axis.legend(loc="upper right", fontsize=8)
    error_line, = history_axis.plot([], [], color=COLORS[0], linewidth=1.6)
    history_axis.set(
        xlabel="Time (s)", ylabel="Joint 1 target error (rad)",
        title="Synchronized joint-1 error history"
    )
    history_axis.set_xlim(float(data[0, 0]), max(float(data[-1, 0]), 0.01))
    maximum_error = max(
        float(np.max(np.abs(data[:, 1] - results["target_angles_rad"][0]))),
        0.01,
    )
    history_axis.set_ylim(-maximum_error * 1.1, maximum_error * 1.1)
    history_axis.grid(True, alpha=0.25)
    link_lines = []
    joint_dots = []
    for index in range(JOINT_COUNT):
        line, = arm_axis.plot([], [], color=COLORS[index], linewidth=7,
                              solid_capstyle="round")
        dot, = arm_axis.plot([], [], marker="o", color=COLORS[index],
                             markersize=8, linestyle="None")
        link_lines.append(line)
        joint_dots.append(dot)
    trail_line, = arm_axis.plot([], [], color="#4F6574", linewidth=1.2,
                                alpha=0.55, label="Endpoint trail")
    status_text = arm_axis.text(
        0.02, 0.98, "", transform=arm_axis.transAxes, va="top",
        fontsize=9, color="#263238"
    )

    def update_frame(frame_number):
        """Matplotlib calls this once per frame to update the drawing."""
        row_index = int(frame_indices[frame_number])
        row = data[row_index]
        points = forward_kinematics(row[1:4], lengths)
        for link_index in range(JOINT_COUNT):
            link_lines[link_index].set_data(
                [points[link_index][0], points[link_index + 1][0]],
                [points[link_index][1], points[link_index + 1][1]],
            )
            joint_dots[link_index].set_data(
                [points[link_index + 1][0]], [points[link_index + 1][1]]
            )
        trail_line.set_data(data[:row_index + 1, 7], data[:row_index + 1, 8])
        error_line.set_data(
            data[:row_index + 1, 0],
            data[:row_index + 1, 1] - results["target_angles_rad"][0],
        )
        status_text.set_text(
            f"t = {row[0]:.2f} s\nq1 = {row[1]:.3f} rad\n"
            f"Arrived: {int(row[10])}/3"
        )
        return tuple(link_lines + joint_dots + [trail_line, error_line, status_text])

    animation = FuncAnimation(
        fig, update_frame, frames=len(frame_indices), interval=40,
        blit=False, repeat=False
    )
    return animation, fig


def run_console_move(parameters):
    """Ask for three degree targets, run the physics, and print key outcomes."""
    print("Enter shoulder, elbow, and wrist targets in degrees.")
    target_degrees = []
    for label in ("Shoulder", "Elbow", "Wrist"):
        target_degrees.append(float(input(f"{label} target: ")))
    target_radians = [math.radians(value) for value in target_degrees]
    results = run_simulation(
        parameters,
        target_angles_rad=target_radians,
        initial_angles_rad=parameters["initial_angles_rad"],
        initial_angular_velocities_rad_per_s=[0.0, 0.0, 0.0],
    )
    metrics = results["metrics"]
    print(
        f"Stop: {metrics['stop_reason']} at {metrics['final_time_s']:.3f} s; "
        f"arrivals: {metrics['arrival_count']}/3."
    )
    return results


def show_controls(parameters):
    """Open a Matplotlib window with degree sliders and physical Move/Reset.

    Moving sliders changes only the faint target preview. Move runs the
    numerical model from the displayed pose at rest, then draws stored physics
    samples. If the simulation reaches its time limit, Reset is required before
    another command so residual velocity is never hidden.
    """
    validate_parameters(parameters)
    angles = list(parameters["initial_angles_rad"])
    target = list(angles)
    has_timed_out = False
    lengths = parameters["lengths_m"]
    arm_length = sum(lengths)
    figure = plt.figure(figsize=(9, 8))
    axis = figure.add_axes((0.08, 0.27, 0.84, 0.67))
    axis.set_facecolor("#FBF8F1")
    axis.set_xlim(-arm_length - 0.2, arm_length + 0.2)
    axis.set_ylim(-arm_length - 0.2, arm_length + 0.2)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.grid(True, alpha=0.2)
    axis.set_title("Front view - ideal gravity compensation")

    # Start each slider at the current pose, not at a stale saved target.
    slider_axes = [
        figure.add_axes((0.18, 0.19 - index * 0.045, 0.64, 0.025))
        for index in range(JOINT_COUNT)
    ]
    slider_names = ("Shoulder target", "Elbow target", "Wrist target")
    sliders = []
    for index in range(JOINT_COUNT):
        value_degrees = math.degrees(angles[index])
        sliders.append(Slider(
            slider_axes[index], slider_names[index], -120, 120,
            valinit=value_degrees, valstep=1
        ))
    move_axis = figure.add_axes((0.27, 0.025, 0.18, 0.055))
    reset_axis = figure.add_axes((0.55, 0.025, 0.18, 0.055))
    move_button = Button(move_axis, "Move")
    reset_button = Button(reset_axis, "Reset")
    status = figure.text(0.08, 0.24, "Elapsed: 0.00 s | Endpoint error: 0.000 m | Arrived: 0/3")
    actual_lines = []
    joint_dots = []
    target_lines = []
    joint_labels = []
    joint_names = ("Shoulder", "Elbow", "Wrist")
    # Create each drawing once. During a move, update its coordinates instead
    # of layering fresh lines over the old picture.
    for index, joint_name in enumerate(joint_names):
        actual_lines.append(axis.plot(
            [], [], color=COLORS[index], linewidth=9, solid_capstyle="round"
        )[0])
        joint_dots.append(axis.plot(
            [], [], marker="o", color=COLORS[index], markeredgecolor="white",
            markersize=10, linestyle="None"
        )[0])
        target_lines.append(axis.plot(
            [], [], color="#808890", linewidth=5, alpha=0.18,
            linestyle="--", solid_capstyle="round"
        )[0])
        joint_labels.append(
            axis.text(0, 0, joint_name, fontsize=9, color="#303943")
        )
    endpoint_trail, = axis.plot([], [], color="#53616D", linewidth=1.2,
                                alpha=0.5)
    gripper_lines = [
        axis.plot([], [], color="#303943", linewidth=2)[0],
        axis.plot([], [], color="#303943", linewidth=2)[0],
    ]
    axis.scatter([0], [0], marker="s", color="#303943", s=105, zorder=6)

    def draw_pose(state_angles, target_angles, trail_x=None, trail_y=None):
        """Move the existing artists to show one actual and target pose."""
        points = forward_kinematics(state_angles, lengths)
        target_points = forward_kinematics(target_angles, lengths)
        for index in range(JOINT_COUNT):
            actual_lines[index].set_data(
                [points[index][0], points[index + 1][0]],
                [points[index][1], points[index + 1][1]],
            )
            joint_dots[index].set_data(
                [points[index + 1][0]], [points[index + 1][1]]
            )
            target_lines[index].set_data(
                [target_points[index][0], target_points[index + 1][0]],
                [target_points[index][1], target_points[index + 1][1]],
            )
            x_offset = -0.12 if index == 0 else 0.04
            joint_labels[index].set_position(
                (points[index][0] + x_offset, points[index][1] + 0.07)
            )
        # This little fork is decoration. It adds no joint or grasping physics.
        end_x, end_y = points[-1]
        gripper_lines[0].set_data(
            [end_x, end_x + 0.08], [end_y, end_y + 0.06]
        )
        gripper_lines[1].set_data(
            [end_x, end_x + 0.08], [end_y, end_y - 0.06]
        )
        if trail_x is not None:
            endpoint_trail.set_data(trail_x, trail_y)
        else:
            endpoint_trail.set_data([], [])
        figure.canvas.draw_idle()

    def update_preview(_value):
        """Move the faint target preview; the actual arm waits for Move."""
        if has_timed_out:
            return
        preview_targets = [math.radians(slider.val) for slider in sliders]
        draw_pose(angles, preview_targets)

    def set_controls_active(active):
        """Enable or disable command buttons and sliders during a move."""
        for slider in sliders:
            slider.set_active(active)
        move_button.set_active(active)
        reset_button.set_active(active)

    def move_arm(_event):
        """Run and display a physical trajectory for the selected targets."""
        nonlocal angles, target, has_timed_out
        if has_timed_out:
            status.set_text("Maximum time reached. Press Reset before another move.")
            figure.canvas.draw_idle()
            return
        target = [math.radians(slider.val) for slider in sliders]
        # The sliders set goals. Only the physics run changes the actual angles.
        results = run_simulation(
            parameters, target_angles_rad=target, initial_angles_rad=angles,
            initial_angular_velocities_rad_per_s=[0.0, 0.0, 0.0],
        )
        data = results["history"]
        metrics = results["metrics"]
        # Lock every control while the arm follows its stored physics samples.
        set_controls_active(False)
        indices = np.linspace(
            0, len(data) - 1, min(240, len(data)), dtype=int
        )
        for frame_number, row_index in enumerate(indices):
            row = data[row_index]
            angles = list(row[1:4])
            endpoint_error = row[9]
            draw_pose(
                angles, target, data[:row_index + 1, 7],
                data[:row_index + 1, 8]
            )
            status.set_text(
                f"Elapsed: {row[0]:.2f} s | Endpoint error: "
                f"{endpoint_error:.3f} m | Arrived: {int(row[10])}/3"
            )
            figure.canvas.draw_idle()
            if frame_number < len(indices) - 1:
                next_time = data[indices[frame_number + 1], 0]
                pause_time = max(0.001, min(next_time - row[0], 0.08))
                plt.pause(pause_time)
        has_timed_out = metrics["stop_reason"] == "maximum_time_reached"
        if has_timed_out:
            status.set_text(
                f"Maximum time reached at {metrics['final_time_s']:.2f} s. "
                "Press Reset before another move."
            )
            reset_button.set_active(True)
        else:
            # Keep unchanged sliders aligned with the pose that just settled.
            target = list(angles)
            for index, slider in enumerate(sliders):
                slider.set_val(math.degrees(angles[index]))
            set_controls_active(True)
        figure.canvas.draw_idle()

    def reset_arm(_event):
        """Restore the starting pose and clear the visible run history."""
        nonlocal angles, target, has_timed_out
        angles = list(parameters["initial_angles_rad"])
        target = list(angles)
        has_timed_out = False
        # The next Move creates fresh arrival and settling timers.
        for index, slider in enumerate(sliders):
            slider.set_val(math.degrees(angles[index]))
        set_controls_active(True)
        status.set_text("Elapsed: 0.00 s | Endpoint error: 0.000 m | Arrived: 0/3")
        draw_pose(angles, target)

    for slider in sliders:
        slider.on_changed(update_preview)
    move_button.on_clicked(move_arm)
    reset_button.on_clicked(reset_arm)
    draw_pose(angles, target)
    plt.show()


def draw_structure_chart(filename):
    """Save a simple call-flow diagram matching the final module functions."""
    figure, axis = plt.subplots(figsize=(11, 7))
    axis.axis("off")
    boxes = [
        (0.5, 0.91, "main(): read settings and select report / console / controls"),
        (0.5, 0.77, "read_parameters() -> validate_parameters()"),
        (0.5, 0.62, "run_simulation() (also called by console/sliders)"),
        (0.23, 0.44, "step_state()"),
        (0.23, 0.28, "calculate_torques() -> calculate_accelerations()"),
        (0.73, 0.44, "forward_kinematics() -> endpoint/error"),
        (0.73, 0.28, "update_arrivals() + update_settling()"),
        (0.5, 0.10, "Return history -> CSV/summary writers; notebook -> plots/animations"),
    ]
    for x, y, label in boxes:
        axis.text(
            x, y, label, ha="center", va="center", fontsize=9,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "#EFF5F4",
                  "edgecolor": "#167D8D"},
            transform=axis.transAxes
        )
    arrows = [
        ((0.5, 0.86), (0.5, 0.82)),
        ((0.5, 0.72), (0.5, 0.67)),
        ((0.42, 0.59), (0.28, 0.48)),
        ((0.28, 0.40), (0.28, 0.33)),
        ((0.58, 0.59), (0.72, 0.48)),
        ((0.72, 0.40), (0.72, 0.33)),
        ((0.5, 0.57), (0.5, 0.15)),
    ]
    for start, end in arrows:
        axis.annotate(
            "", xy=end, xytext=start, xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": "#53616D", "lw": 1.2}
        )
    axis.set_title("Robot-arm program structure and main call flow",
                   fontsize=15, fontweight="bold")
    figure.savefig(filename, dpi=170, bbox_inches="tight")
    plt.close(figure)


def main():
    """Ask which version to run, then use its matching parameter file."""
    mode = input(
        "Choose report, custom, console, or controls: "
    ).strip().lower()
    if mode == "console":
        parameters = read_parameters("simulation_parameters.txt")
        run_console_move(parameters)
        return
    if mode == "controls":
        parameters = read_parameters("simulation_parameters.txt")
        show_controls(parameters)
        return
    if mode == "report":
        parameter_file = "simulation_parameters.txt"
        output_prefix = "simulation"
    elif mode == "custom":
        parameter_file = "simulation_custom_parameters.txt"
        output_prefix = "simulation_custom"
    else:
        raise ValueError("Choose report, custom, console, or controls.")

    # The report saves baseline files; custom results are displayed without extra files.
    parameters = read_parameters(parameter_file)
    results = run_simulation(parameters)
    if mode == "custom":
        metrics = results["metrics"]
        print(
            f"Custom run: {metrics['stop_reason']} at "
            f"{metrics['final_time_s']:.3f} s; "
            f"arrivals: {metrics['arrival_count']}/3."
        )
        return
    write_summary(f"{output_prefix}_summary.txt", parameters, results)
    write_trajectory(f"{output_prefix}_trajectory.csv", results)
    print(
        f"Saved {output_prefix}_summary.txt and "
        f"{output_prefix}_trajectory.csv"
    )


if __name__ == "__main__":
    main()
