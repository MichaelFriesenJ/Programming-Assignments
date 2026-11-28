"""Simulate a damped pendulum and save its trajectory and summary.

Programmer: Michael Friesen
Course: ENSC 201, Fall 2026; Programming Assignments #7 and #8
Version: 2.0; Date: 2026-11-28
Sources: PA7 updated specifications and supplied bouncing-ball example.
OpenAI ChatGPT assisted with implementation, documentation, and testing.
"""

import csv
import math
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

# PA8 presentation constants: teal, plum, red, and slate.
PALETTE = ("#167D8D", "#76446D", "#B53649", "#53616D")


def show_summary_table(parameters, results):
    """Display a Markdown table of input settings and calculated metrics.

    Args:
        parameters (dict): Baseline PA7 numeric settings.
        results (dict): Returned simulation trajectory and metrics.

    Returns:
        None. Displays the table in the notebook.
    """
    threshold_time = results["time_to_threshold"]
    threshold_text = "not reached" if threshold_time is None else f"{threshold_time:.2f} s"
    table = f"""| Parameter or metric | Baseline value |
|:---|---:|
| Length | {parameters['length']:g} m |
| Initial angle | {parameters['initial_angle_degrees']:g} degrees |
| Gravity | {parameters['gravity']:g} m/s² |
| Time step | {parameters['time_step']:g} s |
| Maximum time | {parameters['maximum_time']:g} s |
| Angular-speed threshold | {parameters['minimum_angular_velocity']:g} rad/s |
| Friction coefficient | {parameters['friction_coefficient']:g} (unitless, per step) |
| Initial angular velocity | {parameters['initial_angular_velocity']:g} rad/s |
| Time to threshold | {threshold_text} |
| Completed swings | {results['swings']} |
| Equilibrium crossings | {results['crossings']} |
| Final simulation time | {results['times'][-1]:.2f} s |
| Maximum absolute angle | {math.degrees(max(abs(a) for a in results['angles'])):.2f} degrees |
| Final angular velocity | {results['velocities'][-1]:.6f} rad/s |
| Stopping reason | {results['stop_reason']} |"""
    display(Markdown(table))


def plot_baseline(parameters, results):
    """Return a three-panel figure showing the supplied pendulum results.

    Args:
        parameters (dict): Baseline settings including the speed threshold.
        results (dict): Simulation lists and stopping metrics.

    Returns:
        matplotlib.figure.Figure: Angle, angular velocity, and phase space.
    """
    times = np.array(results["times"])
    angles = np.array(results["angles"])
    velocities = np.array(results["velocities"])
    degrees = np.degrees(angles)
    crossing_indices = np.flatnonzero(angles[:-1] * angles[1:] < 0) + 1
    crossing_indices = crossing_indices[crossing_indices >= 2]
    threshold = parameters["minimum_angular_velocity"]
    teal, plum, red, slate = PALETTE
    fig, axes = plt.subplots(3, 1, figsize=(12, 13))
    fig.suptitle("Baseline damped pendulum | Motion decays toward equilibrium",
                 fontsize=17, fontweight="bold")
    axes[0].plot(times, degrees, color=teal, label="Angle", linewidth=1.5)
    axes[0].axhline(0, color=slate, linestyle="--", linewidth=1,
                   label="Equilibrium")
    axes[0].set(title="(a) Angle vs. time", xlabel="Time (s)",
                ylabel="Angle (degrees)")
    axes[1].plot(times, velocities, color=plum, label="Angular velocity",
                 linewidth=1.5)
    axes[1].axhline(threshold, color=red, linestyle="--", linewidth=1,
                   label=f"Threshold band: ±{threshold:g} rad/s")
    axes[1].axhline(-threshold, color=red, linestyle="--", linewidth=1)
    axes[1].scatter(times[crossing_indices], velocities[crossing_indices],
                    s=18, color=teal, label="Crossing samples", zorder=3)
    stop_time = results["time_to_threshold"]
    if stop_time is not None:
        axes[1].axvline(stop_time, color=slate, linestyle=":",
                       label=f"Stop: {stop_time:.2f} s")
        axes[1].annotate(f"First qualifying crossing\n{stop_time:.2f} s",
                         xy=(stop_time, velocities[-1]),
                         xytext=(0.73, 0.18), textcoords="axes fraction",
                         arrowprops={"arrowstyle": "->", "color": slate})
    axes[1].set(title="(b) Angular velocity and crossing-only stop rule",
                xlabel="Time (s)", ylabel="Angular velocity (rad/s)")
    axes[2].plot(degrees, velocities, color=teal, linewidth=1.1,
                 label="Phase trajectory")
    axes[2].scatter(degrees[0], velocities[0], color=plum, marker="o",
                    s=65, label="Start", zorder=4)
    axes[2].scatter(degrees[-1], velocities[-1], color=red, marker="X",
                    s=85, label="End", zorder=5)
    axes[2].set(title="(c) Phase space: inward spiral as motion decays",
                xlabel="Angle (degrees)", ylabel="Angular velocity (rad/s)")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right", fontsize=9)
        axis.tick_params(labelsize=10)
        axis.title.set_fontsize(13)
        axis.xaxis.label.set_size(11)
        axis.yaxis.label.set_size(11)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.8)
    return fig


def read_parameters(filename):
    """Return a dictionary of float settings from a key=value text file."""
    parameters = {}
    with open(filename, encoding="utf-8-sig") as source:
        for line in source:
            line = line.strip()
            if line:
                key, value = line.split("=", maxsplit=1)
                parameters[key.strip()] = float(value.strip())
    return parameters


def step_pendulum(angle, angular_velocity, time_step, gravity, length,
                  friction_coefficient):
    """Return (next angle, next angular velocity) using semi-implicit Euler.

    Args:
        angle (float): Current angle in radians.
        angular_velocity (float): Current angular velocity in rad/s.
        time_step (float): Positive step duration in seconds.
        gravity (float): Positive acceleration in m/s^2.
        length (float): Positive pendulum length in meters.
        friction_coefficient (float): Per-step velocity multiplier, 0 to 1.

    Returns:
        tuple: Updated angle in radians and angular velocity in rad/s.
    """
    acceleration = -(gravity / length) * math.sin(angle)
    next_velocity = angular_velocity * friction_coefficient + acceleration * time_step
    next_angle = angle + next_velocity * time_step
    return next_angle, next_velocity


def crossed_equilibrium(previous_angle, current_angle):
    """Return True for strictly opposite-sign angles (both in radians).

    An endpoint exactly equal to zero is not a crossing under PA7's rule.
    """
    return previous_angle * current_angle < 0


def stop_condition_met(crossed, angular_velocity, threshold):
    """Return whether a crossing speed is at or below threshold in rad/s.

    Args:
        crossed (bool): Whether equilibrium was crossed this step.
        angular_velocity (float): Signed angular velocity in rad/s.
        threshold (float): Nonnegative minimum angular speed in rad/s.
    """
    return bool(crossed) and abs(angular_velocity) <= threshold


def count_swings(crossings):
    """Return complete swings for a nonnegative integer crossing count."""
    return crossings // 2


def simulate_pendulum(parameters):
    """Return trajectory and metrics for the supplied parameter dictionary.

    Parameters use the names in the provided parameter file. Length and
    time_step must be positive; maximum_time and threshold nonnegative.
    Friction is a multiplier from zero to one. Initial angle is in degrees;
    initial angular velocity is in rad/s. All stored angles are radians.

    Returns:
        dict: Lists of times, angles, velocities; crossing and swing counts;
        time_to_threshold (None if not reached); and stop_reason.
    """
    angle = math.radians(parameters["initial_angle_degrees"])
    velocity = parameters["initial_angular_velocity"]
    time_step = parameters["time_step"]
    maximum_time = parameters["maximum_time"]
    times, angles, velocities = [0.0], [angle], [velocity]
    crossings = 0
    time_to_threshold = None
    stop_reason = "maximum simulation time reached"

    for step in range(1, math.ceil(maximum_time / time_step) + 1):
        # Multiplication avoids accumulation of clock rounding errors.
        current_time = min(step * time_step, maximum_time)
        duration = current_time - times[-1]
        previous_angle = angle
        angle, velocity = step_pendulum(
            angle, velocity, duration, parameters["gravity"],
            parameters["length"], parameters["friction_coefficient"]
        )
        times.append(current_time)
        angles.append(angle)
        velocities.append(velocity)

        # Start checking from the second step, as directed in PA7.
        crossed = step >= 2 and crossed_equilibrium(previous_angle, angle)
        if crossed:
            crossings += 1
        if stop_condition_met(crossed, velocity,
                              parameters["minimum_angular_velocity"]):
            time_to_threshold = current_time
            stop_reason = "angular speed at equilibrium crossing reached threshold"
            break

    return {"times": times, "angles": angles, "velocities": velocities,
            "crossings": crossings, "swings": count_swings(crossings),
            "time_to_threshold": time_to_threshold, "stop_reason": stop_reason}


def write_summary(filename, parameters, results):
    """Write input settings and result metrics to filename; return None."""
    with open(filename, "w", encoding="utf-8") as report:
        report.write("Pendulum Simulation Summary\nMichael Friesen | ENSC 201 PA7\n\n")
        report.write("Input parameters:\n")
        for name, value in parameters.items():
            report.write(f"  {name}: {value:g}\n")
        threshold_time = results["time_to_threshold"]
        threshold_text = "not reached" if threshold_time is None else f"{threshold_time:.6f} s"
        report.write(f"\nTime to threshold: {threshold_text}\n")
        report.write(f"Complete swings: {results['swings']}\n")
        report.write(f"Equilibrium crossings: {results['crossings']}\n")
        report.write(f"Final simulation time: {results['times'][-1]:.6f} s\n")
        report.write(f"Stopping reason: {results['stop_reason']}\n")


def write_trajectory(filename, results):
    """Write initial and subsequent states to a formatted CSV; return None."""
    with open(filename, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["time_s", "angle_rad", "angular_velocity_rad_s"])
        for time, angle, velocity in zip(results["times"], results["angles"],
                                         results["velocities"]):
            writer.writerow([f"{time:.9f}", f"{angle:.9f}", f"{velocity:.9f}"])


def main():
    """Read repository parameters, run the model, and save both outputs."""
    parameters = read_parameters("pendulum_parameters.txt")
    results = simulate_pendulum(parameters)
    write_summary("pendulum_summary.txt", parameters, results)
    write_trajectory("pendulum_trajectory.csv", results)
    print("Saved pendulum_summary.txt and pendulum_trajectory.csv")


if __name__ == "__main__":
    main()

