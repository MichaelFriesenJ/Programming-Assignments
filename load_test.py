"""Simulate increasing loads on a mechanical component.

Programmer: Michael Friesen
Course: ENSC 201, Fall 2026
Programming Assignment #5
Version: 1.0
Date: 2026-10-27
Sources: PA5 assignment specifications; OpenAI ChatGPT assisted with
implementation, documentation, and verification.
"""


def get_positive_number(prompt):
    """Prompt repeatedly until the user enters a positive number.

    Args:
        prompt (str): Message displayed when requesting input.

    Returns:
        float: A number greater than zero.

    Notes:
        The user is assumed to enter valid numeric text.
    """
    number = float(input(prompt))
    while number <= 0:
        print("Please enter a number greater than zero.")
        number = float(input(prompt))
    return number


def calculate_stress(force, area):
    """Calculate stress as force divided by cross-sectional area.

    Args:
        force (float): Force in newtons; must be at least zero.
        area (float): Area in square millimeters; must be positive.

    Returns:
        float: Stress in newtons per square millimeter.
    """
    return force / area


def classify_stress(stress, limit):
    """Classify stress relative to the allowable limit.

    Args:
        stress (float): Nonnegative stress in N/mm^2.
        limit (float): Positive allowable stress in N/mm^2.

    Returns:
        str: SAFE below 80%, WARNING from 80% through 100%, or
        FAILURE above 100% of the limit.
    """
    if stress < 0.8 * limit:
        return "SAFE"
    elif stress <= limit:
        return "WARNING"
    else:
        return "FAILURE"


def run_load_test(initial_force, increment, cycles, area, limit):
    """Display loading cycles, stopping immediately when failure occurs.

    Args:
        initial_force (float): Positive first-cycle force in newtons.
        increment (float): Positive increase in force per cycle in newtons.
        cycles (int): Positive maximum number of cycles.
        area (float): Positive cross-sectional area in mm^2.
        limit (float): Positive allowable stress in N/mm^2.

    Returns:
        int: One-based failure cycle, or zero if every cycle completes
        without failure.
    """
    force = initial_force
    failure_cycle = 0

    for cycle in range(1, cycles + 1):
        stress = calculate_stress(force, area)
        classification = classify_stress(stress, limit)
        print(f"Cycle {cycle}: Stress = {stress} - {classification}")

        if classification == "FAILURE":
            failure_cycle = cycle
            break
        force = force + increment

    return failure_cycle


def main():
    """Collect inputs, report results, and repeat until the user quits.

    Returns:
        None.
    """
    another_test = "y"
    while another_test == "y":
        print("\n=== Engineering Load Test Simulator ===\n")
        area = get_positive_number("Enter cross-sectional area (mm^2): ")
        limit = get_positive_number("Enter allowable stress limit (N/mm^2): ")
        initial_force = get_positive_number("Enter initial force (N): ")
        increment = get_positive_number("Enter force increment (N): ")
        cycles = int(get_positive_number("Enter number of cycles: "))

        # Converting a positive fraction below one to int gives zero.
        # Reprompt so run_load_test always receives at least one cycle.
        while cycles < 1:
            print("Please enter at least one cycle.")
            cycles = int(get_positive_number("Enter number of cycles: "))

        print("\n--- Load Test Results ---")
        failure_cycle = run_load_test(
            initial_force, increment, cycles, area, limit
        )

        if failure_cycle == 0:
            print("\nOverall Result: PASSED")
            print(f"All {cycles} cycles completed without failure")
        else:
            print("\nOverall Result: FAILED")
            print(f"Component failed during cycle {failure_cycle}")
            if failure_cycle < cycles:
                print("Test terminated early")

        another_test = input("\nRun another test? (y/n): ").strip().lower()
        while another_test not in ("y", "n"):
            print("Please enter y or n.")
            another_test = input("Run another test? (y/n): ").strip().lower()

    print("Goodbye!")


if __name__ == "__main__":
    main()
