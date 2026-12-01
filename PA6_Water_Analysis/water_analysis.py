"""Analyze Lake Arthur measurements and save a statistical summary.

Programmer: Michael Friesen
Course: ENSC 201, Fall 2026; Programming Assignment #6
Version: 1.0; Date: 2026-11-03
Sources: PA6 specifications and Scott Economu's dataset notes.
OpenAI ChatGPT assisted with implementation, documentation, and testing.
"""

import csv
import math
from datetime import datetime
from pathlib import Path


def read_data(filename):
    """Return (header, rows) lists from a CSV file at filename."""
    with open(filename, encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        rows = list(reader)
    return header, rows


def choose_column(header):
    """Prompt for a measurement and return its index in header."""
    choices = []
    for index, name in enumerate(header):
        if not name.lower().startswith(("date", "notes")):
            choices.append(index)
            print(f"{len(choices)}. {name}")
    while True:
        choice = input("Choose a measurement number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(choices):
            return choices[int(choice) - 1]
        print("Please select one of the listed numbers.")


def is_valid_date(date_text):
    """Return whether a sensor date is outside documented bad-data dates.

    Args:
        date_text (str): Timestamp in the dataset's month/day/year format.

    Returns:
        bool: False for malformed dates or documented unreliable periods.

    Notes:
        Conservatively exclude entire date ranges in Notes: cloud upload bug
        November 16, 2018 through July 25, 2019, and low water September 3
        through September 16, 2019. Both endpoints are included.
    """
    try:
        date = datetime.strptime(date_text.strip(), "%m/%d/%y %H:%M").date()
    except ValueError:
        return False
    cloud_bug = datetime(2018, 11, 16).date() <= date <= datetime(2019, 7, 25).date()
    low_water = datetime(2019, 9, 3).date() <= date <= datetime(2019, 9, 16).date()
    return not (cloud_bug or low_water)


def extract_values(rows, column_index):
    """Return valid floats from a selected Lake Arthur measurement column.

    Args:
        rows (list): CSV data rows without the header.
        column_index (int): Measurement index 1 through 7.

    Returns:
        list: Valid finite readings, excluding blanks and invalid codes.

    Notes:
        Sensor columns 2 through 7 omit documented bad-data periods.
        Battery readings are separate. Negative temperature is valid;
        other measurements cannot be negative. Known upload error codes
        -1310.72 and -131.072 are always excluded.
    """
    if column_index not in range(1, 8):
        raise ValueError("Select a numeric measurement column (1 through 7).")
    values = []
    for row in rows:
        if len(row) <= column_index:
            continue
        try:
            value = float(row[column_index])
        except ValueError:
            continue
        if not math.isfinite(value) or value in (-1310.72, -131.072):
            continue
        if value < 0 and column_index != 7:
            continue
        if column_index != 1 and not is_valid_date(row[0]):
            continue
        values.append(value)
    return values


def calculate_statistics(values):
    """Return count, mean, minimum, maximum, and population deviation.

    Args:
        values (list): Nonempty list of finite numbers.

    Returns:
        dict: Summary statistics using population variance (divide by N).

    Raises:
        ValueError: If the list is empty.
    """
    if not values:
        raise ValueError("No valid measurements are available.")
    count = len(values)
    mean = sum(values) / count
    squared_differences = 0
    for value in values:
        squared_differences += (value - mean) ** 2
    return {"count": count, "mean": mean, "minimum": min(values),
            "maximum": max(values),
            "standard_deviation": math.sqrt(squared_differences / count)}


def write_report(filename, column_name, statistics):
    """Write statistics for column_name to filename; return None."""
    with open(filename, "w", encoding="utf-8") as report:
        report.write("Lake Arthur Water Quality Summary\n")
        report.write("Prepared by Michael Friesen\n")
        report.write(f"Measurement: {column_name}\n")
        report.write(f"Count: {statistics['count']}\n")
        for key, label in [("mean", "Mean"), ("minimum", "Minimum"),
                           ("maximum", "Maximum"),
                           ("standard_deviation", "Population standard deviation")]:
            report.write(f"{label}: {statistics[key]:.2f}\n")
        report.write("\nBlank, nonnumeric, nonfinite, and invalid coded readings excluded.\n")
        report.write("Sensor columns exclude entire documented bad-data date ranges:\n")
        report.write("2018-11-16 through 2019-07-25; 2019-09-03 through 2019-09-16.\n")
        report.write("These date exclusions do not apply to battery voltage.\n")


def main():
    """Read local data, obtain a selection, analyze, and save the report."""
    folder = Path(__file__).resolve().parent
    header, rows = read_data(folder / "LakeArthur.csv")
    column = choose_column(header)
    values = extract_values(rows, column)
    if not values:
        print("No valid measurements for this column. No report was written.")
        return
    statistics = calculate_statistics(values)
    write_report(folder / "summary_report.txt", header[column], statistics)
    print(f"Saved summary_report.txt with {statistics['count']} valid readings.")


if __name__ == "__main__":
    main()
