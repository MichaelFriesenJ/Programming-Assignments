Three-Joint Robot Arm Simulator
Michael Friesen
December 12, 2026

This is a front-facing 2D arm with three connected links. Target angles control
the shoulder, elbow, and wrist; torque, inertia, and damping determine how the
arm moves. The notebook compares the baseline with a more-damped run.

Running the project

Install dependencies with python -m pip install -r requirements.txt.
Run python simulation.py and choose report to generate the baseline summary
and trajectory CSV. Choose controls for the sliders, console for text input,
or custom to print the custom run's results without writing extra files.

Run python -m pytest -v for the tests. Open simulation_analysis.ipynb in
Jupyter or VS Code, select the same Python environment, restart the kernel,
run all cells, and save. The notebook contains both scenarios, figures,
animations, and conclusions.

Submission files

simulation.py contains the reusable physics, plots, animation, and controls.
test_simulation.py checks the geometry, numerical step, arrivals, and stopping.
simulation_parameters.txt is the unchanged check-in baseline.
simulation_custom_parameters.txt changes shoulder and elbow damping.
simulation_analysis.ipynb is the report, with outputs saved.
simulation_summary.txt records the baseline parameters and results.
simulation_trajectory.csv records time and all six states, including the
initial and final samples. The program generates its rows automatically.
structure_chart.png shows the program's function organization.

The proposal, check-in, presentation, and difficulty self-assessment are
separate course deliverables, not additional files in this FP3 submission.

Model limits

The model assumes ideal gravity compensation and constant effective joint
inertias. It leaves out full rigid-link dynamics, collisions, hard stops,
backlash, and motor saturation. Numerical stepping is approximate.

The slider window requires a desktop Matplotlib GUI backend. The saved
notebook animations do not. Desktop interaction has not been visually
verified in the verification environment; use console mode or the saved
animations if the slider window cannot open.
