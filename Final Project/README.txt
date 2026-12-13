ENSC 201 Robot Arm Final Project
================================

The project is a front-facing 2D arm with three connected links. Three input
angles set target positions; the simulation moves the arm with a simple
torque/inertia/damping model. This folder contains the required project files,
the check-in baseline, a custom damping comparison, and study materials.

Start here
----------

1. Open a terminal in this folder.
2. Install the listed dependencies:
       python -m pip install -r requirements.txt
3. Generate the required baseline outputs:
       python simulation.py
   When prompted, type report.
4. Run the focused tests:
       python -m pytest -v
5. Open simulation_analysis.ipynb in VS Code or Jupyter. Select the same Python
   environment, choose Restart Kernel and Run All, then save the notebook.
6. To try three text-input targets, run python simulation.py and type console.
7. To open the local slider window, run python simulation.py and type controls.
8. To write the custom comparison files, run python simulation.py and type
   custom.

The slider window needs a working desktop Matplotlib GUI backend. Its separate
launch is intentional; the notebook and saved report do not depend on a GUI
backend. Slider, Move, Reset, and timeout lockout callbacks were smoke-tested
with a headless Matplotlib backend, but the desktop window has not been
visually clicked through in this environment. If it does not open, use the
console mode or view both saved animations in the notebook.

Files and purposes
------------------

simulation.py
    All reusable physics, geometry, event tracking, plotting, animations,
    controls, and file-writing functions.
test_simulation.py
    Independent expected-value and boundary tests. Run with pytest -v.
simulation_parameters.txt
    Frozen baseline used for the check-in and final report.
simulation_custom_parameters.txt
    Comparison settings; only shoulder and elbow damping differ.
simulation_analysis.ipynb
    Exactly five main report sections, with saved tables, figures, and
    synchronized inline animations after the notebook has been run.
simulation_summary.txt / simulation_trajectory.csv
    Baseline output. The CSV includes the initial and terminal samples and
    unit-bearing column names.
simulation_custom_summary.txt / simulation_custom_trajectory.csv
    Separate custom outputs; these do not overwrite the baseline files.
structure_chart.png
    A call-flow diagram of the implemented functions.
proposal_record.txt / checkin_record.txt
    Project proposal documentation and a factual prototype checkpoint.
study_guide.txt / presentation_outline.txt / self_assessment.txt
    Explanations and preparation material. Draft conclusions are not a claim
    that the student has already learned or presented the material.
answer_key.txt
    Separate answer explanations for the study guide's teacher-style questions.

Parameter files use simple key=value lines. Three-joint values are
comma-separated in shoulder, elbow, wrist order. Lines beginning with # are
comments. Values are parsed as numbers; files are never evaluated as Python.

Model limits
------------

The simulation assumes ideal gravity compensation and constant effective
joint inertias. It omits full rigid-link dynamics, changing mass matrices,
Coriolis effects, collisions, hard stops, backlash, and torque saturation.
Numerical time stepping is approximate. Tests check the implementation's
specified rules, not real-world robot accuracy.

Course competencies
-------------------

Functionality: target inputs, connected motion, event rules, reports, and
separate resettable controls.
Comprehension: study guide, worked arithmetic, glossary, questions, answer key,
and prompts for explanations in the student's own words.
Program design: small reusable functions, explicit parameter files, returned
trajectory data, and a structure chart.
Testing: pytest cases for independently calculated values and rule boundaries.
Professional practice: reproducible baseline/custom files, unit-bearing CSV,
honest limitations, and conclusions supported by the measured results.

Before handing this in
----------------------

Review the conclusions in the notebook and make sure you can explain the results. Confirm your name/date, run the entire notebook from a fresh kernel,
inspect both animations and figures, and separately try the GUI if available.
This project does not submit, commit, push, or publish anything automatically.
