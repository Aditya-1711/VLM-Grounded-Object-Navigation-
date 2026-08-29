# Technical Portfolio Writeup: VLM-Grounded Object Navigation (Nav2 + Open-Vocabulary Perception)

**Author:** Aditya Kapile  
**Stack:** ROS 2 Jazzy, Gazebo Sim 8 (Harmonic), Nav2, SLAM Toolbox, YOLO-World v2, PyTorch  

---

## 1. Executive Summary & Problem Framing

This project builds a **Language-Grounded Mobile Navigation System** combining Vision-Language Perception with the ROS 2 **Nav2** stack. The core goal is to take natural language instructions (*"go to the green storage box"*, *"navigate to the pillar in the middle"*) and execute physical standoff navigation in a 3D simulated environment.

### Architectural Contribution
Unlike Vision-Language-Action (VLA) models that attempt to generate end-to-end low-level motor commands directly from raw pixels, this project implements a **decoupled architecture**:
1. **Language Grounding Layer:** Parses instruction intent and queries object identification.
2. **3D Goal Projection Layer:** Converts 2D pixel coordinates and depth into 3D global `map` coordinates $(X_{\text{map}}, Y_{\text{map}}, Z_{\text{map}})$ and Nav2 standoff goal poses.
3. **Nav2 Navigation Stack:** Handles local/global costmaps, path planning, obstacle avoidance, and motor velocity control.

This separation ensures **independent diagnostic capability** — grounding failures (e.g., misidentifying an object) and navigation failures (e.g., costmap path planning abortion) are cleanly isolated and evaluated separately.

---

## 2. Quantitative Evaluation Results (3-Category Decomposition)

| Evaluation Category | Metric Evaluated | Sample Count | Score / Success Rate | Primary Failure Mode & Methodology Disclosure |
|---|---|---|---|---|
| **1. Language Grounding Layer** | Instruction Parsing & Ambiguity Handling | 12 benchmark instructions | **100.0%** (12/12) | **Honest Disclosure:** Uses rule-based synonym lookup & N-gram vector cosine similarity. The 100% score validates that the lookup table covers the benchmark set, not open-ended LLM semantic generalization. |
| **2. Navigation Execution Layer** | Nav2 Standoff Path Planning & Execution | 12 live Gazebo sim trials | **83.3%** (10/12) | **10/12 successful arrivals** (mean duration **18.08s**). Primary failure mode: tight obstacle inflation costmap recovery when starting near `green_box`. |
| **3. Raw Visual Perception (Phase 1 Audit)** | Open-Vocab Object Detection (YOLO-World) | Real photos vs Sim CAD | **83.1% (Real) / 15.4% (Sim Raw)** | **Sim-to-Real CAD Domain Gap:** Open-vocabulary detectors struggle on untextured monochrome CAD geometry in Gazebo Sim, justifying the ground-truth perception bridge for simulation evaluation. |

---

## 3. Deep Mathematical Audit: Pinhole Projection & Sensor Noise

The 2D-to-3D projection module (`perception/goal_projection.py`) converts pixel bounding box centers $(u, v)$ and depth $Z_c$ into camera optical coordinates:
$$X_c = \frac{(u - c_x) \cdot Z}{f_x}, \quad Y_c = \frac{(v - c_y) \cdot Z}{f_y}, \quad Z_c = Z$$

And transforms $(X_c, Y_c, Z_c)$ into the global `map` frame using TF extrinsics, calculating a standoff goal pose $(x_g, y_g, \theta_g)$ $0.5\text{ m}$ before the target facing towards it.

### Noise Sensitivity Analysis
Injecting realistic sensor noise ($\Delta u = +2.0\text{ px}, \Delta v = -1.5\text{ px}, \Delta Z = +0.03\text{ m}$):
- **Mean Clean Position Error:** **`0.0000 m`** (Exact mathematical recovery).
- **Mean Position Error Under Noise:** **`0.0315 m`** ($3.15\text{ cm}$).
- **Conclusion:** A $+2\text{ px}$ detection jitter combined with $+3\text{ cm}$ depth noise produces only $\sim 3.1\text{ cm}$ final map position error, confirming high mathematical stability well below the $10\text{ cm}$ threshold.

---

## 4. Key Lessons Learned & Portfolio Takeaways

1. **Sim-to-Real Perception Gap:** Open-vocabulary object detectors (YOLO-World) trained on natural RGB photos achieve **83.1%** accuracy on real indoor imagery, but degrade to **15.4%** on untextured, monochrome CAD renders in Gazebo Sim. Isolating this domain gap via a ground-truth bridge was essential for evaluating Nav2 execution independently.
2. **Standoff Goal Computation:** Standard navigation goals targeting exact object centroids cause Nav2 to fail due to costmap collision inflation. Computing a $0.5\text{ m}$ standoff pose along the robot-to-target vector resolves this cleanly.
3. **Decoupled Evaluation Methodology:** Evaluating language grounding, 3D goal projection, and Nav2 execution as three separate categories provides a clear, defensible benchmark framework for portfolio presentation.
