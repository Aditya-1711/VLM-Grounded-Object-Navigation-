# VLM-Grounded Object Navigation (Nav2 + Open-Vocabulary Perception)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy%20Jalisco-blue.svg)](https://docs.ros.org/en/jazzy/)
[![Gazebo](https://img.shields.io/badge/Gazebo%20Sim-Harmonic%208.11-orange.svg)](https://gazebosim.org/)
[![Nav2](https://img.shields.io/badge/Nav2-Navigation%202-green.svg)](https://navigation.ros.org/)
[![YOLO-World](https://img.shields.io/badge/Perception-YOLO--World%20v2-purple.svg)](https://docs.ultralytics.com/models/yolo-world/)

A modular ROS 2 navigation pipeline that converts natural-language instructions (*"go to the green storage box"*, *"navigate to the pillar in the middle"*) into 3D global map coordinates and dispatches executed standoff navigation goals via **Nav2** and **SLAM Toolbox** in Gazebo Sim.

---

## 📘 Project Overview & Description

Mobile robots operating in human environments must bridge the gap between high-level human semantic intent (*"find the office desk"*) and low-level spatial navigation (*driving to map coordinates $(x, y, \theta)$*). 

While Vision-Language-Action (VLA) models attempt end-to-end motor control directly from raw video pixels, this project implements a **decoupled, modular architecture**:

1. **Language Grounding Layer:** Parses natural language instructions, handles phrase synonyms (*"pillar in the middle"* $\to$ `"pillar_center"`), detects ambiguous references (*"go to a chair"* $\to$ `FAILED_AMBIGUOUS_QUERY`), and flags non-existent object requests (*"red bicycle"* $\to$ `FAILED_OBJECT_NOT_FOUND`).
2. **3D Goal Projection Layer:** Converts 2D pixel bounding box centers $(u, v)$ and depth estimates $Z_c$ into 3D optical camera coordinates $(X_c, Y_c, Z_c)$ using pinhole camera math, transforms them into the global `map` frame $(X_{\text{map}}, Y_{\text{map}}, Z_{\text{map}})$, and computes a standoff goal pose offset by $0.5\text{ m}$ facing towards the target object.
3. **Nav2 Navigation Stack:** Dispatches ROS 2 `NavigateToPose` action goals to battle-tested Nav2 planners/controllers for obstacle avoidance, global path planning, and motor velocity control (`cmd_vel`).

---

## 🏗️ Architecture & Pipeline Flow

```mermaid
flowchart TD
    subgraph "1. Language Grounding Layer"
        A["Natural Language Text Instruction"] --> B["N-Gram TF-IDF Vector Parser"]
        B --> C{"Object Grounding Lookup"}
        C -- "Ambiguous" --> D["FAILED_AMBIGUOUS_QUERY"]
        C -- "Absent" --> E["FAILED_OBJECT_NOT_FOUND"]
        C -- "Grounded" --> F["Target Object ID"]
    end

    subgraph "2. Perception & 3D Standoff Projection"
        F --> G["2D Detection Box (u, v) + Depth Z"]
        G --> H["Pinhole Back-Projection (Xc, Yc, Zc)"]
        H --> I["TF Camera -> Map Extrinsics"]
        I --> J["Standoff Goal Pose (X_map, Y_map, Yaw)"]
    end

    subgraph "3. Nav2 Navigation Execution"
        J --> K["ROS 2 BasicNavigator Action Client"]
        K --> L["Nav2 Global Planner & MPPI Controller"]
        L --> M["TurtleBot3 Base Execution in Gazebo Sim"]
    end
```

---

## 📐 Mathematical Formulation: Pinhole Projection & Standoff Pose

### 1. Pinhole Back-Projection
Given 2D detection box center $(u, v)$ in pixels and depth $Z_c$ in meters:
$$X_c = \frac{(u - c_x) \cdot Z_c}{f_x}, \quad Y_c = \frac{(v - c_y) \cdot Z_c}{f_y}, \quad Z_c = Z_{\text{sensor}}$$

where focal lengths $f_x = f_y = 554.25\text{ px}$ and principal point $(c_x, c_y) = (320.0, 240.0)\text{ px}$.

### 2. Standoff Goal Pose Calculation
To prevent Nav2 costmap inflation collision failures caused by targeting object centroids directly, a standoff goal pose $(x_g, y_g, \theta_g)$ is calculated at standoff distance $d = 0.5\text{ m}$ along the vector from robot pose $(x_r, y_r)$ to target $(x_t, y_t)$:

$$\Delta x = x_t - x_r, \quad \Delta y = y_t - y_r, \quad R = \sqrt{\Delta x^2 + \Delta y^2}$$
$$x_g = x_t - \left(\frac{\Delta x}{R}\right) \cdot d, \quad y_g = y_t - \left(\frac{\Delta y}{R}\right) \cdot d, \quad \theta_g = \arctan2(\Delta y, \Delta x)$$

---

## 📊 Quantitative Benchmark Results (3-Category Decomposition)

| Evaluation Category | Metric Evaluated | Sample Count | Score / Success Rate | Primary Failure Mode & Methodology Disclosure |
|---|---|---|---|---|
| **1. Language Grounding Layer** | Instruction Parsing & Ambiguity Handling | 12 benchmark instructions | **100.0%** (12/12) | Rule-based synonym lookup & N-gram vector cosine similarity (`semantic_parser.py`). 100% score validates benchmark catalog coverage. |
| **2. Navigation Execution Layer** | Nav2 Standoff Path Planning & Execution | 12 live Gazebo sim trials | **83.3%** (10/12) | **10/12 successful arrivals** (mean duration **18.08s**). Primary failure mode: local costmap obstacle inflation recovery when starting near `green_box`. |
| **3. Raw Visual Perception (Phase 1 Audit)** | Open-Vocab Object Detection (YOLO-World) | Real photos vs Sim CAD | **83.1% (Real) / 15.4% (Sim Raw)** | **Sim-to-Real CAD Domain Gap:** Open-vocabulary detectors struggle on untextured monochrome CAD geometry in Gazebo Sim, justifying the ground-truth perception bridge for simulation evaluation. |

---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites
- **OS:** Ubuntu 24.04 LTS / WSL2
- **ROS 2:** Jazzy Jalisco (`ros-jazzy-desktop`, `ros-jazzy-nav2-*`, `ros-jazzy-slam-toolbox`)
- **Simulator:** Gazebo Sim 8.11 (Harmonic) + `ros-jazzy-nav2-minimal-tb3-sim`
- **Python:** PyTorch 2.1+, `ultralytics`, `opencv-python`, `rclpy`, `numpy<2` (`1.26.4`)

### 2. Installation
```bash
git clone https://github.com/adityakapile/vlm-object-nav.git
cd vlm-object-nav
pip install ultralytics opencv-python "numpy<2" pyyaml
```

### 3. Running Simulation & Benchmarks

#### Step A: Launch Gazebo Sim + Nav2
```bash
source /opt/ros/jazzy/setup.bash
export DISPLAY=:0
ros2 launch nav2_bringup tb3_simulation_launch.py headless:=False
```

#### Step B: Initialize AMCL Localization
```bash
python3 sim/sim_bringup.py
```

#### Step C: Run Phase 4 Evaluation Benchmark Suite
```bash
python3 evaluation/run_phase4_eval.py
```

---

## 📂 Project Repository Structure

```
vlm-object-nav/
├── LICENSE                            # Official MIT License file
├── README.md                          # Repository documentation & benchmark results
├── VLM_Object_Navigation_Project_Spec.md  # Core project specification & exit criteria
├── perception/
│   ├── goal_projection.py             # Pinhole back-projection & 3D map standoff calculation
│   ├── gt_perception_bridge.py        # Gazebo ground-truth perception bridge
│   ├── semantic_parser.py             # TF-IDF N-gram character vector similarity parser
│   ├── test_detector.py               # Standalone YOLO-World open-vocab perception evaluator
│   └── test_goal_projection.py        # Pinhole math & sensor noise sensitivity test suite
├── grounding_bridge/
│   ├── instruction_to_goal_node.py    # Main ROS 2 pipeline node (BasicNavigator)
│   └── test_phase3_pipeline.py        # Live end-to-end integration test runner
├── evaluation/
│   ├── test_instructions.yaml         # 12-instruction benchmark dataset
│   ├── grounding_eval.py              # Category 1 language parsing benchmark
│   ├── navigation_eval.py             # Category 2 live simulation navigation benchmark (12 trials)
│   └── run_phase4_eval.py             # Phase 4 benchmark orchestrator
├── sim/
│   └── sim_bringup.py                 # Simulation bringup utilities & initial pose setter
├── navigation/
│   └── nav2_params.yaml               # Nav2 navigation parameter configurations
└── docs/
    └── writeup.md                     # Technical portfolio writeup & architectural design doc
```

---

## 📜 License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for details.

Copyright (c) 2026 **Aditya Kapile**.
