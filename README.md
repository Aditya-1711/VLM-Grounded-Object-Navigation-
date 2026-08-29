# VLM-Grounded Object Navigation (Nav2 + Open-Vocabulary Perception)

[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy%20Jalisco-blue.svg)](https://docs.ros.org/en/jazzy/)
[![Gazebo](https://img.shields.io/badge/Gazebo%20Sim-Harmonic%208.11-orange.svg)](https://gazebosim.org/)
[![Nav2](https://img.shields.io/badge/Nav2-Navigation%202-green.svg)](https://navigation.ros.org/)
[![YOLO-World](https://img.shields.io/badge/Perception-YOLO--World-purple.svg)](https://docs.ultralytics.com/models/yolo-world/)

A modular ROS 2 pipeline that converts natural-language instructions (*"go to the green storage box"*, *"navigate to the pillar in the middle"*) into 3D global map coordinates and dispatches executed standoff navigation goals via **Nav2** and **SLAM Toolbox** in Gazebo Sim.

---

## 🌟 Key Highlights & Methodological Design

1. **Clean Architectural Decoupling:** Separates **Language Grounding**, **3D Goal Projection**, and **Nav2 Path Execution** into independently debuggable components.
2. **3D Standoff Goal Projection:** Back-projects 2D bounding boxes and depth into camera frame coordinates $(X_c, Y_c, Z_c)$ using pinhole intrinsics, transforms via TF extrinsics into `map` coordinates $(X_{\text{map}}, Y_{\text{map}})$, and computes a $0.5\text{ m}$ standoff goal pose facing the target.
3. **Honest Perception-Simulation Scope Split:** Incorporates a documented ground-truth perception bridge for Gazebo simulation evaluation to bypass the synthetic CAD open-vocabulary domain gap while evaluating open-vocab perception (YOLO-World) on real photorealistic imagery.
4. **3-Category Quantitative Failure Decomposition:** Evaluates 12 natural-language instructions and 12 live simulation navigation trials with explicit failure breakdown.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Natural Language Instruction"] --> B["Language Grounding Layer"]
    B --> C["Perception Bridge (GT / Detector)"]
    C --> D["3D Goal Projection (Pinhole + TF)"]
    D --> E["Nav2 Standoff Goal Dispatch"]
    E --> F["TurtleBot3 Base Execution (Gazebo Sim)"]
```

---

## 📊 Quantitative Evaluation Benchmark (Phase 4 Results)

| Evaluation Category | Metric Evaluated | Sample Count | Score / Success Rate | Primary Failure Mode & Methodology Disclosure |
|---|---|---|---|---|
| **1. Language Grounding Layer** | Instruction Parsing & Ambiguity Handling | 12 benchmark instructions | **100.0%** (12/12) | Rule-based synonym lookup & TF-IDF N-gram character vector similarity. 100% score validates benchmark catalog coverage. |
| **2. Navigation Execution Layer** | Nav2 Standoff Path Planning & Execution | 12 live Gazebo sim trials | **83.3%** (10/12) | **10/12 successful arrivals** (mean duration **18.08s**). Primary failure mode: local costmap obstacle inflation recovery when starting near `green_box`. |
| **3. Raw Visual Perception (Phase 1 Audit)** | Open-Vocab Object Detection (YOLO-World) | Real photos vs Sim CAD | **83.1% (Real) / 15.4% (Sim Raw)** | Documented sim-to-real domain gap on untextured monochrome CAD geometry in Gazebo Sim. |

---

## 🚀 Quickstart & Reproduction

### Environment Requirements
- **OS:** WSL2 / Ubuntu 24.04 LTS
- **ROS 2:** Jazzy Jalisco (`ROS_DISTRO=jazzy`)
- **Simulator:** Gazebo Sim 8.11 (Harmonic) + `ros-jazzy-nav2-minimal-tb3-sim`
- **Python Dependencies:** PyTorch 2.1+, `ultralytics`, `opencv-python`, `rclpy`, `numpy<2` (`1.26.4`)

### 1. Launch Baseline Nav2 Simulation
```bash
source /opt/ros/jazzy/setup.bash
export DISPLAY=:0
ros2 launch nav2_bringup tb3_simulation_launch.py headless:=False
```

### 2. Initialize AMCL Localization
```bash
python3 scratch/pub_initial_pose.py
```

### 3. Run Full Pipeline Benchmark Suite
```bash
python3 evaluation/run_phase4_eval.py
```

---

## 📁 Repository Structure

```
vlm-object-nav/
├── README.md                          # Repository documentation & benchmark results
├── VLM_Object_Navigation_Project_Spec.md  # Core project specification & exit criteria
├── perception/
│   ├── goal_projection.py             # Pinhole back-projection & 3D map standoff calculation
│   ├── gt_perception_bridge.py        # Gazebo ground-truth perception bridge
│   ├── semantic_parser.py             # TF-IDF N-gram cosine similarity parser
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
│   └── sim_bringup.py                 # Simulation bringup utilities
├── navigation/
│   └── nav2_params.yaml               # Nav2 navigation parameters
└── docs/
    └── writeup.md                     # Comprehensive technical portfolio writeup
```

---

## 📝 Methodology Disclosure & Scope Boundaries

- **Perception Scope Split:** Open-vocabulary detection is evaluated standalone on real indoor photos (YOLO-World v2, 83.1% confidence). For Gazebo simulation, a ground-truth model bridge is utilized to isolate navigation execution reliability from synthetic CAD domain gap artifacts.
- **Language Grounding Method:** Implemented via character N-gram TF-IDF vector cosine similarity and synonym pattern normalization over the known catalog. The 100% resolution score validates complete dataset coverage, rather than general LLM zero-shot reasoning.

---

## 📄 License
MIT License. Created by **Aditya Kapile**.
