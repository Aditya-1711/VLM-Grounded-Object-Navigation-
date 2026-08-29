# Project Spec: VLM-Grounded Object Navigation (Nav2 + Open-Vocabulary Detection)

**Owner:** Aditya Kapile
**Goal:** A robot that takes a natural-language instruction ("go to the red chair"), uses a Vision-Language Model to find and localize that object in the camera feed, converts that into a navigation goal, and drives there using Nav2 — combining language grounding (VLM) with real robotics navigation tooling (SLAM + Nav2), as two cleanly separated, independently-debuggable systems.

---

## 1. Why this project

This is architecturally distinct from your VLA project in an important way: a VLA model directly outputs low-level robot actions from an image+instruction. A **VLM** here does something different — it understands *what* and *where* something is, and hands that off to a completely separate, battle-tested navigation stack (Nav2) to actually execute the movement. This is the dominant real-world pattern for "robot, go get that thing" tasks, is well-represented in current research and open-source robotics projects, and lets you demonstrate Nav2/SLAM fluency (the essential-tools gap) alongside your existing language-grounding experience from the VLA project, without redoing action-generation work.

It also gives you a clean, valuable debugging framing for the writeup: **language grounding failures and navigation failures are distinguishable and separately diagnosable** — if the robot goes to the wrong place, you can check "did the VLM point at the wrong object?" independently from "did Nav2 fail to plan/execute a path to a correctly-identified location?"

---

## 2. Success criteria

- A working pipeline: text instruction → VLM/open-vocabulary detector locates the named object in the current camera view → 3D/map-frame goal pose computed → Nav2 navigates there.
- A test suite of instructions across a simulated environment (Gazebo, with a TurtleBot3 or similar) with known object placements, so you can measure success rate the same rigorous way you did for the VLA project.
- Explicit separation and separate measurement of **grounding accuracy** (did the VLM correctly identify the right object and its location) vs. **navigation accuracy** (given a correct goal, did Nav2 actually get there) — this is the key methodological contribution, matching how the field itself frames the problem.
- Handling for the "target not currently visible" case — what happens when the named object isn't in view yet (requires exploration, or a documented failure mode) — don't gloss over this; it's a well-known open problem, and just documenting how you handle it is a legitimate contribution.

---

## 3. Technical approach

| Component | Tool |
|---|---|
| Simulation | Gazebo + TurtleBot3 (or continue with a ManiSkill3-adjacent setup if you'd rather stay in your existing toolchain, though Gazebo+TurtleBot3 is more standard for mobile navigation specifically) |
| Mapping/localization | SLAM Toolbox |
| Navigation | Nav2 (costmaps, planner, controller, behavior tree) — this is your primary "essential tools" credential in this project |
| Open-vocabulary grounding | Start with a lightweight, proven combo: an open-vocabulary detector (YOLO-World or Grounding-DINO) for "find object X" style grounding — cheaper and more reliable than a full generative VLM for this specific sub-task. A full VLM (e.g. a small Qwen-VL variant) is a reasonable upgrade path if the simpler detector's vocabulary coverage is too limited. |
| Goal computation | Project the detected 2D bounding box into 3D/map coordinates using depth (simulated depth camera) + known camera extrinsics, then send as a Nav2 goal pose |

Recommended starting point: **open-vocabulary detector, not a full VLM**, for the first working version — it's simpler, faster, and more reliable for "locate this specific object" than a general-purpose VLM, and several existing open-source projects (cited in research) use exactly this combination successfully. Upgrading to a full VLM afterward is a natural, well-scoped extension if you want richer instructions later (e.g. "go to the chair near the window" — spatial relations a simple detector can't handle).

---

## 4. Repo structure

```
vlm-object-nav/
├── README.md
├── sim/
│   ├── world.sdf                  # Gazebo world with known, labeled objects
│   └── robot_bringup_launch.py
├── perception/
│   ├── detector_node.py           # open-vocab detector wrapped as ROS2 node
│   └── goal_projection.py         # 2D detection -> 3D map-frame goal pose
├── navigation/
│   └── nav2_params.yaml
├── grounding_bridge/
│   └── instruction_to_goal_node.py   # ties detector output to Nav2 goal, handles "not visible" case
├── evaluation/
│   ├── test_instructions.yaml      # instruction + known ground-truth object location pairs
│   ├── grounding_eval.py           # measures detector accuracy independently
│   └── navigation_eval.py          # measures Nav2 success given a correct goal
└── docs/
    └── writeup.md
```

---

## 5. Phased build plan

### Phase 0 — Environment
- Set up Gazebo + TurtleBot3 + SLAM Toolbox + Nav2 — confirm the standard navigation demo works end-to-end (map, localize, send a manual Nav2 goal via RViz, robot arrives) before adding any language/vision layer. This is your known-working baseline, same principle as verifying the scripted baseline before touching the VLA policy.
- **Exit criteria:** manual Nav2 goal-setting in RViz works reliably in your sim world.

### Phase 1 — Object detection and grounding (language layer, tested in isolation)
- Get the open-vocabulary detector running on a static test image first — verify it can find a named object ("chair," "red box") before wiring it into the live pipeline.
- **Exit criteria:** given a test image and a text query, the detector reliably returns a correct bounding box — measured on a small hand-labeled test set, not just eyeballed once.

### Phase 2 — Goal projection
- Convert a 2D detection into a 3D map-frame goal pose using depth + camera extrinsics + the robot's current localized pose.
- **Exit criteria:** for a few known object placements, the computed goal pose is close to the object's actual known position (measure the error directly, don't just eyeball it).

### Phase 3 — Full pipeline integration
- Wire instruction → detection → goal projection → Nav2 goal dispatch into one working system.
- Handle the "object not currently visible" case explicitly — document the behavior (e.g. report failure clearly, or trigger a simple rotate-and-look exploration step) rather than let it fail silently.
- **Exit criteria:** end-to-end instruction-to-arrival works for at least a few object/location combinations in your test world.

### Phase 4 — Evaluation
- Run your instruction test set through the full pipeline. Measure and report SEPARATELY: grounding accuracy (correct object/location identified) and navigation success given correct grounding (did Nav2 get there). This separation is the methodological core of the project — don't collapse it into one end-to-end number only.
- **Exit criteria:** a results table broken out by failure type (grounding failure vs. navigation failure vs. full success), with example cases for each.

### Phase 5 — Writeup

---

## 6. Known pitfalls

- **Camera-to-map frame transforms are a common, frustrating source of silent bugs** — a goal pose computed in the wrong frame will send the robot confidently to the wrong place with no error message. Verify this specifically and early (Phase 2's exit criteria exists for this reason).
- **Open-vocabulary detectors have real vocabulary/description limits** — "the mug" works, "the mug on the left of the table" often doesn't without a real VLM's spatial reasoning. Know and document this boundary rather than being surprised by it.
- **The "object not visible" case is a known open research problem** (it's explicitly called out across multiple current papers/projects) — don't try to fully solve it; a simple, documented, honest fallback behavior is a legitimate scope boundary for a portfolio project.

---

## 7. CV bullet template (fill in after completion)

> **VLM-Grounded Object Navigation (Nav2, SLAM Toolbox, Open-Vocabulary Detection)**
> Built a language-grounded navigation pipeline combining open-vocabulary object detection with the full Nav2/SLAM navigation stack, converting natural-language instructions into executed navigation goals. Designed the evaluation to separately measure grounding accuracy vs. navigation execution accuracy, achieving [X]% end-to-end success with [Y]% attributable to grounding failures and [Z]% to navigation failures.
