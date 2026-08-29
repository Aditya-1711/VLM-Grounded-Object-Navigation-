import os
import sys
import cv2
import torch
import numpy as np
from ultralytics import YOLO

def log(msg=""):
    print(msg, flush=True)

def main():
    log("=" * 60)
    log(" PHASE 1: Standalone Open-Vocabulary Detector (YOLO-World)")
    log("=" * 60)

    device = 'cpu'
    log(f"Using compute device: {device}")

    # Load YOLO-World model
    model_name = "yolov8s-worldv2.pt"
    log(f"Loading open-vocabulary model: {model_name}...")
    model = YOLO(model_name)

    test_images_dir = "perception/test_images"
    output_results_dir = "perception/test_results"
    artifact_dir = "/mnt/c/Users/adity/.gemini/antigravity-ide/brain/8adb7592-4310-4a47-999f-45dd84fdb1ff"

    os.makedirs(output_results_dir, exist_ok=True)

    # Define test suite with official 3D perspective Gazebo image
    test_cases = [
        {
            "id": 1,
            "name": "Gazebo Sim (3D Perspective View) - Robot & Pillar Detection",
            "image": os.path.join(test_images_dir, "gazebo_sandbox_3d.jpg"),
            "queries": ["small gray robot", "black cylinder", "gray pillar", "octagonal wall"],
            "conf_thresh": 0.10,
            "imgsz": 1024,
            "is_negative": False
        },
        {
            "id": 2,
            "name": "Indoor Office - Chair & Desk Detection",
            "image": os.path.join(test_images_dir, "office_room.jpg"),
            "queries": ["chair", "desk", "monitor", "plant"],
            "conf_thresh": 0.25,
            "imgsz": 640,
            "is_negative": False
        },
        {
            "id": 3,
            "name": "Negative Control - Non-existent Object (Airplane in Office)",
            "image": os.path.join(test_images_dir, "office_room.jpg"),
            "queries": ["airplane", "helicopter", "submarine"],
            "conf_thresh": 0.25,
            "imgsz": 640,
            "is_negative": True
        }
    ]

    for tc in test_cases:
        log("\n" + "-" * 60)
        log(f"TEST CASE {tc['id']}: {tc['name']}")
        log(f"Image: {tc['image']}")
        log(f"Text Prompt Queries: {tc['queries']}")
        log(f"Target Confidence Threshold: {tc['conf_thresh']}")
        log(f"Inference Image Resolution: {tc['imgsz']} px")
        log("-" * 60)

        # Set custom open-vocabulary classes for YOLO-World
        model.set_classes(tc["queries"])

        # Run inference at target confidence threshold
        results = model.predict(tc["image"], conf=tc["conf_thresh"], imgsz=tc["imgsz"], device=device, verbose=False)[0]

        boxes = results.boxes
        if len(boxes) > 0:
            log(f"STATUS: {len(boxes)} Detections PASSED threshold ({tc['conf_thresh']}):")
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0].item())
                cls_name = tc["queries"][cls_id] if cls_id < len(tc["queries"]) else str(cls_id)
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()
                log(f"  [{i+1}] Label: '{cls_name}' | Conf: {conf:.4f} | Box [x1, y1, x2, y2]: [{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")
        else:
            log(f"STATUS: NO Detections passed target threshold ({tc['conf_thresh']}).")

        # Perform raw proposal audit if negative control or empty detections
        if len(boxes) == 0 or tc["is_negative"]:
            log("\n  [Raw Proposal Detailed Audit]:")
            raw_results = model.predict(tc["image"], conf=0.0001, imgsz=tc["imgsz"], device=device, verbose=False)[0]
            raw_boxes = raw_results.boxes
            if len(raw_boxes) > 0:
                top_idx = int(torch.argmax(raw_boxes.conf).item())
                top_box = raw_boxes[top_idx]
                top_cls_id = int(top_box.cls[0].item())
                top_cls_name = tc["queries"][top_cls_id]
                top_conf = float(top_box.conf[0].item())
                top_xyxy = top_box.xyxy[0].tolist()
                log(f"  -> Highest Confidence Proposal Considered:")
                log(f"     Candidate Label: '{top_cls_name}'")
                log(f"     Max Candidate Score: {top_conf:.6f} vs Required Threshold {tc['conf_thresh']}")
                log(f"     Candidate Box [x1, y1, x2, y2]: [{top_xyxy[0]:.1f}, {top_xyxy[1]:.1f}, {top_xyxy[2]:.1f}, {top_xyxy[3]:.1f}]")

        # Plot annotated bounding box image
        annotated_img = results.plot()

        out_name = f"phase1_test{tc['id']}_output.jpg"
        out_local_path = os.path.join(output_results_dir, out_name)
        out_artifact_path = os.path.join(artifact_dir, out_name)

        cv2.imwrite(out_local_path, annotated_img)
        cv2.imwrite(out_artifact_path, annotated_img)
        log(f"\nSaved annotated visual evidence to:\n  - Local: {out_local_path}\n  - Artifact: {out_artifact_path}")

    log("\n" + "=" * 60)
    log(" Phase 1 Open-Vocabulary Detector Suite Completed Successfully!")
    log("=" * 60)

if __name__ == '__main__':
    main()
