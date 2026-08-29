import os
import shutil
import cv2
import torch
from ultralytics import YOLO

def log(msg=""):
    print(msg, flush=True)

def main():
    log("=" * 60)
    log(" DIAGNOSTIC SUITE: Gazebo 3D Perspective Image & Domain Gap Analysis")
    log("=" * 60)

    # Image paths
    artifact_img = "C:/Users/adity/.gemini/antigravity-ide/brain/8adb7592-4310-4a47-999f-45dd84fdb1ff/gazebo_sandbox_3d_1788018546284.jpg"
    wsl_artifact_img = "/mnt/c/Users/adity/.gemini/antigravity-ide/brain/8adb7592-4310-4a47-999f-45dd84fdb1ff/gazebo_sandbox_3d_1788018546284.jpg"
    
    test_img_path = "perception/test_images/gazebo_sandbox_3d.jpg"
    map_2d_img_path = "perception/test_images/gazebo_sandbox.png"

    # Copy 3D image to perception/test_images/
    if os.path.exists(artifact_img):
        shutil.copy(artifact_img, test_img_path)
    elif os.path.exists(wsl_artifact_img):
        shutil.copy(wsl_artifact_img, test_img_path)

    # 1. Image Resolution Check
    img_2d = cv2.imread(map_2d_img_path)
    img_3d = cv2.imread(test_img_path)

    log("\n[1. IMAGE RESOLUTION & CONTENT CHECK]")
    if img_2d is not None:
        log(f" -> Previous 'gazebo_sandbox.png': Resolution {img_2d.shape[1]}x{img_2d.shape[0]} px, Channels {img_2d.shape[2]}")
        log("    CONTENT DIAGNOSIS: 2D Matplotlib Map Occupancy Grid plot (text axes, blue circle marker, line boundary). NOT a 3D Gazebo sim camera snapshot!")
    if img_3d is not None:
        log(f" -> New 3D Perspective Gazebo Image: Resolution {img_3d.shape[1]}x{img_3d.shape[0]} px, Channels {img_3d.shape[2]}")
        log("    CONTENT DIAGNOSIS: Real 3D Gazebo simulator viewport with TurtleBot3 robot, cylindrical pillars, sandbox wall enclosure.")

    # Load YOLO-World model
    model = YOLO("yolov8s-worldv2.pt")
    device = 'cpu'

    # 2. Default Pretrained COCO Class Sanity Check on 3D Gazebo Image
    log("\n[2. SANITY CHECK: YOLO-World Default Pretrained Classes on 3D Gazebo Image]")
    # Re-instantiate default classes model without set_classes
    default_model = YOLO("yolov8s-worldv2.pt")
    res_default = default_model.predict(test_img_path, conf=0.10, imgsz=1024, device=device, verbose=False)[0]
    log(f" -> Default COCO Model Detections (conf >= 0.10, imgsz=1024): {len(res_default.boxes)}")
    for i, box in enumerate(res_default.boxes):
        cls_id = int(box.cls[0].item())
        cls_name = default_model.names[cls_id]
        conf = float(box.conf[0].item())
        xyxy = box.xyxy[0].tolist()
        log(f"    [{i+1}] Label: '{cls_name}' | Conf: {conf:.4f} | Box: [{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")

    # 3. Custom Open-Vocabulary Prompts on 3D Gazebo Image (Resolution 1024 vs Default)
    prompts = [
        {"name": "Standard Prompts", "queries": ["robot", "pillar", "cylinder", "box"], "conf": 0.15},
        {"name": "Descriptive Prompts", "queries": ["small gray robot", "black cylinder", "gray pillar", "octagonal wall"], "conf": 0.10}
    ]

    log("\n[3. OPEN-VOCABULARY DETECTIONS ON REAL 3D GAZEBO SCENE]")
    for p in prompts:
        log(f"\n --- Testing {p['name']}: {p['queries']} (Conf >= {p['conf']}) ---")
        model.set_classes(p["queries"])
        res = model.predict(test_img_path, conf=p["conf"], imgsz=1024, device=device, verbose=False)[0]
        log(f" -> Detections Found: {len(res.boxes)}")
        for i, box in enumerate(res.boxes):
            cls_id = int(box.cls[0].item())
            cls_name = p["queries"][cls_id]
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()
            log(f"    [{i+1}] Label: '{cls_name}' | Conf: {conf:.4f} | Box: [{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")

        # Save annotated image
        out_annotated = res.plot()
        out_file = f"perception/test_results/gazebo_3d_{p['name'].replace(' ', '_').lower()}.jpg"
        cv2.imwrite(out_file, out_annotated)
        log(f"    Saved annotated result to: {out_file}")

    log("\n" + "=" * 60)
    log(" Diagnostic Run Complete!")
    log("=" * 60)

if __name__ == '__main__':
    main()
