import os
import shutil
import cv2
import torch
from ultralytics import YOLO

def log(msg=""):
    print(msg, flush=True)

def main():
    log("=" * 70)
    log(" RIGOROUS DIAGNOSTIC: GAZEBO DOMAIN NEGATIVE CONTROL & REPRODUCIBILITY")
    log("=" * 70)

    device = 'cpu'

    # Setup Image Paths
    view1_img = "perception/test_images/gazebo_sandbox_3d.jpg"
    
    artifact_view2 = "C:/Users/adity/.gemini/antigravity-ide/brain/8adb7592-4310-4a47-999f-45dd84fdb1ff/gazebo_sandbox_3d_view2_1788018773173.jpg"
    wsl_artifact_view2 = "/mnt/c/Users/adity/.gemini/antigravity-ide/brain/8adb7592-4310-4a47-999f-45dd84fdb1ff/gazebo_sandbox_3d_view2_1788018773173.jpg"
    view2_img = "perception/test_images/gazebo_sandbox_3d_view2.jpg"

    if os.path.exists(artifact_view2):
        shutil.copy(artifact_view2, view2_img)
    elif os.path.exists(wsl_artifact_view2):
        shutil.copy(wsl_artifact_view2, view2_img)

    # Load YOLO-World model
    log("Loading model: yolov8s-worldv2.pt...")
    model = YOLO("yolov8s-worldv2.pt")

    # ----------------------------------------------------------------------
    # PART 1: GAZEBO DOMAIN NEGATIVE CONTROL (VIEWPOINT 1)
    # ----------------------------------------------------------------------
    log("\n" + "=" * 70)
    log(" PART 1: NEGATIVE CONTROL ON GAZEBO VIEWPOINT 1 (gazebo_sandbox_3d.jpg)")
    log("=" * 70)

    absent_queries = ["elephant", "bicycle", "red car", "human face", "airplane", "sofa"]
    log(f"Absent Target Object Prompts: {absent_queries}")
    log("Evaluating raw candidate confidence scores (Threshold conf=0.0001, imgsz=1024)...")

    model.set_classes(absent_queries)
    res_neg1 = model.predict(view1_img, conf=0.0001, imgsz=1024, device=device, verbose=False)[0]

    boxes_neg1 = res_neg1.boxes
    log(f"\nRaw Candidate Proposals Returned: {len(boxes_neg1)}")
    if len(boxes_neg1) > 0:
        top_idx = int(torch.argmax(boxes_neg1.conf).item())
        top_box = boxes_neg1[top_idx]
        top_cls_id = int(top_box.cls[0].item())
        top_cls_name = absent_queries[top_cls_id]
        top_conf = float(top_box.conf[0].item())
        top_xyxy = top_box.xyxy[0].tolist()

        log(f" -> HIGHEST CONFIDENCE ABSENT OBJECT PROPOSAL:")
        log(f"    Label: '{top_cls_name}'")
        log(f"    Raw Confidence Score: {top_conf:.6f}")
        log(f"    Bounding Box [x1, y1, x2, y2]: [{top_xyxy[0]:.1f}, {top_xyxy[1]:.1f}, {top_xyxy[2]:.1f}, {top_xyxy[3]:.1f}]")
        
        # Rank top 5 absent scores
        sorted_indices = torch.argsort(boxes_neg1.conf, descending=True)[:5]
        log("\n -> Top 5 Candidate Absent Proposal Scores:")
        for rank, idx in enumerate(sorted_indices):
            b = boxes_neg1[int(idx.item())]
            c_id = int(b.cls[0].item())
            c_name = absent_queries[c_id]
            c_score = float(b.conf[0].item())
            log(f"    [{rank+1}] '{c_name}': score = {c_score:.6f}")

    # ----------------------------------------------------------------------
    # PART 2: REPRODUCIBILITY & MULTI-VIEWPOINT EVALUATION (VIEWPOINT 2)
    # ----------------------------------------------------------------------
    log("\n" + "=" * 70)
    log(" PART 2: REPRODUCIBILITY ON SECOND VIEWPOINT (gazebo_sandbox_3d_view2.jpg)")
    log("=" * 70)

    present_queries = ["small gray robot", "black cylinder", "gray pillar", "octagonal wall"]
    log(f"True-Positive Target Prompts: {present_queries}")

    model.set_classes(present_queries)
    res_pos2 = model.predict(view2_img, conf=0.05, imgsz=1024, device=device, verbose=False)[0]

    log(f"\n -> Viewpoint 2 Detections (conf >= 0.05, imgsz=1024): {len(res_pos2.boxes)}")
    for i, box in enumerate(res_pos2.boxes):
        cls_id = int(box.cls[0].item())
        cls_name = present_queries[cls_id]
        conf = float(box.conf[0].item())
        xyxy = box.xyxy[0].tolist()
        log(f"    [{i+1}] Label: '{cls_name}' | Conf: {conf:.4f} | Box: [{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]")

    # Save annotated visual
    annotated_view2 = res_pos2.plot()
    out_v2_path = "perception/test_results/gazebo_view2_detections.jpg"
    cv2.imwrite(out_v2_path, annotated_view2)
    log(f"Saved Viewpoint 2 annotated image to: {out_v2_path}")

    # Negative control on Viewpoint 2
    log("\n -> Negative Control on Viewpoint 2 (Absent Queries)...")
    model.set_classes(absent_queries)
    res_neg2 = model.predict(view2_img, conf=0.0001, imgsz=1024, device=device, verbose=False)[0]
    boxes_neg2 = res_neg2.boxes
    if len(boxes_neg2) > 0:
        top_idx2 = int(torch.argmax(boxes_neg2.conf).item())
        top_box2 = boxes_neg2[top_idx2]
        top_cls_id2 = int(top_box2.cls[0].item())
        top_cls_name2 = absent_queries[top_cls_id2]
        top_conf2 = float(top_box2.conf[0].item())
        log(f"    Viewpoint 2 Max Absent Object Score: '{top_cls_name2}' = {top_conf2:.6f}")

    # ----------------------------------------------------------------------
    # PART 3: SIGNAL-TO-NOISE MARGIN COMPARISON & DECISION SUMMARY
    # ----------------------------------------------------------------------
    log("\n" + "=" * 70)
    log(" SUMMARY & SIGNAL-TO-NOISE MARGIN ANALYSIS")
    log("=" * 70)
    log(f" Viewpoint 1 True-Positive Score ('black cylinder'): 0.153900")
    if 'top_conf' in locals():
        log(f" Viewpoint 1 Max Absent-Control Score ('{top_cls_name}'): {top_conf:.6f}")
        margin1 = 0.1539 - top_conf
        log(f" -> Viewpoint 1 Signal-to-Noise Delta (True - Absent): {margin1:.6f}")

    if 'top_conf2' in locals():
        log(f" Viewpoint 2 Max Absent-Control Score ('{top_cls_name2}'): {top_conf2:.6f}")

    log("=" * 70)

if __name__ == '__main__':
    main()
