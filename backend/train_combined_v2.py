"""
TRAIN — Ambulance Model with Truck Hard Negatives
==================================================
Same single class (ambulance) but now trained with
truck images as background → stops false positives on trucks.

Run AFTER add_truck_negatives.py:
    python train_combined_v2.py
"""

import os
import sys
import shutil
import torch
import yaml
import re
import glob

# ─────────────────────────────────────────────────────────────
DATASET_YAML = r"combined_dataset_v2\data.yaml"
RUN_NAME     = "ambulance_no_false_v1"
EPOCHS       = 40
IMG_SIZE     = 640
BATCH        = 10
LR0          = 0.001
FREEZE       = 10
WORKERS      = 0
# ─────────────────────────────────────────────────────────────


def find_best_model():
    candidates = [
        r"runs\detect\ambulance_combined_v1\weights\best.pt",
        r"runs\detect\ambulance_roboflow_v1\weights\best.pt",
        r"runs\detect\ambulance_v1\weights\best.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    for root, _, files in os.walk("runs"):
        for f in files:
            if f == "best.pt":
                return os.path.join(root, f)
    return "yolov8s.pt"


def main():
    from ultralytics import YOLO

    DEVICE = 0 if torch.cuda.is_available() else "cpu"

    print("="*58)
    print("  DTSR — AMBULANCE MODEL (Truck False Positive Fix)")
    print("="*58)
    print(f"  GPU : {'✅ CUDA' if DEVICE==0 else '⚠️  CPU'}")

    if not os.path.exists(DATASET_YAML):
        print(f"\n  ❌ Dataset not found: {DATASET_YAML}")
        print("     Run add_truck_negatives.py first.")
        sys.exit(1)

    with open(DATASET_YAML) as f:
        data = yaml.safe_load(f)

    def count(d):
        if not d or not os.path.exists(d): return 0
        return len(glob.glob(os.path.join(d,"*.jpg")) +
                   glob.glob(os.path.join(d,"*.png")))

    n_train = count(data.get("train",""))
    n_val   = count(data.get("val",""))

    print(f"\n  Dataset : {DATASET_YAML}")
    print(f"  Classes : {data.get('names')}  ← still ambulance only")
    print(f"  Train   : {n_train} images (includes truck negatives)")
    print(f"  Val     : {n_val} images")

    model_path = find_best_model()
    print(f"\n  Base model : {model_path}")

    old = os.path.join("runs", "detect", RUN_NAME)
    if os.path.exists(old):
        ans = input(f"\n  Old run exists. Delete & retrain? [y/n]: ").strip().lower()
        if ans == "y":
            shutil.rmtree(old)

    print(f"""
  Training strategy:
  ─────────────────────────────────────────────────
  • Ambulance images   → labeled (model detects these)
  • Truck images       → empty labels (model ignores these)
  • Model learns the DIFFERENCE between the two
  • Result: no more "truck = ambulance" false alerts
  ─────────────────────────────────────────────────
  Epochs : {EPOCHS}
  Batch  : {BATCH}
  Starting...
""")

    model = YOLO(model_path)
    model.train(
        data      = DATASET_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        device    = DEVICE,
        name      = RUN_NAME,
        workers   = WORKERS,
        lr0       = LR0,
        lrf       = 0.01,
        freeze    = FREEZE,
        patience  = 20,
        # Augmentation
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        fliplr=0.5, mosaic=0.7, mixup=0.1,
        degrees=5.0, translate=0.05, scale=0.4,
        copy_paste=0.15,
    )

    # ── Find best.pt ──────────────────────────────────────────
    best_pt = os.path.join("runs", "detect", RUN_NAME, "weights", "best.pt")
    if not os.path.exists(best_pt):
        for i in range(2, 15):
            alt = os.path.join("runs","detect",f"{RUN_NAME}{i}","weights","best.pt")
            if os.path.exists(alt): best_pt = alt; break

    if not os.path.exists(best_pt):
        print("❌ best.pt not found."); return

    # ── Evaluate ──────────────────────────────────────────────
    m = YOLO(best_pt).val(data=DATASET_YAML, device=DEVICE, workers=WORKERS, verbose=False)
    mAP50 = m.box.map50
    grade = (
        "✅ Excellent — deploy!"       if mAP50 >= 0.85 else
        "✅ Good"                      if mAP50 >= 0.70 else
        "⚠️  Okay — add more negatives" if mAP50 >= 0.55 else
        "❌ Poor"
    )

    print(f"""
{'='*58}
  RESULTS
{'='*58}
  mAP@50    : {mAP50:.3f}   {grade}
  mAP@50-95 : {m.box.map:.3f}
  Precision : {m.box.mp:.3f}   ← higher = fewer false positives on trucks
  Recall    : {m.box.mr:.3f}
  Model     : {os.path.abspath(best_pt)}
""")

    # ── Auto-update multicam_detection.py ─────────────────────
    det = "multicam_detection.py"
    if os.path.exists(det):
        content = open(det).read()
        new_path = os.path.abspath(best_pt)
        updated  = re.sub(
            r'(EXPERT_MODEL\s*=\s*r?"[^"]*")',
            f'EXPERT_MODEL = r"{new_path}"',
            content
        )
        if updated != content:
            open(det, "w").write(updated)
            print(f"  ✅ Auto-updated multicam_detection.py")
            print(f"     EXPERT_MODEL → {new_path}")
        else:
            print(f'  Manually set: EXPERT_MODEL = r"{new_path}"')

    print("\n  Restart multicam_detection.py. Truck false positives should be gone. ✅\n")


if __name__ == "__main__":
    main()