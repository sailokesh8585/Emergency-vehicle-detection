"""
TRAIN ON COMBINED DATASET
==========================
Fine-tunes from your best existing model using
the merged dataset (original + Roboflow Vijayawada).

Run AFTER merge_datasets.py:
    python train_combined.py
"""

import os
import sys
import shutil
import torch
import yaml
import re

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
DATASET_YAML  = r"combined_dataset\data.yaml"
RUN_NAME      = "ambulance_combined_v1"
EPOCHS        = 80       # more epochs since dataset is larger now
IMG_SIZE      = 640
BATCH         = 12
LR0           = 0.001
FREEZE        = 10
WORKERS       = 0        # Windows: must be 0
# ─────────────────────────────────────────────────────────────

def find_best_model():
    """Find the best existing trained model."""
    candidates = [
        r"runs\detect\ambulance_roboflow_v1\weights\best.pt",
        r"runs\detect\ambulance_v1\weights\best.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # Walk runs/ folder
    for root, _, files in os.walk("runs"):
        for f in files:
            if f == "best.pt":
                return os.path.join(root, f)
    return "yolov8s.pt"   # fallback to base model

def main():
    from ultralytics import YOLO

    DEVICE = 0 if torch.cuda.is_available() else "cpu"

    print("="*58)
    print("  DTSR — TRAIN ON COMBINED DATASET")
    print("="*58)
    print(f"  GPU : {'✅ CUDA' if DEVICE==0 else '⚠️  CPU'}")

    if not os.path.exists(DATASET_YAML):
        print(f"\n  ❌ Combined dataset not found: {DATASET_YAML}")
        print("     Run merge_datasets.py first.")
        sys.exit(1)

    with open(DATASET_YAML) as f:
        data = yaml.safe_load(f)

    import glob
    def count(d):
        return len(glob.glob(os.path.join(d,"*.jpg")) +
                   glob.glob(os.path.join(d,"*.png")))

    n_train = count(data.get("train",""))
    n_val   = count(data.get("val",""))

    print(f"\n  Dataset  : {DATASET_YAML}")
    print(f"  Classes  : {data.get('names')}")
    print(f"  Train    : {n_train} images")
    print(f"  Val      : {n_val} images")

    model_path = find_best_model()
    print(f"\n  Base model : {model_path}")

    old = os.path.join("runs","detect",RUN_NAME)
    if os.path.exists(old):
        ans = input(f"\n  Old run exists. Delete & retrain? [y/n]: ").strip().lower()
        if ans == "y": shutil.rmtree(old)

    print(f"""
  Starting training...
  Epochs : {EPOCHS}
  Batch  : {BATCH}
  Freeze : {FREEZE} backbone layers

  Both datasets combined → better generalization.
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
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        fliplr=0.5, mosaic=0.7, mixup=0.1,
        degrees=5.0, translate=0.05, scale=0.4,
        copy_paste=0.1,
    )

    # ── Evaluate ──────────────────────────────────────────────
    best_pt = os.path.join("runs","detect",RUN_NAME,"weights","best.pt")
    if not os.path.exists(best_pt):
        for i in range(2, 15):
            alt = os.path.join("runs","detect",f"{RUN_NAME}{i}","weights","best.pt")
            if os.path.exists(alt): best_pt=alt; break

    if not os.path.exists(best_pt):
        print("❌ best.pt not found."); return

    m = YOLO(best_pt).val(data=DATASET_YAML, device=DEVICE, workers=WORKERS, verbose=False)

    mAP50 = m.box.map50
    grade = (
        "✅ Excellent — deploy now!"    if mAP50>=0.85 else
        "✅ Good"                       if mAP50>=0.70 else
        "⚠️  Okay — label more data"    if mAP50>=0.55 else
        "❌ Poor"
    )

    print(f"""
{'='*58}
  RESULTS
{'='*58}
  mAP@50    : {mAP50:.3f}   {grade}
  mAP@50-95 : {m.box.map:.3f}
  Precision : {m.box.mp:.3f}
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
            open(det,"w").write(updated)
            print(f"  ✅ Auto-updated multicam_detection.py")
            print(f"     EXPERT_MODEL → {new_path}")
        else:
            print(f"  Manually set in multicam_detection.py:")
            print(f'     EXPERT_MODEL = r"{new_path}"')

    print("\n  Restart multicam_detection.py to use the new model. ✅\n")

if __name__ == "__main__":
    main()