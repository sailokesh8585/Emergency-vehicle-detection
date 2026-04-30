"""
STEP 2 — Download from Roboflow + Fine-tune Model
==================================================
Pulls your labeled dataset straight from Roboflow,
then fine-tunes the existing ambulance model on it.

DATASET DETAILS (pre-filled):
  Source    : https://universe.roboflow.com/vijayawada-annotation-data/ambulance-detection-lqq9n/dataset/5
  Workspace : vijayawada-annotation-data
  Project   : ambulance-detection-lqq9n
  Version   : 5  (3857 images, Vijayawada ambulances, YOLOv8 ready)
  Labels    : ambulance

  YOU ONLY NEED TO:
  1. Go to roboflow.com → top-right avatar → Settings → Roboflow API
  2. Copy your Personal API Key
  3. Paste it as RF_API_KEY below

Run:
    python step2_train_from_roboflow.py
"""

import os
import sys
import shutil
import torch
import yaml

# ══════════════════════════════════════════════
# ▶▶  ONLY CHANGE YOUR API KEY BELOW  ◀◀
# ══════════════════════════════════════════════
RF_API_KEY   = "J5Y6Q9cKcR1IfA9WJpac"      # roboflow.com → top-right avatar → Settings → Roboflow API
RF_WORKSPACE = "vijayawada-annotation-data"   # ✅ pre-filled from dataset link
RF_PROJECT   = "ambulance-detection-lqq9n"    # ✅ pre-filled from dataset link
RF_VERSION   = 5                              # ✅ v5 — 3857 images, best version
# ══════════════════════════════════════════════

# Existing model to fine-tune from
PRETRAINED   = r"runs\detect\ambulance_v1\weights\best.pt"
RUN_NAME     = "ambulance_roboflow_v1"

# Training config
EPOCHS   = 50
IMG_SIZE = 640
BATCH    = 12       # 3857 images — 12 fits in 6GB VRAM fine
LR0      = 0.001    # low LR for fine-tuning
FREEZE   = 10       # freeze first 10 backbone layers
WORKERS  = 0        # Windows: must stay 0


# ─────────────────────────────────────────────
def main():
    from ultralytics import YOLO

    DEVICE = 0 if torch.cuda.is_available() else 'cpu'

    print("=" * 58)
    print("  ROBOFLOW → FINE-TUNE PIPELINE")
    print("=" * 58)
    print(f"  GPU    : {'✅ CUDA' if DEVICE == 0 else '⚠️  CPU (slow)'}")

    # ── Validate config ────────────────────────────────────────
    if "YOUR_API_KEY" in RF_API_KEY or len(RF_API_KEY) < 10:
        print("""
  ❌ API key not set.

  Steps:
    1. Go to roboflow.com
    2. Click your avatar (top-right) → Settings → Roboflow API
    3. Copy your Personal API Key
    4. Replace "YOUR_API_KEY_HERE" in this script with it

  Everything else is already pre-filled.
""")
        sys.exit(1)

    # ── Download from Roboflow ─────────────────────────────────
    print(f"\n  Downloading from Roboflow...")
    print(f"  Workspace : {RF_WORKSPACE}")
    print(f"  Project   : {RF_PROJECT}")
    print(f"  Version   : {RF_VERSION}\n")

    try:
        from roboflow import Roboflow
    except ImportError:
        print("  Installing roboflow...")
        os.system(f"{sys.executable} -m pip install roboflow --quiet")
        from roboflow import Roboflow

    rf      = Roboflow(api_key=RF_API_KEY)
    project = rf.workspace(RF_WORKSPACE).project(RF_PROJECT)
    dataset = project.version(RF_VERSION).download("yolov8")

    dataset_path = dataset.location
    yaml_path    = os.path.join(dataset_path, "data.yaml")

    print(f"\n  ✅ Downloaded to: {dataset_path}")

    # ── Fix data.yaml paths (Roboflow sometimes uses relative paths
    #    that break when running from a different cwd) ──────────
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    data["path"] = dataset_path
    # Ensure train/val point to correct subfolders
    for key in ("train", "val", "test"):
        if key in data:
            rel = data[key]
            # If it's already absolute leave it alone
            if not os.path.isabs(rel):
                candidate = os.path.join(dataset_path, rel)
                if os.path.exists(candidate):
                    data[key] = candidate
                else:
                    # Try common Roboflow folder patterns
                    for pattern in [rel, f"images/{key}", key]:
                        p = os.path.join(dataset_path, pattern)
                        if os.path.exists(p):
                            data[key] = p
                            break

    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    # ── Count images ──────────────────────────────────────────
    def count_imgs(d):
        if not d or not os.path.exists(d): return 0
        return len([f for f in os.listdir(d)
                    if f.lower().endswith(('.jpg','.jpeg','.png'))])

    n_train = count_imgs(data.get("train", ""))
    n_val   = count_imgs(data.get("val",   ""))
    classes = data.get("names", [])

    print(f"\n  Classes  : {classes}")
    print(f"  Train    : {n_train} images  {'✅' if n_train >= 50 else '⚠️  low'}")
    print(f"  Val      : {n_val} images  {'✅' if n_val >= 10 else '⚠️  low'}")

    if n_train < 10:
        print("\n  ❌ Too few images. Label more on Roboflow then re-export.")
        sys.exit(1)

    if n_train < 80:
        print("\n  ⚠️  Fewer than 80 training images.")
        print("     Consider labeling more for better accuracy.")
        ans = input("  Continue anyway? [y/n]: ").strip().lower()
        if ans != 'y':
            sys.exit(0)

    # ── Find pretrained model ──────────────────────────────────
    model_path = PRETRAINED
    if not os.path.exists(model_path):
        # Search for any best.pt in runs/
        for root, _, files in os.walk("runs"):
            for f in files:
                if f == "best.pt":
                    model_path = os.path.join(root, f)
                    print(f"  Found model: {model_path}")
                    break
            else:
                continue
            break

    if not os.path.exists(model_path):
        print(f"\n  ⚠️  Pretrained model not found: {PRETRAINED}")
        print("  Falling back to base yolov8s.pt (trains from scratch — slower)")
        model_path = "yolov8s.pt"

    # ── Clean old run ─────────────────────────────────────────
    old_run = os.path.join("runs", "detect", RUN_NAME)
    if os.path.exists(old_run):
        print(f"\n  Old run found: {old_run}")
        ans = input("  Delete and retrain? [y/n]: ").strip().lower()
        if ans == 'y':
            shutil.rmtree(old_run)

    # ── Fine-tune ─────────────────────────────────────────────
    print(f"""
{'='*58}
  FINE-TUNING
{'='*58}
  Base model : {model_path}
  Dataset    : {dataset_path}
  Classes    : {classes}
  Epochs     : {EPOCHS}
  Freeze     : first {FREEZE} backbone layers
  LR         : {LR0}  (fine-tune rate)

  This adapts the model to YOUR camera footage.
  Watch mAP50 — aim for 0.80+
""")

    model = YOLO(model_path)

    model.train(
        data      = yaml_path,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH,
        device    = DEVICE,
        name      = RUN_NAME,
        workers   = WORKERS,
        lr0       = LR0,
        lrf       = 0.01,
        freeze    = FREEZE,
        patience  = 15,

        # Augmentation
        hsv_h     = 0.015,
        hsv_s     = 0.5,
        hsv_v     = 0.4,
        fliplr    = 0.5,
        mosaic    = 0.5,
        mixup     = 0.0,
        degrees   = 5.0,
        translate = 0.05,
        scale     = 0.4,
        copy_paste= 0.1,
    )

    # ── Evaluate ──────────────────────────────────────────────
    best_pt = os.path.join("runs", "detect", RUN_NAME, "weights", "best.pt")
    if not os.path.exists(best_pt):
        for i in range(2, 15):
            alt = os.path.join("runs", "detect", f"{RUN_NAME}{i}", "weights", "best.pt")
            if os.path.exists(alt):
                best_pt = alt; break

    if not os.path.exists(best_pt):
        print("❌ best.pt not found. Training may have crashed."); return

    print(f"\n  Evaluating...")
    m = YOLO(best_pt).val(data=yaml_path, device=DEVICE, workers=WORKERS, verbose=False)

    mAP50   = m.box.map50
    mAP5095 = m.box.map
    prec    = m.box.mp
    rec     = m.box.mr

    grade = (
        "✅ Excellent — deploy now!"      if mAP50 >= 0.85 else
        "✅ Good — should work well."     if mAP50 >= 0.70 else
        "⚠️  Okay — label more images."   if mAP50 >= 0.55 else
        "❌ Poor — need more labeled data."
    )

    print(f"""
{'='*58}
  RESULTS
{'='*58}
  mAP@50    : {mAP50:.3f}   {grade}
  mAP@50-95 : {mAP5095:.3f}
  Precision : {prec:.3f}
  Recall    : {rec:.3f}

  Best model: {os.path.abspath(best_pt)}
""")

    # ── Auto-update multicam_detection.py ─────────────────────
    det_file = "multicam_detection.py"
    if os.path.exists(det_file):
        import re
        content = open(det_file).read()
        new_path = os.path.abspath(best_pt)
        updated = re.sub(
            r'(EXPERT_MODEL\s*=\s*r?"[^"]*")',
            f'EXPERT_MODEL = r"{new_path}"',
            content
        )
        if updated != content:
            open(det_file, "w").write(updated)
            print(f"  ✅ Auto-updated multicam_detection.py")
            print(f"     EXPERT_MODEL → {new_path}")
        else:
            print(f"  ⚠️  Manually update multicam_detection.py:")
            print(f'     EXPERT_MODEL = r"{new_path}"')
    else:
        print(f"  Update multicam_detection.py:")
        print(f'     EXPERT_MODEL = r"{os.path.abspath(best_pt)}"')

    print(f"""
  DONE ✅
  Restart multicam_detection.py to use the new model.
{'='*58}
""")


if __name__ == "__main__":
    main()