"""
Quick fix — finds the actual folder structure and patches data.yaml,
then launches training directly.

Run:
    python fix_paths.py
"""

import os, sys, yaml, shutil, glob, torch

# ─── same config as step2 ───────────────────────────────────
DATASET_PATH = r"C:\Users\sailo\DTSR\backend\Ambulance-detection-5"
PRETRAINED   = r"runs\detect\ambulance_v1\weights\best.pt"
RUN_NAME     = "ambulance_roboflow_v1"
EPOCHS       = 50
IMG_SIZE     = 640
BATCH        = 12
LR0          = 0.001
FREEZE       = 10
WORKERS      = 0
# ────────────────────────────────────────────────────────────

def find_img_dirs(base):
    """Walk the downloaded folder and find train/val image directories."""
    results = {}
    for split in ["train", "valid", "val", "test"]:
        # Common Roboflow patterns
        candidates = [
            os.path.join(base, split, "images"),
            os.path.join(base, "images", split),
            os.path.join(base, split),
        ]
        for c in candidates:
            if os.path.isdir(c):
                imgs = glob.glob(os.path.join(c,"*.jpg")) + \
                       glob.glob(os.path.join(c,"*.png")) + \
                       glob.glob(os.path.join(c,"*.jpeg"))
                if imgs:
                    results[split] = c
                    break
    return results

def find_lbl_dirs(base):
    results = {}
    for split in ["train", "valid", "val", "test"]:
        candidates = [
            os.path.join(base, split, "labels"),
            os.path.join(base, "labels", split),
        ]
        for c in candidates:
            if os.path.isdir(c):
                results[split] = c
                break
    return results

def main():
    from ultralytics import YOLO

    DEVICE = 0 if torch.cuda.is_available() else "cpu"

    print("="*55)
    print("  DTSR — PATH FIX + TRAIN")
    print("="*55)

    if not os.path.isdir(DATASET_PATH):
        print(f"❌ Dataset folder not found: {DATASET_PATH}")
        sys.exit(1)

    # ── Discover actual folder structure ──────────────────
    print(f"\n  Scanning: {DATASET_PATH}")
    img_dirs = find_img_dirs(DATASET_PATH)
    lbl_dirs = find_lbl_dirs(DATASET_PATH)

    print("\n  Found image dirs:")
    for k,v in img_dirs.items():
        n = len(glob.glob(os.path.join(v,"*.jpg")) +
                glob.glob(os.path.join(v,"*.png")))
        print(f"    {k:8s} → {v}  ({n} images)")

    if not img_dirs:
        # Last resort — just walk and print everything
        print("\n  Could not find images. Full folder tree:")
        for root, dirs, files in os.walk(DATASET_PATH):
            depth = root.replace(DATASET_PATH,"").count(os.sep)
            print("  " + "  "*depth + os.path.basename(root) + "/")
            if depth < 3:
                for f in files[:5]:
                    print("  " + "  "*(depth+1) + f)
        sys.exit(1)

    # Normalise: roboflow uses "valid" but YOLO wants "val"
    train_dir = img_dirs.get("train", "")
    val_dir   = img_dirs.get("valid", img_dirs.get("val",""))

    if not train_dir:
        print("❌ No train images found."); sys.exit(1)
    if not val_dir:
        val_dir = train_dir   # fallback

    # ── Read existing data.yaml ───────────────────────────
    yaml_path = os.path.join(DATASET_PATH, "data.yaml")
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    classes = data.get("names", ["ambulance"])
    # Normalise class names — merge 'Ambulance' and 'ambulance' → 'ambulance'
    # keep 'siren' if present
    clean_classes = []
    seen = set()
    for c in classes:
        lc = c.lower()
        if lc not in seen:
            clean_classes.append(lc)
            seen.add(lc)
    print(f"\n  Classes (cleaned): {clean_classes}")

    # ── Write fixed data.yaml ─────────────────────────────
    fixed_yaml = os.path.join(DATASET_PATH, "data_fixed.yaml")
    fixed_data = {
        "path":  DATASET_PATH,
        "train": train_dir,
        "val":   val_dir,
        "nc":    len(clean_classes),
        "names": clean_classes,
    }
    with open(fixed_yaml, "w") as f:
        yaml.dump(fixed_data, f, default_flow_style=False)

    n_train = len(glob.glob(os.path.join(train_dir,"*.jpg")) +
                  glob.glob(os.path.join(train_dir,"*.png")))
    n_val   = len(glob.glob(os.path.join(val_dir,  "*.jpg")) +
                  glob.glob(os.path.join(val_dir,  "*.png")))

    print(f"  Train: {n_train} images")
    print(f"  Val  : {n_val} images")
    print(f"  YAML : {fixed_yaml}")

    # ── Find pretrained weights ───────────────────────────
    model_path = PRETRAINED
    if not os.path.exists(model_path):
        for root,_,files in os.walk("runs"):
            for f in files:
                if f == "best.pt":
                    model_path = os.path.join(root,f)
                    break
            else: continue
            break

    if not os.path.exists(model_path):
        print(f"  ⚠️  best.pt not found — using base yolov8s.pt")
        model_path = "yolov8s.pt"

    print(f"\n  Base model: {model_path}")

    # ── Handle existing run ───────────────────────────────
    old = os.path.join("runs","detect",RUN_NAME)
    if os.path.exists(old):
        ans = input(f"\n  Old run exists ({RUN_NAME}). Delete & retrain? [y/n]: ").strip().lower()
        if ans == "y": shutil.rmtree(old)

    print(f"""
{'='*55}
  TRAINING
{'='*55}
  Epochs : {EPOCHS}
  Batch  : {BATCH}
  Freeze : {FREEZE} backbone layers
  LR     : {LR0}
  Device : {'GPU' if DEVICE==0 else 'CPU'}
""")

    model = YOLO(model_path)
    model.train(
        data      = fixed_yaml,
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
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        fliplr=0.5, mosaic=0.5, mixup=0.0,
        degrees=5.0, translate=0.05, scale=0.4,
    )

    # ── Evaluate ──────────────────────────────────────────
    best_pt = os.path.join("runs","detect",RUN_NAME,"weights","best.pt")
    if not os.path.exists(best_pt):
        for i in range(2,15):
            alt = os.path.join("runs","detect",f"{RUN_NAME}{i}","weights","best.pt")
            if os.path.exists(alt): best_pt=alt; break

    if not os.path.exists(best_pt):
        print("❌ best.pt not found."); return

    m = YOLO(best_pt).val(data=fixed_yaml, device=DEVICE, workers=WORKERS, verbose=False)
    mAP50 = m.box.map50

    grade = (
        "✅ Excellent — deploy now!"    if mAP50>=0.85 else
        "✅ Good"                       if mAP50>=0.70 else
        "⚠️  Okay — label more data"    if mAP50>=0.55 else
        "❌ Poor — needs more data"
    )
    print(f"""
  mAP@50    : {mAP50:.3f}   {grade}
  Precision : {m.box.mp:.3f}
  Recall    : {m.box.mr:.3f}
  Best model: {os.path.abspath(best_pt)}
""")

    # ── Auto-update multicam_detection.py ─────────────────
    import re
    det = "multicam_detection.py"
    if os.path.exists(det):
        content = open(det).read()
        new_path = os.path.abspath(best_pt)
        updated = re.sub(
            r'(EXPERT_MODEL\s*=\s*r?"[^"]*")',
            f'EXPERT_MODEL = r"{new_path}"',
            content
        )
        if updated != content:
            open(det,"w").write(updated)
            print(f"  ✅ Auto-updated multicam_detection.py")
            print(f"     → {new_path}")
        else:
            print(f"\n  Manually set in multicam_detection.py:")
            print(f'     EXPERT_MODEL = r"{new_path}"')

    print("\n  Restart multicam_detection.py to use the new model. ✅\n")

if __name__ == "__main__":
    main()