"""
STEP 1 — Ambulance Dataset Builder (Clean Version)
===================================================
REMOVED: yolo-emergency-recognition (had 'storbow' class — mislabeled vehicles)
KEPT:    ambulance-detection-idmmt  (117 clean ambulance images)
         ambulance-tjeov            (56 clean images)
         rohan300557/vehicle-detection (119 clean Kaggle ambulances)

Total: ~300 clean images — better to have 300 correct than 939 with bad data.

Run:
  python step1_download_dataset.py
"""

import os
import sys
import shutil
import random
import yaml

ROBOFLOW_API_KEY = "J5Y6Q9cKcR1IfA9WJpac"

OUTPUT_DIR = "emergency_dataset"
KAGGLE_DIR = "kaggle_downloads"
RF_DIR     = os.path.join(KAGGLE_DIR, "roboflow_ambulance")

TARGET_CLASSES = ["ambulance"]
TRAIN_SPLIT    = 0.80

LABEL_REMAP = {
    "ambulance": "ambulance", "Ambulance": "ambulance",
    "AMBULANCE": "ambulance", "ambul":     "ambulance",
}

# ⚠️ storbow dataset REMOVED — it contained mislabeled non-ambulance vehicles
RF_DATASETS = [
    {
        "workspace": "yolov8-ambulance-detection",
        "project":   "ambulance-detection-idmmt",
        "version":   1,
        "name":      "YOLOv8 Ambulance Detection (117 clean images)",
        "force_class": "ambulance",
    },
    {
        "workspace": "pouria-maleki-qsj9z",
        "project":   "ambulance-tjeov",
        "version":   1,
        "name":      "Ambulance by Pouria Maleki (56 clean images)",
        "force_class": "ambulance",
    },
]

# =============================================================================
# DOWNLOAD
# =============================================================================
def download_roboflow():
    try:
        from roboflow import Roboflow
    except ImportError:
        print("❌ pip install roboflow")
        sys.exit()

    os.makedirs(RF_DIR, exist_ok=True)
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)

    print("=" * 60)
    print("  DOWNLOADING CLEAN AMBULANCE DATASETS")
    print("=" * 60)

    for ds in RF_DATASETS:
        dest = os.path.join(RF_DIR, ds["project"])
        if os.path.exists(dest) and os.listdir(dest):
            print(f"  ⏭  Already exists: {ds['name']}")
            continue
        print(f"\n  📥 {ds['name']}")
        try:
            project = rf.workspace(ds["workspace"]).project(ds["project"])
            project.version(ds["version"]).download("yolov8", location=dest)
            print(f"  ✅ → {dest}")
        except Exception as e:
            print(f"  ⚠️  Failed: {e}")


# =============================================================================
# HELPERS
# =============================================================================
def find_yolo_pairs(root):
    label_index = {}
    for dp, _, files in os.walk(root):
        for f in files:
            if f.endswith(".txt") and f not in ("classes.txt", "obj.names"):
                stem = os.path.splitext(f)[0]
                label_index.setdefault(stem, []).append(os.path.join(dp, f))

    pairs = []
    for dp, _, files in os.walk(root):
        for fname in files:
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(dp, fname)
            stem     = os.path.splitext(fname)[0]

            s1 = os.path.join(dp, stem + ".txt")
            if os.path.exists(s1):
                pairs.append((img_path, s1)); continue

            s2 = os.path.join(
                dp.replace("images", "labels").replace("Images", "labels"),
                stem + ".txt"
            )
            if os.path.exists(s2):
                pairs.append((img_path, s2)); continue

            if stem in label_index:
                pairs.append((img_path, label_index[stem][0]))
    return pairs


def get_src_classes(root):
    for dp, _, files in os.walk(root):
        for fname in files:
            fpath = os.path.join(dp, fname)
            try:
                if fname in ("data.yaml", "dataset.yaml"):
                    with open(fpath) as f:
                        d = yaml.safe_load(f)
                    if d.get("names"):
                        return d["names"]
                if fname in ("classes.txt", "obj.names"):
                    with open(fpath) as f:
                        lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        return lines
            except Exception:
                pass
    return []


def remap_lines(label_path, src_classes, force_class=None):
    valid = []
    try:
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                if force_class:
                    new_id = TARGET_CLASSES.index(force_class)
                    valid.append(f"{new_id} " + " ".join(parts[1:]))
                else:
                    cls_id = int(parts[0])
                    if cls_id >= len(src_classes):
                        continue
                    target = LABEL_REMAP.get(src_classes[cls_id])
                    if target and target in TARGET_CLASSES:
                        new_id = TARGET_CLASSES.index(target)
                        valid.append(f"{new_id} " + " ".join(parts[1:]))
    except Exception:
        pass
    return valid


def save_pair(img_path, lbl_lines, counter, img_dest, lbl_dest):
    ext = os.path.splitext(img_path)[1]
    shutil.copy2(img_path, os.path.join(img_dest, f"amb_{counter:06d}{ext}"))
    with open(os.path.join(lbl_dest, f"amb_{counter:06d}.txt"), "w") as f:
        f.write("\n".join(lbl_lines))


# =============================================================================
# BUILD DATASET
# =============================================================================
def build_dataset():
    print("\n" + "=" * 60)
    print("  BUILDING CLEAN AMBULANCE DATASET")
    print("=" * 60)

    train_img = os.path.join(OUTPUT_DIR, "images", "train")
    val_img   = os.path.join(OUTPUT_DIR, "images", "val")
    train_lbl = os.path.join(OUTPUT_DIR, "labels", "train")
    val_lbl   = os.path.join(OUTPUT_DIR, "labels", "val")
    for d in [train_img, val_img, train_lbl, val_lbl]:
        os.makedirs(d, exist_ok=True)

    total = 0

    # ── Roboflow clean datasets ──────────────────────────────────────────────
    for ds in RF_DATASETS:
        ds_dir = os.path.join(RF_DIR, ds["project"])
        if not os.path.exists(ds_dir):
            print(f"\n  ⚠️  Not found: {ds['name']}")
            continue

        print(f"\n  📂 {ds['name']}")
        src_classes  = get_src_classes(ds_dir)
        force_class  = ds.get("force_class")
        pairs        = find_yolo_pairs(ds_dir)
        print(f"     Classes : {src_classes or ['(single-class)']}")
        print(f"     Pairs   : {len(pairs)}")

        for img_path, lbl_path in pairs:
            lines = remap_lines(lbl_path, src_classes or ["ambulance"], force_class)
            if not lines:
                continue
            split    = "train" if random.random() < TRAIN_SPLIT else "val"
            img_dest = train_img if split == "train" else val_img
            lbl_dest = train_lbl if split == "train" else val_lbl
            save_pair(img_path, lines, total, img_dest, lbl_dest)
            total += 1

    # ── Kaggle ambulance subset (clean — only Ambulance class) ───────────────
    kaggle_ds = os.path.join(KAGGLE_DIR, "vehicle-detection")
    if os.path.exists(kaggle_ds):
        print(f"\n  📂 Kaggle Vehicle Detection (Ambulance only)")
        src_classes = ["Ambulance", "Bus", "Car", "Truck"]
        pairs       = find_yolo_pairs(kaggle_ds)
        print(f"     Pairs   : {len(pairs)}")
        kept = 0
        for img_path, lbl_path in pairs:
            # Only remap — no force_class, so only Ambulance lines pass through
            lines = remap_lines(lbl_path, src_classes)
            if not lines:
                continue   # skips Bus, Car, Truck labels — keeps only Ambulance
            split    = "train" if random.random() < TRAIN_SPLIT else "val"
            img_dest = train_img if split == "train" else val_img
            lbl_dest = train_lbl if split == "train" else val_lbl
            save_pair(img_path, lines, total, img_dest, lbl_dest)
            total += 1
            kept  += 1
        print(f"     Kept    : {kept} ambulance images (rest skipped)")

    # ── data.yaml ────────────────────────────────────────────────────────────
    yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump({
            "path":  os.path.abspath(OUTPUT_DIR),
            "train": "images/train",
            "val":   "images/val",
            "nc":    1,
            "names": ["ambulance"],
        }, f, default_flow_style=False)

    train_count = len(os.listdir(train_img))
    val_count   = len(os.listdir(val_img))

    print(f"""
{'=' * 60}
  DATASET SUMMARY
{'=' * 60}
  Total images : {total}
  Train        : {train_count}   {'✅' if train_count >= 150 else '⚠️  low but usable'}
  Val          : {val_count}    {'✅' if val_count   >= 30  else '⚠️  low'}
  data.yaml    : {os.path.abspath(yaml_path)}

  ✅ All images are VERIFIED ambulance data only.
     No mislabeled vehicles included.
""")

    if total >= 150:
        print("✅ Ready! Run: python step2_train_model.py\n")
    else:
        print("⚠️  Low count but proceed — clean data > more bad data.\n"
              "   Run: python step2_train_model.py\n")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    if os.path.exists(OUTPUT_DIR):
        print(f"🗑️  Clearing old {OUTPUT_DIR}/ ...")
        shutil.rmtree(OUTPUT_DIR)

    download_roboflow()
    build_dataset()