"""
MERGE DATASETS — Combine previous + Roboflow datasets
======================================================
Merges:
  1. emergency_dataset/   (your original trained dataset)
  2. Ambulance-detection-5/  (new Roboflow Vijayawada dataset)

Output:
  combined_dataset/
    images/train/
    images/val/
    labels/train/
    labels/val/
    data.yaml

Then re-run training on the combined dataset.

Run:
    python merge_datasets.py
"""

import os
import shutil
import glob
import yaml
import random
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# CONFIG — paths to your two datasets
# ─────────────────────────────────────────────────────────────
DATASET_1     = r"emergency_dataset"         # your original dataset
DATASET_2     = r"Ambulance-detection-5"     # new Roboflow download
OUTPUT_DIR    = r"combined_dataset"
VAL_SPLIT     = 0.15          # 15% of combined for validation
SEED          = 42

# Final class name to normalize everything to
TARGET_CLASS  = "ambulance"
# ─────────────────────────────────────────────────────────────

random.seed(SEED)

def find_split_dirs(base):
    """Return (img_dir, lbl_dir) for train and val inside a dataset folder."""
    splits = {}
    for split in ["train", "valid", "val"]:
        # Common Roboflow/YOLO patterns
        for img_pat in [
            os.path.join(base, split, "images"),
            os.path.join(base, "images", split),
            os.path.join(base, split),
        ]:
            imgs = glob.glob(os.path.join(img_pat, "*.jpg")) + \
                   glob.glob(os.path.join(img_pat, "*.png")) + \
                   glob.glob(os.path.join(img_pat, "*.jpeg"))
            if imgs:
                # Find matching label dir
                lbl_pat = img_pat.replace("images", "labels")
                if not os.path.isdir(lbl_pat):
                    lbl_pat = os.path.join(base, split, "labels")
                if not os.path.isdir(lbl_pat):
                    lbl_pat = os.path.join(base, "labels", split)
                splits[split] = (img_pat, lbl_pat)
                break
    return splits

def get_class_map(yaml_path):
    """Returns {old_class_id: new_class_id} mapping everything to ambulance=0."""
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    names = data.get("names", ["ambulance"])
    mapping = {}
    for i, name in enumerate(names):
        if "ambulance" in name.lower():
            mapping[i] = 0   # map to ambulance
        elif "siren" in name.lower():
            mapping[i] = None  # skip siren detections
        else:
            mapping[i] = None  # skip unknown classes
    return mapping

def copy_and_remap(img_dir, lbl_dir, out_img_dir, out_lbl_dir, class_map, prefix):
    """Copy images + remap label class IDs. Returns count of copied pairs."""
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    images = (glob.glob(os.path.join(img_dir, "*.jpg")) +
              glob.glob(os.path.join(img_dir, "*.png")) +
              glob.glob(os.path.join(img_dir, "*.jpeg")))
    copied = 0

    for img_path in images:
        stem     = Path(img_path).stem
        lbl_path = os.path.join(lbl_dir, stem + ".txt")

        # Read + remap label
        new_lines = []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    old_cls = int(parts[0])
                    new_cls = class_map.get(old_cls, None)
                    if new_cls is None:
                        continue   # skip this annotation
                    new_lines.append(f"{new_cls} " + " ".join(parts[1:]))

        # Only copy if there's at least one valid annotation
        if not new_lines:
            continue

        # Unique filename to avoid collisions between datasets
        new_stem   = f"{prefix}_{stem}"
        new_img    = os.path.join(out_img_dir, new_stem + Path(img_path).suffix)
        new_lbl    = os.path.join(out_lbl_dir, new_stem + ".txt")

        shutil.copy2(img_path, new_img)
        with open(new_lbl, "w") as f:
            f.write("\n".join(new_lines) + "\n")
        copied += 1

    return copied

def main():
    print("="*58)
    print("  DTSR — MERGE DATASETS")
    print("="*58)

    # ── Validate inputs ───────────────────────────────────────
    missing = []
    for d in [DATASET_1, DATASET_2]:
        if not os.path.isdir(d):
            missing.append(d)
    if missing:
        print("\n  ❌ Missing dataset folders:")
        for m in missing:
            print(f"     {m}")
        print("\n  Make sure both dataset folders are in:")
        print(f"  C:\\Users\\sailo\\DTSR\\backend\\")
        return

    # ── Find data.yaml files ──────────────────────────────────
    yaml1 = os.path.join(DATASET_1, "data.yaml")
    yaml2 = os.path.join(DATASET_2, "data.yaml")

    for y in [yaml1, yaml2]:
        if not os.path.exists(y):
            print(f"  ❌ data.yaml not found: {y}"); return

    map1 = get_class_map(yaml1)
    map2 = get_class_map(yaml2)

    print(f"\n  Dataset 1 : {DATASET_1}")
    print(f"  Class map : {map1}")
    print(f"\n  Dataset 2 : {DATASET_2}")
    print(f"  Class map : {map2}")

    # ── Collect all image pairs into a flat pool ──────────────
    # We collect everything first, then re-split into train/val
    pool_dir = os.path.join(OUTPUT_DIR, "_pool")
    pool_img = os.path.join(pool_dir, "images")
    pool_lbl = os.path.join(pool_dir, "labels")
    os.makedirs(pool_img, exist_ok=True)
    os.makedirs(pool_lbl, exist_ok=True)

    total = 0
    for ds, class_map, prefix, yaml_path in [
        (DATASET_1, map1, "ds1", yaml1),
        (DATASET_2, map2, "ds2", yaml2),
    ]:
        splits = find_split_dirs(ds)
        if not splits:
            print(f"  ⚠️  No image dirs found in {ds}"); continue

        print(f"\n  Scanning {ds}:")
        for split_name, (img_dir, lbl_dir) in splits.items():
            n = copy_and_remap(img_dir, lbl_dir, pool_img, pool_lbl,
                               class_map, f"{prefix}_{split_name}")
            print(f"    {split_name:8s}: {n} images copied")
            total += n

    if total == 0:
        print("\n  ❌ No images were collected. Check dataset structure.")
        return

    print(f"\n  Total collected: {total} images")

    # ── Shuffle and split ─────────────────────────────────────
    all_imgs = glob.glob(os.path.join(pool_img, "*.jpg")) + \
               glob.glob(os.path.join(pool_img, "*.png"))
    random.shuffle(all_imgs)

    n_val   = max(1, int(len(all_imgs) * VAL_SPLIT))
    n_train = len(all_imgs) - n_val
    val_imgs   = all_imgs[:n_val]
    train_imgs = all_imgs[n_val:]

    print(f"  Train split : {n_train}")
    print(f"  Val split   : {n_val}")

    # ── Copy into final train/val dirs ────────────────────────
    for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
        out_img = os.path.join(OUTPUT_DIR, "images", split)
        out_lbl = os.path.join(OUTPUT_DIR, "labels", split)
        os.makedirs(out_img, exist_ok=True)
        os.makedirs(out_lbl, exist_ok=True)
        for img_path in imgs:
            stem    = Path(img_path).stem
            lbl_src = os.path.join(pool_lbl, stem + ".txt")
            shutil.copy2(img_path, os.path.join(out_img, Path(img_path).name))
            if os.path.exists(lbl_src):
                shutil.copy2(lbl_src, os.path.join(out_lbl, stem + ".txt"))

    # ── Write data.yaml ───────────────────────────────────────
    yaml_out = os.path.join(OUTPUT_DIR, "data.yaml")
    with open(yaml_out, "w") as f:
        yaml.dump({
            "path":  os.path.abspath(OUTPUT_DIR),
            "train": os.path.abspath(os.path.join(OUTPUT_DIR, "images", "train")),
            "val":   os.path.abspath(os.path.join(OUTPUT_DIR, "images", "val")),
            "nc":    1,
            "names": [TARGET_CLASS],
        }, f, default_flow_style=False)

    # ── Clean up pool ─────────────────────────────────────────
    shutil.rmtree(pool_dir)

    print(f"""
{'='*58}
  ✅ MERGE COMPLETE
{'='*58}
  Output   : {os.path.abspath(OUTPUT_DIR)}
  Train    : {n_train} images
  Val      : {n_val} images
  Classes  : [ambulance]
  YAML     : {yaml_out}

  NEXT STEP — run training on combined dataset:
    python train_combined.py
{'='*58}
""")

if __name__ == "__main__":
    main()