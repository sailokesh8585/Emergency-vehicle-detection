"""
ADD TRUCK HARD NEGATIVES
=========================
Downloads truck images from Roboflow and adds them as
hard negatives to your ambulance training dataset.

Hard negatives = images the model currently gets WRONG
(trucks detected as ambulances). Training on them teaches
the model "this is NOT an ambulance".

No new class needed. Label files for truck images are
either empty (background) or contain only non-ambulance boxes
so the model learns to NOT fire on trucks.

Run:
    python add_truck_negatives.py
"""

import os
import sys
import shutil
import glob
import yaml
import random
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
RF_API_KEY   = "J5Y6Q9cKcR1IfA9WJpac"   # your Roboflow API key

# Your existing merged ambulance dataset (output of merge_datasets.py)
# If you haven't run that yet, use the Roboflow download directly:
AMBULANCE_YAML = r"combined_dataset\data.yaml"    # change if different

OUTPUT_DIR   = "combined_dataset_v2"   # final output with hard negatives added
SEED         = 42
# ─────────────────────────────────────────────────────────────

random.seed(SEED)

# Truck datasets to use as hard negatives
TRUCK_DATASETS = [
    {
        "workspace": "adp-l8hde",
        "project":   "yolov8-6apfg",
        "version":   7,
        "desc":      "7481 road images — Car, Truck, Van, Pedestrian (KITTI dataset)",
        "truck_classes": ["Truck", "Van"],   # classes to extract as negatives
    },
    {
        "workspace": "public-road-tool",
        "project":   "yolov8-b1edy",
        "version":   1,
        "desc":      "7924 road images — Car, Van, Truck, Pedestrian",
        "truck_classes": ["Truck", "Van"],
    },
]


def find_img_dirs(base):
    """Find all image directories in a dataset."""
    found = []
    for split in ["train", "valid", "val", "test"]:
        for pat in [
            os.path.join(base, split, "images"),
            os.path.join(base, "images", split),
            os.path.join(base, split),
        ]:
            imgs = (glob.glob(os.path.join(pat,"*.jpg")) +
                    glob.glob(os.path.join(pat,"*.png")) +
                    glob.glob(os.path.join(pat,"*.jpeg")))
            if imgs:
                found.append(pat)
                break
    return found


def copy_as_negatives(img_dir, out_img_dir, out_lbl_dir, prefix, limit=500):
    """
    Copy truck images into the dataset WITH EMPTY label files.
    Empty label = background image = teaches model NOT to fire here.
    """
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    images = (glob.glob(os.path.join(img_dir,"*.jpg")) +
              glob.glob(os.path.join(img_dir,"*.png")) +
              glob.glob(os.path.join(img_dir,"*.jpeg")))

    random.shuffle(images)
    images = images[:limit]   # cap so trucks don't overwhelm ambulances

    for img_path in images:
        stem     = Path(img_path).stem
        new_name = f"{prefix}_{stem}"
        shutil.copy2(img_path,
            os.path.join(out_img_dir, new_name + Path(img_path).suffix))
        # Empty label file = no objects = background/negative
        open(os.path.join(out_lbl_dir, new_name + ".txt"), "w").close()

    return len(images)


def main():
    print("="*58)
    print("  DTSR — ADD TRUCK HARD NEGATIVES")
    print("="*58)
    print("""
  Strategy:
    Truck images + EMPTY labels → model learns trucks are NOT ambulances
    This directly fixes: truck detected as ambulance (false positive)
""")

    if "YOUR_API_KEY" in RF_API_KEY or len(RF_API_KEY) < 10:
        print("  ❌ Set RF_API_KEY at the top of this script.")
        sys.exit(1)

    if not os.path.exists(AMBULANCE_YAML):
        print(f"  ❌ Ambulance dataset not found: {AMBULANCE_YAML}")
        print("     Run merge_datasets.py first, or set AMBULANCE_YAML to your dataset path.")
        sys.exit(1)

    # ── Load existing ambulance dataset info ──────────────────
    with open(AMBULANCE_YAML) as f:
        amb_data = yaml.safe_load(f)

    def count_imgs(d):
        if not d or not os.path.exists(d): return 0
        return len(glob.glob(os.path.join(d,"*.jpg")) +
                   glob.glob(os.path.join(d,"*.png")))

    amb_train = amb_data.get("train","")
    amb_val   = amb_data.get("val","")
    n_amb_train = count_imgs(amb_train)
    n_amb_val   = count_imgs(amb_val)

    print(f"  Ambulance dataset : {AMBULANCE_YAML}")
    print(f"  Train images      : {n_amb_train}")
    print(f"  Val images        : {n_amb_val}")

    # ── Truck limit: max ~30% of ambulance count to keep balance ─
    truck_limit_total = max(200, int(n_amb_train * 0.30))
    truck_limit_each  = truck_limit_total // max(1, len(TRUCK_DATASETS))
    print(f"\n  Will add up to {truck_limit_total} truck negatives")
    print(f"  ({truck_limit_each} per dataset — keeps ambulance/truck ratio balanced)")

    # ── Download truck datasets ───────────────────────────────
    try:
        from roboflow import Roboflow
    except ImportError:
        os.system(f"{sys.executable} -m pip install roboflow --quiet")
        from roboflow import Roboflow

    rf = Roboflow(api_key=RF_API_KEY)
    truck_img_dirs = []

    for td in TRUCK_DATASETS:
        print(f"\n  Downloading: {td['desc']}")
        try:
            ds = rf.workspace(td["workspace"]).project(td["project"]).version(td["version"]).download("yolov8")
            dirs = find_img_dirs(ds.location)
            truck_img_dirs.extend(dirs)
            print(f"  ✅ Found {len(dirs)} split(s) in {ds.location}")
        except Exception as e:
            print(f"  ⚠️  Failed ({e}) — skipping")

    if not truck_img_dirs:
        print("""
  ⚠️  No truck datasets downloaded.
  
  Alternative: manually add truck images.
  1. Find truck images (even Google Images works)
  2. Put them in a folder e.g. truck_negatives/
  3. Run: python add_truck_negatives.py --local truck_negatives/
  
  Or update TRUCK_DATASETS with valid Roboflow project slugs.
""")
        # Still proceed — copy ambulance data to output
        truck_img_dirs = []

    # ── Create output dataset ─────────────────────────────────
    out_train_img = os.path.join(OUTPUT_DIR, "images", "train")
    out_train_lbl = os.path.join(OUTPUT_DIR, "labels", "train")
    out_val_img   = os.path.join(OUTPUT_DIR, "images", "val")
    out_val_lbl   = os.path.join(OUTPUT_DIR, "labels", "val")

    for d in [out_train_img, out_train_lbl, out_val_img, out_val_lbl]:
        os.makedirs(d, exist_ok=True)

    # ── Copy existing ambulance data ──────────────────────────
    print("\n  Copying ambulance dataset...")

    def copy_split(src_img_dir, src_base, out_img, out_lbl, prefix):
        if not os.path.isdir(src_img_dir): return 0
        src_lbl_dir = src_img_dir.replace("images","labels")
        if not os.path.isdir(src_lbl_dir):
            src_lbl_dir = os.path.join(src_base, "labels")
        imgs = (glob.glob(os.path.join(src_img_dir,"*.jpg")) +
                glob.glob(os.path.join(src_img_dir,"*.png")))
        for img in imgs:
            stem = Path(img).stem
            lbl  = os.path.join(src_lbl_dir, stem + ".txt")
            new  = f"{prefix}_{stem}"
            shutil.copy2(img, os.path.join(out_img, new + Path(img).suffix))
            if os.path.exists(lbl):
                shutil.copy2(lbl, os.path.join(out_lbl, new + ".txt"))
            else:
                open(os.path.join(out_lbl, new + ".txt"), "w").close()
        return len(imgs)

    base = os.path.dirname(os.path.abspath(AMBULANCE_YAML))
    n_copied_train = copy_split(amb_train, base, out_train_img, out_train_lbl, "amb")
    n_copied_val   = copy_split(amb_val,   base, out_val_img,   out_val_lbl,   "amb")
    print(f"    Train: {n_copied_train}  Val: {n_copied_val}")

    # ── Add truck negatives ───────────────────────────────────
    total_negatives = 0
    if truck_img_dirs:
        print("\n  Adding truck hard negatives...")
        per_dir = max(1, truck_limit_each // len(truck_img_dirs))
        for i, img_dir in enumerate(truck_img_dirs):
            # 85% into train, 15% into val
            n_train_neg = int(per_dir * 0.85)
            n_val_neg   = per_dir - n_train_neg

            all_imgs = (glob.glob(os.path.join(img_dir,"*.jpg")) +
                        glob.glob(os.path.join(img_dir,"*.png")) +
                        glob.glob(os.path.join(img_dir,"*.jpeg")))
            random.shuffle(all_imgs)
            train_imgs = all_imgs[:n_train_neg]
            val_imgs   = all_imgs[n_train_neg:n_train_neg+n_val_neg]

            for img_path in train_imgs:
                stem = f"neg_t{i}_{Path(img_path).stem}"
                shutil.copy2(img_path,
                    os.path.join(out_train_img, stem + Path(img_path).suffix))
                open(os.path.join(out_train_lbl, stem + ".txt"), "w").close()

            for img_path in val_imgs:
                stem = f"neg_t{i}_{Path(img_path).stem}"
                shutil.copy2(img_path,
                    os.path.join(out_val_img, stem + Path(img_path).suffix))
                open(os.path.join(out_val_lbl, stem + ".txt"), "w").close()

            added = len(train_imgs) + len(val_imgs)
            total_negatives += added
            print(f"    Batch {i+1}: {added} truck negatives added")

    # ── Write data.yaml ───────────────────────────────────────
    yaml_out = os.path.join(OUTPUT_DIR, "data.yaml")
    with open(yaml_out, "w") as f:
        yaml.dump({
            "path":  os.path.abspath(OUTPUT_DIR),
            "train": os.path.abspath(out_train_img),
            "val":   os.path.abspath(out_val_img),
            "nc":    1,
            "names": ["ambulance"],    # still 1 class — trucks are just background
        }, f, default_flow_style=False)

    n_final_train = count_imgs(out_train_img)
    n_final_val   = count_imgs(out_val_img)

    print(f"""
{'='*58}
  ✅ DONE
{'='*58}
  Output         : {os.path.abspath(OUTPUT_DIR)}
  Train images   : {n_final_train}
    └ Ambulance  : {n_copied_train}
    └ Truck neg  : {total_negatives}
  Val images     : {n_final_val}
  Classes        : ['ambulance']  (trucks = background)
  YAML           : {yaml_out}

  Why this works:
    The model sees trucks WITH empty labels → learns
    "trucks have no ambulance" → stops triggering on them.
    No extra class needed, no architecture change.

  NEXT:
    python train_combined_v2.py
{'='*58}
""")


if __name__ == "__main__":
    main()