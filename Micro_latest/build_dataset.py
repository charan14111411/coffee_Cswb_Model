r"""Build the Micro_latest YOLO dataset from the handover annotation project.

Source : D:\Desktop\WSB Complete Handover\03_ANNOTATION_PROJECT_WSB_UPDATED\wsb_updated
         (1,323 microscope frames; boxes drawn by hand in Annotation Studio)
Keeps  : frames marked "reviewed" (have boxes) and "no_target" (confirmed empty).
         Frames marked unsure / pending / in_progress are left out.
Classes: hole, crack, egg, symptoms (the handover's own four classes, same order).
Split  : by capture session, so no session is in two splits.
Output : Micro_latest/dataset/{train,valid,test}/{images,labels}, data.yaml,
         and Micro_latest/dataset_manifest.csv.  Images are saved as JPEG quality 95.

Run:  python Micro_latest/build_dataset.py
"""
import collections
import csv
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PROJECT = Path(r"D:\Desktop\WSB Complete Handover\03_ANNOTATION_PROJECT_WSB_UPDATED\wsb_updated")
OUT = HERE / "dataset"
SPLIT_OF = {                       # capture session -> split
    "20261125_111814_838244": "train",
    "20261125_100941_768507": "train",
    "20261125_102437_492646": "valid",
    "20261125_103531_886292": "test",
    "20261125_110256_102067": "test",
}
SHORT = {"20261125_100941_768507": "s1", "20261125_102437_492646": "s2", "20261125_103531_886292": "s3",
         "20261125_110256_102067": "s4", "20261125_111814_838244": "s5"}

tmp = Path(tempfile.mkdtemp())     # work on a copy, never open the handover database itself
for f in PROJECT.glob("project.sqlite3*"):
    shutil.copy2(f, tmp / f.name)
db = sqlite3.connect(tmp / "project.sqlite3")
db.row_factory = sqlite3.Row
classes = [dict(r) for r in db.execute("SELECT * FROM classes ORDER BY id")]
NAMES = [c["name"] for c in classes]
IDX = {c["id"]: i for i, c in enumerate(classes)}
assert NAMES == ["hole", "crack", "egg", "symptoms"], NAMES

if OUT.exists():
    shutil.rmtree(OUT)
for s in ("train", "valid", "test"):
    (OUT / s / "images").mkdir(parents=True)
    (OUT / s / "labels").mkdir(parents=True)

stats = {s: {"images": 0, "empty": 0, "boxes": collections.Counter()} for s in ("train", "valid", "test")}
manifest = []
for r in db.execute("SELECT * FROM images WHERE status IN ('reviewed','no_target') ORDER BY id"):
    src = Path(r["source"])
    session = src.parent.name
    split = SPLIT_OF[session]
    name = f"{SHORT[session]}_{src.stem}"
    with Image.open(PROJECT / "images" / r["filename"]) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        assert im.size == (r["width"], r["height"])
        im.save(OUT / split / "images" / f"{name}.jpg", quality=95)
    lines = []
    for b in json.loads(r["boxes"]):
        x1, y1, x2, y2 = b["xyxy"]
        assert 0 <= x1 < x2 <= r["width"] and 0 <= y1 < y2 <= r["height"]
        c = IDX[b["class_id"]]
        lines.append(f"{c} {(x1 + x2) / 2 / r['width']:.6f} {(y1 + y2) / 2 / r['height']:.6f} "
                     f"{(x2 - x1) / r['width']:.6f} {(y2 - y1) / r['height']:.6f}")
        stats[split]["boxes"][NAMES[c]] += 1
    (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(lines))
    stats[split]["images"] += 1
    stats[split]["empty"] += not lines
    manifest.append([split, f"{name}.jpg", session, src.name, r["id"], r["status"], len(lines)])

(OUT / "data.yaml").write_text(
    "train: train/images\nval: valid/images\ntest: test/images\n"
    f"nc: {len(NAMES)}\nnames: {NAMES}\n")
with open(HERE / "dataset_manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "file", "capture_session", "original_file", "annotation_project_id", "status", "boxes"])
    w.writerows(manifest)
for s, v in stats.items():
    print(f"{s:5s}: {v['images']:4d} images, {v['empty']} with no object | boxes: {dict(v['boxes'])}")
print("total images:", sum(v["images"] for v in stats.values()))
