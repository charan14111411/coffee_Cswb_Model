"""Build the cwsb_v4 dataset = the cwsb_v3 dataset (unchanged) + the new unhealthy camera photos.

Sources (nothing in them is changed):
  ../normal_v3/cwsb_v3_dataset.zip   the v3 dataset: 1061 photos in train / val / test
  ../camera_photos (1)/              843 photos, all Unhealthy, 640 x 480, taken 30 Nov 2026 in three sessions

Rules for the new photos:
  - Very blurry photos (sharpness below BLUR_MIN) are left out and listed in left_out_blurry.csv.
  - The split is by capture session, never at random, because photos one second apart are near-copies:
        session 2 (12:08 to 12:15) -> train     session 1 (11:59 to 12:01) -> val     session 3 (12:17 to 12:23) -> test
  - Files are copied as they are (no resize, no re-save) with the prefix cam_.

Writes dataset/, dataset/manifest.csv, left_out_blurry.csv and cwsb_v4_dataset.zip.
Run:  python build_dataset.py
"""
import collections
import csv
import datetime
import io
import shutil
import zipfile
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V3_ZIP = ROOT / "normal_v3" / "cwsb_v3_dataset.zip"
CAM = ROOT / "camera_photos (1)"
OUT = HERE / "dataset"
BLUR_MIN = 30.0                      # variance of the Laplacian on the 640 x 480 grey photo
SESSION_GAP_S = 60                   # a pause longer than this starts a new session
SESSION_SPLIT = {1: "val", 2: "train", 3: "test"}
CLASSES = ["Healthy", "Unhealthy", "Not_relevant"]


def taken(f):
    return datetime.datetime.strptime(f.stem[6:21], "%Y%m%d_%H%M%S")      # photo_20261130_115917_627032


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    rows = []

    # 1) the v3 dataset, exactly as it is
    with zipfile.ZipFile(V3_ZIP) as z:
        v3 = list(csv.DictReader(io.StringIO(z.read("dataset/manifest.csv").decode("utf-8"))))
        for r in v3:
            dst = OUT / r["file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read("dataset/" + r["file"]))
            rows.append({**r, "source": "v3"})

    # 2) the new camera photos
    files = sorted(CAM.glob("*.jpg"), key=taken)
    session, last, left_out = 0, None, []
    for f in files:
        t = taken(f)
        if last is None or (t - last).total_seconds() > SESSION_GAP_S:
            session += 1
        last = t
        sharp = float(cv2.Laplacian(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var())
        if sharp < BLUR_MIN:
            left_out.append({"file": f.name, "session": session, "sharpness": round(sharp, 1)})
            continue
        split = SESSION_SPLIT[session]
        rel = f"{split}/Unhealthy/cam_{f.name}"
        (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, OUT / rel)
        rows.append({"file": rel, "label": "Unhealthy", "group": f"cam_session_{session}", "split": split, "kind": "photo",
                     "origin": f"camera_photos (1)/{f.name}", "source": "camera_30nov"})
    assert session == 3, f"expected 3 sessions, found {session}"

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "label", "group", "split", "kind", "origin", "source"])
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "left_out_blurry.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "session", "sharpness"])
        w.writeheader()
        w.writerows(left_out)

    # checks: every listed file exists, nothing extra, no group in two splits
    on_disk = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*.jpg")}
    assert on_disk == {r["file"] for r in rows}, "files on disk and manifest differ"
    where = collections.defaultdict(set)
    for r in rows:
        where[r["group"]].add(r["split"])
    assert not [g for g, s in where.items() if len(s) > 1], "a group is in more than one split"

    zip_path = HERE / "cwsb_v4_dataset.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        z.write(OUT / "manifest.csv", "dataset/manifest.csv")
        for r in rows:
            z.write(OUT / r["file"], "dataset/" + r["file"])

    count = collections.Counter((r["split"], r["label"], r["source"]) for r in rows)
    print(f"{'split':6s} {'class':13s} {'v3':>6s} {'new camera':>11s} {'total':>6s}")
    for split in ("train", "val", "test"):
        for c in CLASSES:
            a, b = count[(split, c, "v3")], count[(split, c, "camera_30nov")]
            print(f"{split:6s} {c:13s} {a:6d} {b:11d} {a + b:6d}")
    print(f"new camera photos: {len(files)} found, {len(files) - len(left_out)} used, {len(left_out)} left out as very blurry")
    print(f"total files {len(rows)} | {zip_path.name} {zip_path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
