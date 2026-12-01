"""Build the three-class dataset for cwsb_v3 (Healthy / Unhealthy / Not_relevant).

Sources (nothing is moved or changed in them):
  Data_normal_cam/      the v1 photos, already split by plant  -> Healthy, Unhealthy (same split as v1)
  false_positives/      439 Wikimedia Commons photos of things that are not stems -> Not_relevant

Output, next to this file:
  dataset/{train,val,test}/{Healthy,Unhealthy,Not_relevant}/   photos, short side at most 768 px
                                                                train/Healthy also holds the 126 crops of its
                                                                18 photos (file names end in _tile0 to _tile6)
  dataset/manifest.csv                                          file,label,group,split,kind,origin
  cwsb_v3_dataset.zip                                           the dataset folder as one zip for Colab

Run:  python charan_version/build_dataset.py
"""
import csv
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V1 = ROOT / "Data_normal_cam"
WEB = ROOT / "false_positives"
OUT = HERE / "dataset"
ZIP = HERE / "cwsb_v3_dataset.zip"
SHORT_SIDE = 768          # same as src/package_for_colab.py: the model trains at 384
SEED = 42
VAL_PART, TEST_PART = 0.15, 0.15


def save_small(src, dst):
    img = Image.open(src).convert("RGB")
    s = SHORT_SIDE / min(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=90)


def web_groups(rows):
    """Photos uploaded together by one author are often the same scene.
    Put such runs in one group, so they cannot be split between train and test."""
    groups, last = [], None
    for r in sorted(rows, key=lambda r: (r["author"], int(Path(r["file"]).stem.split("_")[-1]))):
        page = int(Path(r["file"]).stem.split("_")[-1])
        if last and r["author"] == last[0] and page - last[1] <= 200:
            groups[-1].append(r)
        else:
            groups.append([r])
        last = (r["author"], page)
    return groups


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    manifest = []

    # 1. v1 photos and tiles: keep v1's split exactly
    for r in csv.DictReader(open(V1 / "manifest.csv", encoding="utf-8")):
        if r["split"] == "excluded":
            continue
        name = Path(r["file"]).name
        rel = f"{r['split']}/{r['label']}/{name}"        # crops (kind = tile) sit next to the photos in train/Healthy
        save_small(V1 / r["file"], OUT / rel)
        manifest.append([rel, r["label"], r["plant"], r["split"], r["kind"], "Data_normal_cam/" + r["file"]])

    # 2. web photos: split by group inside each category
    rng = random.Random(SEED)
    by_cat = defaultdict(list)
    for r in csv.DictReader(open(WEB / "web_credits.csv", encoding="utf-8")):
        by_cat[r["category"]].append(r)
    for cat in sorted(by_cat):
        groups = web_groups(by_cat[cat])
        rng.shuffle(groups)
        total = sum(len(g) for g in groups)
        n_val, n_test = round(total * VAL_PART), round(total * TEST_PART)
        counts = Counter()
        for i, g in enumerate(groups):
            split = "test" if counts["test"] < n_test else "val" if counts["val"] < n_val else "train"
            counts[split] += len(g)
            for r in g:
                name = Path(r["file"]).name
                rel = f"{split}/Not_relevant/{name}"
                save_small(WEB / r["file"], OUT / rel)
                manifest.append([rel, "Not_relevant", f"web_{cat}_{i:03d}", split, "photo", "false_positives/" + r["file"]])

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "group", "split", "kind", "origin"])
        w.writerows(manifest)

    # 3. checks: no group in two splits, every file exists
    where = defaultdict(set)
    for m in manifest:
        where[(m[1], m[2])].add(m[3])
        assert (OUT / m[0]).exists(), m[0]
    leaks = {k: v for k, v in where.items() if len(v) > 1}
    assert not leaks, f"groups in more than one split: {list(leaks)[:5]}"

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(q for q in OUT.rglob("*") if q.is_file()):
            z.write(p, "dataset/" + p.relative_to(OUT).as_posix())

    c = Counter((m[3], m[1], m[4]) for m in manifest)
    print(f"{'split':6s} {'Healthy':>8s} {'Unhealthy':>10s} {'Not_relevant':>13s}")
    for s in ("train", "val", "test"):
        print(f"{s:6s} {c[(s, 'Healthy', 'photo')]:8d} {c[(s, 'Unhealthy', 'photo')]:10d} {c[(s, 'Not_relevant', 'photo')]:13d}")
    print("healthy tiles (train only):", c[("train", "Healthy", "tile")])
    print(f"{len(manifest)} files, no group in two splits")
    print(f"{ZIP.name}: {ZIP.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
