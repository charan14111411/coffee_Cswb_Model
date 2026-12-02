# normal_v4: dataset for cwsb_v4 (normal-camera model, three classes)

v4 = the v3 dataset, unchanged, plus the new unhealthy photos from the device camera.
v3 called 82% of those camera photos "Not relevant" (691 of 843), 17% Unhealthy and 1% Healthy.

| File | What it is |
|---|---|
| `build_dataset.py` | Builds everything below from `../normal_v3/cwsb_v3_dataset.zip` and `../camera_photos (1)/` |
| `dataset/` | The photos, in `train`, `val`, `test`, each with `Healthy`, `Unhealthy`, `Not_relevant` |
| `dataset/manifest.csv` | Every file with its class, group, split, original file and source (`v3` or `camera_30nov`) |
| `left_out_blurry.csv` | The 276 camera photos that were left out as very blurry |
| `cwsb_v4_dataset.zip` | The dataset as one zip (334 MB), for Colab |
| `cwsb_v4_train.ipynb` | The Colab notebook: train, test (old photos and camera photos separately), export to ONNX, download |

## How to train

1. Open `cwsb_v4_train.ipynb` in Colab and set the runtime to T4 GPU.
2. Put `cwsb_v4_dataset.zip` in the Files panel or in the top level of Google Drive.
3. Run all cells (about 20 to 40 minutes). If the session stops, Run all again continues after the last finished epoch.
4. Unzip the downloaded `cwsb_v4_release.zip` here, so the files are in `normal_v4/cwsb_v4/`.

The training settings are the same as v3. v3 on the same camera photos, for comparison: 21 of 109 caught in val
and 48 of 187 in test. v3 on the old test photos: 121 of 126 correct.

## The data

| Split | Healthy | Unhealthy (v3 + new camera) | Not_relevant |
|---|---|---|---|
| train | 144 (18 photos + 126 crops) | 635 (364 + 271) | 305 |
| val | 2 | 162 (53 + 109) | 67 |
| test | 8 | 238 (51 + 187) | 67 |

Total 1628 photos: 1061 from v3 and 567 new.

## The new camera photos

- Source: `camera_photos (1)`, 843 photos, 640 x 480, taken on 30 Nov 2026, one per second. All are Unhealthy.
- 276 very blurry photos are left out (sharpness below 30). 567 are used.
- They are copied as they are, with the prefix `cam_`. They are not resized.
- The split is by capture session, not at random, because photos one second apart are near-copies:

| Session | Time | Used | Goes to |
|---|---|---|---|
| 1 | 11:59 to 12:01 | 109 | val |
| 2 | 12:08 to 12:15 | 271 | train |
| 3 | 12:17 to 12:23 | 187 | test |

## Known limits

- All camera photos are Unhealthy. There are no Healthy or Not_relevant photos from this camera, so the model
  may learn "indoor close-up from this camera = Unhealthy". Healthy stems and non-stem scenes taken with the
  same camera should be added when they exist.
- The three sessions may show the same stem pieces. If so, the test on session 3 is easier than a test on new stems.
- Healthy is still 28 photos from 9 plants.
- Report the test result for `v3` photos and `camera_30nov` photos separately (the `source` column), so the
  result on old photos can be compared with v3.

## Rebuild

    python build_dataset.py
