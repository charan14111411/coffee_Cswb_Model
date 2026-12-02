# outerlayer_detection: box annotations on the device-camera stem photos

Data for a detection model on the normal (outer-layer) camera. The team lead annotated the photos in
`camera_photos (1)` between 30 Nov and 2 Dec 2026 and shared the export on 2 Dec 2026
(`annotations-20261202-123100`). This folder is a copy of that export. No photo or box was changed.

**This is a separate piece of work.** It is not part of the normal-camera classification model
(`normal_v4`, cwsb_v4) and not part of the microscope detection model (`Micro_latest`). Its data, models and
results stay in this folder and are not mixed with the other two.

| File | What it is |
|---|---|
| `images/` | 393 photos, PNG, 640 x 480. Same pixels as the original JPG photos. |
| `labels/` | 393 text files, YOLO format: `class x_centre y_centre width height`, values 0 to 1 |
| `classes.txt`, `data.yaml` | The class names in label order |
| `source_map.csv` | For each photo: the original camera photo, capture session, status, boxes per class |
| `original_export/` | The export as shared: `annotations.coco.json` (same boxes, COCO format), `classes.json`, `annotation_snapshot.sqlite3` (the annotation tool's database, all 841 imported photos) |

## Classes and boxes

| Id | Class | Boxes | Session 1 | Session 2 | Session 3 |
|---|---|---|---|---|---|
| 0 | Ridges | 129 | 54 | 54 | 21 |
| 1 | holes | 286 | 103 | 91 | 92 |
| 2 | symptoms | 90 | 4 | 28 | 58 |
| 3 | swellings | 83 | 0 | 0 | 83 |
| 4 | Stem breakage | 0 | 0 | 0 | 0 |
| 5 | egg | 203 | 65 | 68 | 70 |

791 boxes on 392 photos. One photo (`000009.png`, status `no_target` in `source_map.csv`) has an empty
label file: the annotator marked it as showing no target, and it works as a background example.

Photos per session: 75 (11:59 to 12:01), 134 (12:08 to 12:15), 184 (12:17 to 12:23).

## Upload to Roboflow

1. Create a project of type **Object Detection**.
2. Upload the folders `images` and `labels` together with `data.yaml` (drag all three in one go).
   Roboflow reads the YOLO label files and takes the class names from `data.yaml`.
3. Check a few photos: the boxes must sit on the damage, and the class list must show the six names above.

## Things to know before training

- **Splitting:** the photos were taken one per second, so neighbours are near-copies. A random split puts
  near-copies in train and test, and the test score will look better than it is. `source_map.csv` has the
  session of each photo, for a split by session.
- **swellings** appear only in session 3, so a split by whole sessions leaves none for training.
  Session 3 would have to be cut in time (for example first part train, last part test).
- **Stem breakage** has no boxes. Leave it out of the model or annotate examples first.
- **holes** and **egg** boxes are very small: about 0.2% and 0.1% of the photo (roughly 30 x 25 and
  20 x 15 pixels). Train at 640 or larger and do not shrink the photos.
- 448 more photos from the same camera are in the annotation database with status `unsure` and no boxes.
  They are not in this folder.
- 81 of the 393 photos are very blurry (they were left out of the `normal_v4` dataset for that reason).
