# charan_version: cwsb_v3, normal-camera model with three classes

A retrain of the normal-camera model so the device can answer **Healthy**, **Unhealthy** or
**Not relevant image**. v1 and v2 are not changed by anything in this folder.

| File | What it is |
|---|---|
| `build_dataset.py` | Builds `dataset/` and `cwsb_v3_dataset.zip` from `Data_normal_cam/` and `false_positives/` |
| `dataset/` | The photos, in `train`, `val`, `test`, each with `Healthy`, `Unhealthy`, `Not_relevant` |
| `dataset/manifest.csv` | Every file with its class, group, split and original file |
| `cwsb_v3_dataset.zip` | The dataset as one zip (296 MB), for Colab |
| `cwsb_v3_train.ipynb` | The Colab notebook: train, test, export to ONNX, download |

## The data

| Split | Healthy | Unhealthy | Not_relevant |
|---|---|---|---|
| train | 18 (+126 crops) | 364 | 305 |
| val | 2 | 53 | 67 |
| test | 8 | 51 | 67 |

- Healthy and Unhealthy are the v1 photos with **exactly the v1 split**, so v1 and v3 can be compared on the same test photos.
- Not_relevant is 439 Wikimedia Commons photos in 13 groups (paper, boards, soil, walls, floors, hands, sky, leaves,
  wooden objects, stones, cloth, tools and objects, people and rooms). Licences and authors are in
  `false_positives/web_credits.csv`.
- Photos are saved with the short side at most 768 px, as v1 did for Colab.
- `train/Healthy` holds the 18 healthy photos and 126 crops cut from them (7 per photo, names ending in
  `_tile0` to `_tile6`). The crops are used in training only; v1 used the same ones.

## How to train

1. Open `cwsb_v3_train.ipynb` in Colab and set the runtime to T4 GPU.
2. Put `cwsb_v3_dataset.zip` in the Files panel or in the top level of Google Drive.
3. Run all cells (about 30 to 60 minutes).
4. Unzip the downloaded `cwsb_v3_release.zip` here, so the files are in `charan_version/cwsb_v3/`.

## How the result is decided

The model gives three probabilities. If Not_relevant is the highest, the result is "Not relevant".
Otherwise the unhealthy score is `p_unhealthy / (p_healthy + p_unhealthy)`, and 0.50 or more means Unhealthy.

## Settings

Same as v1 (`src/train.py`, contender B): ConvNeXt-Tiny `convnext_tiny.fb_in22k_ft_in1k_384`, image size 384,
trained from ImageNet weights, seed 42, batch 16, up to 40 epochs, stop after 6 epochs without improvement.
The best epoch is chosen on validation by the mean PR-AUC of Unhealthy and Not_relevant, with the lower
validation loss winning a tie.

## Limits

- Not_relevant photos are web photos, not photos from the device camera.
- Healthy still has 28 photos from 9 plants, so false alarms on healthy stems are not expected to improve.
- The notebook was checked on a laptop with a 36-photo sample and no pretrained weights, to confirm every
  cell runs and the ONNX file matches PyTorch. The real training has not been run yet.
