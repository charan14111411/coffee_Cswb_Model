# Cell 7 - test report PDF for cwsb_v3 (paste this into a new cell at the end of the notebook and run it)
# Needs only: the dataset zip or the unpacked dataset in /content, and /content/cwsb_v3/cwsb_v3.pt
import csv, zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from torchvision import transforms

SPLIT = 'test'                 # 'test' = photos never used in training. 'val' also works.
T_UNHEALTHY = 0.50
CONTENT = Path('/content')
DATA = CONTENT / 'cwsb_v3_work' / 'dataset'
MODEL_DIR = CONTENT / 'cwsb_v3'
PDF = MODEL_DIR / f'cwsb_v3_{SPLIT}_report.pdf'

if not DATA.exists():
    with zipfile.ZipFile(CONTENT / 'cwsb_v3_dataset.zip') as z:
        z.extractall(CONTENT / 'cwsb_v3_work')

ckpt = torch.load(MODEL_DIR / 'cwsb_v3.pt', map_location='cpu', weights_only=False)
CLASSES, IMG = ckpt['classes'], ckpt['img']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
net = timm.create_model(ckpt['backbone'], pretrained=False, num_classes=len(CLASSES))
net.load_state_dict(ckpt['state_dict'])
net.eval().to(device)

crop_tf = transforms.Compose([transforms.Resize(IMG + 32), transforms.CenterCrop(IMG)])
norm_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
NICE = {'Healthy': 'Healthy', 'Unhealthy': 'Unhealthy', 'Not_relevant': 'Not relevant'}


def check(path):
    """Returns the 384 crop, the three probabilities, the result, the unhealthy score and the heatmap."""
    crop = crop_tf(Image.open(path).convert('RGB'))
    x = norm_tf(crop).unsqueeze(0).to(device)
    feat = net.forward_features(x).detach().requires_grad_(True)
    logits = net.forward_head(feat)
    p = torch.softmax(logits, 1)[0].detach().cpu().numpy()
    score = float(p[1] / (p[0] + p[1] + 1e-12))
    result = 'Not_relevant' if int(p.argmax()) == 2 else 'Unhealthy' if score >= T_UNHEALTHY else 'Healthy'
    logits[0, CLASSES.index(result)].backward()                      # Grad-CAM for the result that is shown
    weight = feat.grad.mean((2, 3), keepdim=True)
    cam = F.relu((weight * feat).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG, IMG), mode='bicubic', align_corners=False)[0, 0].clamp(min=0).detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    return np.asarray(crop), p, result, score, cam


rows = [r for r in csv.DictReader(open(DATA / 'manifest.csv', encoding='utf-8')) if r['split'] == SPLIT and r['kind'] == 'photo']
items = []
for i, r in enumerate(rows, 1):
    crop, p, result, score, cam = check(DATA / r['file'])
    items.append({'file': r['file'], 'true': r['label'], 'result': result, 'score': score, 'p': p, 'crop': crop, 'cam': cam})
    if i % 25 == 0 or i == len(rows):
        print(f'checked {i} of {len(rows)} photos')

table = np.zeros((3, 3), int)
for it in items:
    table[CLASSES.index(it['true']), CLASSES.index(it['result'])] += 1
wrong = [it for it in items if it['true'] != it['result']]
right = [it for it in items if it['true'] == it['result']]
ordered = wrong + sorted(right, key=lambda it: (CLASSES.index(it['true']), it['file']))     # wrong photos first

with PdfPages(PDF) as pdf:
    # page 1: summary
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.94, 'CWSB v3 test report', fontsize=20, weight='bold')
    fig.text(0.08, 0.915, f"Normal-camera model with three classes. {len(items)} '{SPLIT}' photos, never used in training.", fontsize=10)
    lines = [f'Correct: {int(np.trace(table))} of {int(table.sum())} photos',
             f'Infected stems called Unhealthy: {table[1, 1]} of {table[1].sum()}',
             f'Healthy stems called Healthy: {table[0, 0]} of {table[0].sum()}',
             f'Non-stem photos called Not relevant: {table[2, 2]} of {table[2].sum()}']
    for k, line in enumerate(lines):
        fig.text(0.08, 0.87 - k * 0.025, line, fontsize=12, weight='bold' if k == 0 else 'normal')
    ax = fig.add_axes([0.08, 0.60, 0.84, 0.14])
    ax.axis('off')
    cells = [[NICE[c]] + [str(v) for v in table[i]] for i, c in enumerate(CLASSES)]
    tb = ax.table(cellText=cells, colLabels=['True class  \\  Model result'] + [NICE[c] for c in CLASSES], loc='center', cellLoc='center',
                  colWidths=[0.37, 0.21, 0.21, 0.21])
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.8)
    for i in range(3):
        tb[i + 1, i + 1].set_facecolor('#d9f2d9')
    fig.text(0.08, 0.56, f'Wrong photos ({len(wrong)}), shown first on the next pages:', fontsize=11, weight='bold')
    for k, it in enumerate(wrong[:28]):
        fig.text(0.08, 0.535 - k * 0.017, f"{Path(it['file']).name}   true: {NICE[it['true']]}   model: {NICE[it['result']]}   "
                 f"(H {it['p'][0]:.2f}, U {it['p'][1]:.2f}, N {it['p'][2]:.2f})", fontsize=8)
    fig.text(0.08, 0.05, 'Rule: Not relevant if it has the highest probability. Otherwise unhealthy score = U / (H + U); '
             f'{T_UNHEALTHY:.2f} or more is Unhealthy.\nH, U, N = probability of Healthy, Unhealthy, Not relevant. '
             'Heatmap: red = the area that pushed the model to its result.', fontsize=8)
    pdf.savefig(fig); plt.close(fig)

    # photo pages: 8 photos per page, each with its heatmap
    PER = 8
    for start in range(0, len(ordered), PER):
        fig, axes = plt.subplots(4, 4, figsize=(8.27, 11.69))
        for ax in axes.flat:
            ax.axis('off')
        for j, it in enumerate(ordered[start:start + PER]):
            a, b = axes[j // 2, (j % 2) * 2], axes[j // 2, (j % 2) * 2 + 1]
            ok = it['true'] == it['result']
            a.imshow(it['crop'])
            a.set_title(f"{Path(it['file']).name[:26]}\ntrue: {NICE[it['true']]}", fontsize=7)
            b.imshow(it['crop']); b.imshow(it['cam'], cmap='jet', alpha=0.45, vmin=0, vmax=1)
            b.set_title(f"{'CORRECT' if ok else 'WRONG'}: {NICE[it['result']]}\nH {it['p'][0]:.2f}  U {it['p'][1]:.2f}  N {it['p'][2]:.2f}",
                        fontsize=7, color='green' if ok else 'red', weight='bold')
        fig.suptitle(f'CWSB v3 {SPLIT} photos {start + 1} to {min(start + PER, len(ordered))} of {len(ordered)}', fontsize=9, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        pdf.savefig(fig, dpi=110); plt.close(fig)

print(f'{PDF.name}: {PDF.stat().st_size / 1e6:.1f} MB, {1 + (len(ordered) + PER - 1) // PER} pages | correct {int(np.trace(table))} of {int(table.sum())}')
try:
    from google.colab import files
    files.download(str(PDF))
except Exception as e:
    print('Download it from the Files panel:', PDF, '|', e)
