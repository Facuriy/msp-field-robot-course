"""Small helpers for the MSP field-robot lab (kept short on purpose: read them!)."""
from __future__ import annotations
import csv, os, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

CLASSES = ["soil", "maize", "weed"]
COLORS = np.array([[120, 90, 60], [30, 160, 60], [230, 40, 40]], dtype=np.uint8)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- data
def load_dataset(root="data"):
    """Returns dict with lists: img (H,W,3 uint8), mask (H,W uint8), date, id."""
    root = Path(root)
    rows = list(csv.DictReader(open(root / "manifest.csv")))
    out = dict(img=[], mask=[], date=[], id=[])
    for r in rows:
        out["img"].append(np.asarray(Image.open(root / "images" / (r["id"] + ".jpg")).convert("RGB")))
        out["mask"].append(np.asarray(Image.open(root / "masks" / (r["id"] + ".png"))))
        out["date"].append(r["date"]); out["id"].append(r["id"])
    out["date"] = np.array(out["date"])
    return out


def colorize(mask):
    return COLORS[mask]


def overlay(img, mask, alpha=0.5):
    return (img * (1 - alpha) + colorize(mask) * alpha).astype(np.uint8)


# ----------------------------------------------------------- augmentation
def physical_aug(img, rng):
    """Mimic what the field does to a camera: exposure, white balance, saturation.
    img: float32 HxWx3 in [0,1]."""
    gain = rng.uniform(0.7, 1.3)                       # exposure
    wb = rng.uniform(0.85, 1.15, size=3)               # per-channel white-balance gain
    gamma = rng.uniform(0.8, 1.25)                     # contrast curve
    sat = rng.uniform(0.7, 1.3)                        # saturation
    x = np.clip(img * gain * wb, 0, 1) ** gamma
    g = x.mean(axis=2, keepdims=True)
    return np.clip(g + (x - g) * sat, 0, 1)


class SegData(torch.utils.data.Dataset):
    """Random crops for training (with flips / rot90), whole images for testing."""
    def __init__(self, ds, idx, crop=160, steps=0, physical=False, seed=0):
        self.ds, self.idx, self.crop, self.steps, self.physical = ds, list(idx), crop, steps, physical
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.steps if self.steps else len(self.idx)

    def __getitem__(self, k):
        i = self.idx[self.rng.integers(len(self.idx))] if self.steps else self.idx[k]
        img = self.ds["img"][i].astype(np.float32) / 255.0
        msk = self.ds["mask"][i].astype(np.int64)
        if self.steps:                                   # training sample
            h, w = msk.shape
            c = min(self.crop, h, w)
            y, x = self.rng.integers(0, h - c + 1), self.rng.integers(0, w - c + 1)
            img, msk = img[y:y + c, x:x + c], msk[y:y + c, x:x + c]
            if self.rng.random() < 0.5: img, msk = img[:, ::-1], msk[:, ::-1]
            if self.rng.random() < 0.5: img, msk = img[::-1], msk[::-1]
            r = self.rng.integers(4); img, msk = np.rot90(img, r), np.rot90(msk, r)
            if self.physical: img = physical_aug(img, self.rng)
        x = ((img - MEAN) / STD).transpose(2, 0, 1).copy().astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(msk))


# ------------------------------------------------------------------ model
class UNetR18(nn.Module):
    """ResNet-18 encoder (ImageNet weights) + small U-Net decoder: ~14 M parameters."""
    def __init__(self, n_classes=3, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)       # 1/2,  64 ch
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # 1/4..1/32
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d4, self.d3, self.d2, self.d1 = blk(512 + 256, 256), blk(256 + 128, 128), blk(128 + 64, 64), blk(64 + 64, 32)
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        up = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        d = self.d4(up(s4, s3)); d = self.d3(up(d, s2)); d = self.d2(up(d, s1)); d = self.d1(up(d, s0))
        return F.interpolate(self.head(d), size=(H, W), mode="bilinear", align_corners=False)


# --------------------------------------------------------------- training
def train_model(ds, train_idx, steps=300, bs=8, lr=3e-4, physical=False, dice=False, pretrained=True,
                seed=0, verbose=True):
    seed_everything(seed)
    dev = device()
    model = UNetR18(pretrained=pretrained).to(dev)
    loader = torch.utils.data.DataLoader(SegData(ds, train_idx, steps=steps * bs, physical=physical, seed=seed),
                                         batch_size=bs, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    model.train(); t0 = time.time(); hist = []
    for k, (x, y) in enumerate(loader):
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss = F.cross_entropy(out, y, ignore_index=255)      # 255 = "ignore this pixel" (pseudo-labels)
        if dice:
            valid = (y != 255).unsqueeze(1).float()
            p = out.softmax(1) * valid; oh = F.one_hot(y.clamp(max=2), 3).permute(0, 3, 1, 2).float() * valid
            inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
            loss = loss + (1 - (2 * inter + 1) / (den + 1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        hist.append(loss.item())
        if verbose and (k + 1) % max(1, steps // 5) == 0:
            print(f"  step {k + 1:4d}/{steps}  loss {np.mean(hist[-20:]):.3f}  ({time.time() - t0:.0f}s)")
    return model, hist


@torch.no_grad()
def predict(model, img_uint8):
    dev = next(model.parameters()).device
    x = ((img_uint8.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    x = torch.from_numpy(x.copy()).float().to(dev)
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    model.eval()
    return model(x)[0, :, :H, :W].softmax(0).argmax(0).cpu().numpy().astype(np.uint8)


def iou_scores(pred, gt, n=3):
    """Per-class intersection and union counts (sum them over images, then divide)."""
    inter = np.array([((pred == c) & (gt == c)).sum() for c in range(n)], dtype=np.float64)
    union = np.array([((pred == c) | (gt == c)).sum() for c in range(n)], dtype=np.float64)
    return inter, union


def evaluate(model, ds, idx):
    I = np.zeros(3); U = np.zeros(3)
    for i in idx:
        a, b = iou_scores(predict(model, ds["img"][i]), ds["mask"][i]); I += a; U += b
    iou = I / np.maximum(U, 1)
    return dict(soil=iou[0], maize=iou[1], weed=iou[2], mIoU=iou.mean())


# ------------------------------------------------------------- baseline
def exg_segment(img_uint8, thr=0.1):
    """Excess-green vegetation mask (no learning). Returns 0 = soil, 1 = vegetation."""
    x = img_uint8.astype(np.float32) / 255
    s = x.sum(2) + 1e-6
    r, g, b = x[..., 0] / s, x[..., 1] / s, x[..., 2] / s
    return ((2 * g - r - b) > thr).astype(np.uint8)


def veg_iou(pred_veg, mask):
    gt = (mask > 0)
    p = pred_veg.astype(bool)
    return (p & gt).sum() / max((p | gt).sum(), 1)


# ---------------------------------------------------------- self-training
@torch.no_grad()
def pseudo_label(model, ds, idx, threshold=0.9):
    """Teacher labels images WITHOUT using their ground truth. Pixels with confidence
    below `threshold` get 255 (= ignored in the loss). Returns a new dataset dict."""
    dev = next(model.parameters()).device
    model.eval()
    new = dict(img=list(ds["img"]), mask=list(ds["mask"]), date=ds["date"], id=ds["id"])
    kept = []
    for i in idx:
        x = ((ds["img"][i].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        x = torch.from_numpy(x.copy()).float().to(dev)
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (-W) % 32, 0, (-H) % 32), mode="reflect")
        p = model(x)[0, :, :H, :W].softmax(0)
        conf, lab = p.max(0)
        lab = lab.cpu().numpy().astype(np.uint8); conf = conf.cpu().numpy()
        lab[conf < threshold] = 255
        new["mask"][i] = lab; kept.append(float((lab != 255).mean()))
    return new, float(np.mean(kept))


# ------------------------------------------------------------------ plots
def soil_color_stats(ds):
    """Mean red/green ratio of soil pixels per date (a neutral grey soil gives about 1.0)."""
    out = {}
    for d in sorted(set(ds["date"])):
        r = []
        for i in np.where(ds["date"] == d)[0]:
            m = ds["mask"][i] == 0
            if m.sum() > 200:
                px = ds["img"][i][m].astype(np.float32)
                r.append(px[:, 0].mean() / px[:, 1].mean())
        out[d] = float(np.mean(r))
    return out


def gallery(ds, per_date=3, seed=1):
    import matplotlib.pyplot as plt
    dates = sorted(set(ds["date"])); rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(len(dates), per_date * 2, figsize=(3.2 * per_date * 2, 1.9 * len(dates)))
    for r, d in enumerate(dates):
        for c, i in enumerate(rng.choice(np.where(ds["date"] == d)[0], per_date, replace=False)):
            ax[r, 2 * c].imshow(ds["img"][i]); ax[r, 2 * c + 1].imshow(overlay(ds["img"][i], ds["mask"][i], 0.55))
            ax[r, 2 * c].set_ylabel(d, fontsize=9) if c == 0 else None
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.suptitle("RGB crops and their labels   (brown = soil, green = maize, red = weed)", y=1.0)
    fig.tight_layout(); return fig


def show_predictions(model, ds, idx, n=4, seed=0):
    import matplotlib.pyplot as plt
    idx = np.random.default_rng(seed).choice(idx, min(n, len(idx)), replace=False)
    fig, ax = plt.subplots(3, len(idx), figsize=(3.6 * len(idx), 5.6), squeeze=False)
    for c, i in enumerate(idx):
        p = predict(model, ds["img"][i])
        ax[0, c].imshow(ds["img"][i]); ax[1, c].imshow(colorize(ds["mask"][i])); ax[2, c].imshow(colorize(p))
        ax[0, c].set_title(str(ds["date"][i]), fontsize=9)
    for r, t in enumerate(["image", "truth", "model"]): ax[r, 0].set_ylabel(t)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); return fig


def table(rows, cols=("soil", "maize", "weed", "mIoU")):
    """Print a dict of {name: scores} as a small text table."""
    w = max(len(k) for k in rows) + 2
    print(" " * w + "".join(f"{c:>8}" for c in cols))
    for k, v in rows.items():
        print(f"{k:<{w}}" + "".join(f"{v[c]:8.3f}" for c in cols))
