"""Image-level anomaly detection with a normal-only patch memory."""
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from calibration import cutoff

SIZE = 128
GRID = 16


def sample(seed, defect=False):
    """Generate brushed panels with lighting variation and occasional scratches."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((SIZE, SIZE))
    v = (133 + rng.uniform(-20, 20) + 9 * np.sin(y * 1.4 + rng.random())
         + rng.normal(0, 5, (SIZE, SIZE)) + (x - 64) * rng.uniform(-.3, .3))
    if defect:
        a, b = rng.integers(15, 80, 2)
        mark = (abs((x - a) * .7 - (y - b)) < rng.uniform(.7, 2.5)) & (x >= a) & (x < a + 35)
        v[mark] -= rng.uniform(18, 90)
    return Image.fromarray(np.clip(v, 0, 255).astype("uint8")).convert("RGB")


def preprocess(image):
    return np.asarray(image.convert("RGB").resize((SIZE, SIZE)), dtype=np.float32) / 255


def texture(x):
    def patches(z):
        return z.reshape(GRID, 8, GRID, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    g = x.mean(2)
    cells = patches(g)
    return np.stack([cells.mean(1), cells.std(1), cells.min(1), cells.max(1),
                     *(patches(np.abs(d)).mean(1) for d in np.gradient(g))], axis=1)


class ResNetPatches:
    """PatchCore variant with pooled intermediate ResNet-18 features."""
    def __init__(self, pretrained=True):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        self.torch = torch
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.early = torch.nn.Sequential(*list(model.children())[:6]).eval()
        self.late = model.layer3.eval()

    def __call__(self, x):
        t = self.torch
        f = t.nn.functional
        with t.inference_mode():
            z = (t.from_numpy(x) - t.tensor([.485, .456, .406])) / t.tensor([.229, .224, .225])
            a = self.early(z.permute(2, 0, 1)[None])
            b = self.late(a)
            maps = [f.interpolate(f.avg_pool2d(m, 3, 1, 1), (GRID, GRID),
                                  mode="bilinear", align_corners=False) for m in (a, b)]
            return t.cat(maps, 1).flatten(2)[0].T.contiguous().numpy()


def coreset(features, count):
    """Farthest-first coverage in a seeded random projection, retain full vectors."""
    rng = np.random.default_rng(42)
    if features.shape[1] > 32:
        features32 = features @ rng.standard_normal((features.shape[1], 32)).astype("float32")
    else:
        features32 = features
    indices = []
    nearest = np.full(len(features), np.inf)
    idx = 0
    for _ in range(min(count, len(features))):
        indices.append(idx)
        d = features32 - features32[idx]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", d, d))
        if nearest.max() == 0:
            break
        idx = int(nearest.argmax())
    return features[indices]


class Inspector:
    def __init__(self, normal, calibration, extractor=texture, budget=256, method="percentile", alpha=.05):
        if not normal or not calibration:
            raise ValueError("Separate fit and calibration images required")
        self.extract = extractor
        x = [preprocess(im) for im in normal]
        self.reference = np.mean(x, axis=0)
        self.bank = coreset(np.vstack([extractor(im) for im in x]), budget)
        self.norms = (self.bank ** 2).sum(1)
        self.calibration = [self.score(im)["score"] for im in calibration]
        self.method, self.alpha = method, alpha
        self.threshold = cutoff(self.calibration, method, alpha)

    def score(self, image):
        start = perf_counter()
        x = preprocess(image)
        q = self.extract(x)
        d2 = (q ** 2).sum(1)[:, None] + self.norms - 2 * (q @ self.bank.T)
        heat = np.sqrt(np.maximum(d2.min(1), 0)).reshape(GRID, GRID)
        return dict(score=float(heat.max()), pixel=float(np.abs(x - self.reference).max()),
                    heat=heat.tolist(), ms=(perf_counter() - start) * 1000)


def dataset(root=None, calibration_count=None):
    if calibration_count not in (None, 20, 100):
        raise ValueError("Choose 20 or 100 calibration images")
    if root is None:
        seeds = list(range(32, 52))
        if calibration_count == 100:
            seeds.extend(range(152, 232))
        return ([sample(i) for i in range(32)], [sample(i) for i in seeds],
                [(sample(i, i % 2), i % 2) for i in range(52, 152)])
    root = Path(root)

    def read(path):
        with Image.open(path) as im:
            return im.convert("RGB").resize((SIZE, SIZE))

    paths = sorted((root / "train/good").glob("*.png"))
    np.random.default_rng(42).shuffle(paths)
    test = sorted((root / "test").glob("*/*.png"))
    if len(paths) < 10 or len({p.parent.name == "good" for p in test}) != 2:
        raise ValueError("Expected train/good and test/{good,defect} PNGs in one MVTec category")
    train = [read(p) for p in paths[:100]]
    split = len(train) // 5
    if calibration_count and len(paths) < 80 + calibration_count:
        raise ValueError("Need 80 fit images plus the requested calibration images")
    calibration = train[:split]
    if calibration_count == 100:
        calibration.extend(read(p) for p in paths[100:180])
    return train[split:], calibration, [(read(p), int(p.parent.name != "good")) for p in test]


def benchmark(model, test, *, rows=None):
    if rows is None:
        rows = [model.score(im) for im, _ in test]
    truth = np.array([label for _, label in test])
    flags = np.array([r["score"] > model.threshold for r in rows])
    return dict(images=len(rows), threshold=model.threshold,
                **{key + "_auc": float(roc_auc_score(truth, [r[key] for r in rows]))
                   for key in ("pixel", "score")},
                recall=float(flags[truth == 1].mean()), false_alarm=float(flags[truth == 0].mean()),
                **{f"p{k}_ms": float(np.percentile([r["ms"] for r in rows], k)) for k in (50, 95)})
