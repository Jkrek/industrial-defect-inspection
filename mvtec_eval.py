"""Non-commercial MVTec AD comparison. Report only aggregate metrics."""
import json
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, snapshot_download
import numpy as np
from PIL import Image
from inspection import Inspector, ResNetPatches, benchmark, texture, SIZE

REPO = "foersben/mvtec-ad"


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((SIZE, SIZE))


if __name__ == "__main__":
    info = HfApi().dataset_info(REPO)
    results = {"source": REPO, "revision": info.sha}
    deep = ResNetPatches()
    for name, counts in [("bottle", (209, 83, 20)), ("hazelnut", (391, 110, 40))]:
        paths = [s.rfilename for s in info.siblings if s.rfilename.lower().endswith((".png", ".jpg", ".jpeg"))]
        normal = sorted(p for p in paths if p.startswith(name + "/train/good/"))
        test = sorted(p for p in paths if p.startswith(name + "/test/"))
        if (len(normal), len(test), sum("/good/" in p for p in test)) != counts:
            raise ValueError(f"Unexpected split sizes: {name} {len(normal)} {len(test)}")
        np.random.default_rng(42).shuffle(normal)
        base = Path(snapshot_download(REPO, repo_type="dataset", revision=info.sha,
                                      max_workers=4, allow_patterns=normal[:100] + test))
        train = [read_image(base / p) for p in normal[:100]]
        labeled = [(read_image(base / p), int(PurePosixPath(p).parent.name != "good")) for p in test]
        results[name] = {}
        for tag, fn in [("texture", texture), ("resnet18", deep)]:
            result = benchmark(Inspector(train[20:], train[:20], fn), labeled)
            results[name][tag] = result
            print(name, tag, json.dumps(result), flush=True)
    Path("results.json").write_text(json.dumps(results, indent=2))
