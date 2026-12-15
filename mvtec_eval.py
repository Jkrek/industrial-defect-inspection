"""Non-commercial MVTec AD comparison. Persist only aggregate metrics."""
import json
from io import BytesIO
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from inspection import Inspector, ResNetPatches, benchmark, texture, SIZE

REPO = "BrachioLab/mvtec-ad"


def read_split(info, split):
    shards = sorted(s.rfilename for s in info.siblings
                    if s.rfilename.startswith("data/" + split + "-") and s.rfilename.endswith(".parquet"))
    if not shards:
        raise ValueError("Missing split " + split)
    for name in shards:
        path = hf_hub_download(REPO, name, repo_type="dataset", revision=info.sha)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["image", "label"]):
            for row in batch.to_pylist():
                with Image.open(BytesIO(row["image"]["bytes"])) as im:
                    yield im.convert("RGB").resize((SIZE, SIZE)), row["label"]


if __name__ == "__main__":
    info = HfApi().dataset_info(REPO)
    results = {"source": REPO, "revision": info.sha}
    deep = ResNetPatches()
    for name, counts in [("bottle", (209, 83, 20)), ("hazelnut", (391, 110, 40))]:
        train = list(read_split(info, name + ".train"))
        test = list(read_split(info, name + ".test"))
        normal = {y for _, y in train}
        if len(normal) != 1 or (len(train), len(test), sum(y in normal for _, y in test)) != counts:
            raise ValueError(f"Unexpected labels or split sizes: {name} {normal} {len(train)} {len(test)}")
        test = [(im, int(y not in normal)) for im, y in test]
        indices = np.random.default_rng(42).permutation(len(train))[:100]
        fit = [train[i][0] for i in indices[20:]]
        calibration = [train[i][0] for i in indices[:20]]
        results[name] = {}
        for tag, fn in [("texture", texture), ("resnet18", deep)]:
            result = benchmark(Inspector(fit, calibration, fn), test)
            results[name][tag] = result
            print(name, tag, json.dumps(result), flush=True)
    Path("results.json").write_text(json.dumps(results, indent=2))
