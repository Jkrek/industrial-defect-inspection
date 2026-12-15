# Industrial defect inspection

**How small a scratch can a normal-only detector catch?** Fit a bank of patches from clean images, inspect a panel in the browser and see which region triggered review. Compare a fast texture descriptor with a pretrained PatchCore variant and a pixel baseline.

![Synthetic panel examples, patch heatmaps and missed defect](demo.gif)

## Real inspection images

[Benchmark run](https://github.com/Jkrek/industrial-defect-inspection/actions/runs/49469285072) · [Full metrics](benchmarks/mvtec.json)

| MVTec AD category | Test images | Pixel AUROC | Texture AUROC | ResNet AUROC | ResNet recall | False alarm rate |
|---|---:|---:|---:|---:|---:|---:|
| Bottle | 83 | 0.856 | 0.910 | 0.993 | 98.4% | 5.0% |
| Hazelnut | 110 | 0.890 | 0.916 | 0.986 | 80.0% | 2.5% |

The ResNet variant ranked defects well in both categories. At the 95th percentile of 20 calibration scores, it missed **14 of 70 defective hazelnuts** and **1 of 63 defective bottles**. A threshold chosen on one small sample needs additional validation before deployment. On this CPU runner, p95 scoring latency was 9.1–9.5 ms for ResNet versus 0.63 ms for texture.

## Run the dashboard

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python app.py
```

Open [localhost:8080](http://localhost:8080). Switch between the clean and scratched panel, then try **Faint scratch**. The default detector misses this example. The overlay shows distances on a 16 × 16 grid, not a pixel-level segmentation.

Alternatively run `docker build -t inspection .` and `docker run --rm -p 127.0.0.1:8080:8080 inspection` for the lightweight demo.

```mermaid
flowchart TD
  A[Normal training images] --> B[Local descriptors]
  B --> C[256 representative patches]
  D[New image] --> E[Nearest patch distances]
  C --> E
  E --> F[Heatmap and max distance]
  G[Held-out normal scores] --> H[95th percentile threshold]
  F --> I[Review decision]
  H --> I
```

## Synthetic benchmark

Run `python app.py --benchmark`. Seeds 0–31 build the reference, 32–51 calibrate the threshold and 52–151 supply 50 clean and 50 scratched images. No defect labels enter the fit.

| Method | Image AUROC | Recall | False alarm rate |
|---|---:|---:|---:|
| Maximum pixel deviation from mean image | 0.9468 | — | — |
| Texture patch memory | 0.9860 | 94% | 14% |
| ResNet-18 patch memory | 1.0000 | 100% | 4% |

[The CPU benchmark in CI](https://github.com/Jkrek/industrial-defect-inspection/actions/runs/49464310468) measured p95 latency of 0.46 ms for texture and 6.32 ms for ResNet-18 on the same runner. Perfect ranking on these simple scratches still left two false alarms at the calibration threshold.

Local texture scoring took **0.46 ms median and 3.28 ms p95** on one CPU run, including resizing and feature extraction, excluding HTTP and file decoding. Timing varies by machine. Twenty calibration images give a noisy threshold. A nominal 5% upper tail yielded seven false alarms among 50 clean test images.

## Evaluate a real category

Obtain [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) under its dataset terms. Keep the data outside the repository. Point MVTEC to one unpacked category with train/good and test subdirectories.

```bash
pip install -r requirements-deep.txt
export MVTEC=/path/to/mvtec/bottle
export FEATURES=resnet
OPENBLAS_NUM_THREADS=1 python app.py --benchmark
python app.py
```

The first run downloads torchvision’s ImageNet ResNet-18 weights. The [PatchCore](https://arxiv.org/abs/2106.08265) variant pools layer 2 and 3 features, projects them for farthest-first selection and searches the original vectors. It uses maximum nearest-neighbor distance without neighborhood reweighting. The fit uses up to 100 shuffled normal images with one fifth reserved for calibration. All test PNGs are scored. Unset FEATURES to run the texture comparison on the same data.

## API and monitoring

```bash
curl --data-binary @panel.png http://localhost:8080/inspect
curl http://localhost:8080/metrics
```

POST accepts raw JPEG or PNG bytes up to 4 MiB and 12 megapixels. The response includes the score, threshold, alert, heat grid, preview and latency. GET reports per-process counts and p95 over the last 100 requests. Alert volume alone cannot measure accuracy without labels.

The 128 × 128 resize loses fine detail. These synthetic results do not establish factory performance. Validate separately for each material, camera and lighting setup. Keep this experimental service local.

### Reproduce the two-category experiment

For non-commercial research only. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Bergmann et al., CVPR 2019, is provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [public image mirror](https://huggingface.co/datasets/foersben/mvtec-ad) is used for convenience. No images are committed.

After installing the deep requirements, install `huggingface_hub` and run `python mvtec_eval.py`. Each category uses 80 normal fit images, 20 separate calibration images and the full test split. The report records the mirror revision. File order and resizing can differ from a local PNG run.

## Local service monitoring

Run `docker compose up --build -d`, then `python load_demo.py`. The benchmark warms up the synthetic detector, alternates two known examples and checks each response at one and four concurrent clients. It measures end-to-end latency over loopback, including preview encoding. The default Gunicorn configuration runs one worker with two threads. The in-memory counters are per process.

[Prometheus](http://localhost:9090) scrapes `/prometheus` every five seconds. Try `sum by (result) (inspection_decisions_total)` for decision counts, or `histogram_quantile(0.95, rate(inspection_seconds_bucket[5m]))` for recent model latency. The readiness check is available at `/ready`. No image data is exported as metrics. Stop the stack with `docker compose down`. Keep these demo services on loopback.
