# Industrial defect inspection

**A detector with 0.986 AUROC still missed 14 of 70 defective hazelnuts.** Eight misses were cuts. This project uses a [PatchCore](https://arxiv.org/abs/2106.08265) variant to test how the choice of clean reference images changes which defects get flagged.

[Calibration study](#how-stable-is-the-threshold) · [Try the dashboard](#run-the-dashboard) · [Reproduce the benchmark](#reproduce-the-two-category-experiment)

## Investigate a simulated shift

Choose **Line 4** and **Faint scratch** in the [dashboard](#run-the-dashboard). Inspect the patch, review simulated maintenance events and compare a single investigator with a six-role panel. Export a report with source IDs and votes.

**Result** · On 12 policy cases the panel scored 5/12, compared with 3/12 for a single investigator and 12/12 for the rules. Requiring an escalation reference raised procedure coverage from 9/12 to 12/12. The app keeps decisions under human review. [Experiment, limitations and replay instructions](INVESTIGATION.md)

![Synthetic panel examples, patch heatmaps and missed defect](demo.gif)

## Real inspection images

[Benchmark run](https://github.com/Jkrek/industrial-defect-inspection/actions/runs/49469285072) · [Full metrics](benchmarks/mvtec.json)

| MVTec AD category | Test images | Pixel AUROC | Texture AUROC | ResNet AUROC | ResNet recall | False alarm rate |
|---|---:|---:|---:|---:|---:|---:|
| Bottle | 83 | 0.856 | 0.910 | 0.993 | 98.4% | 5.0% |
| Hazelnut | 110 | 0.890 | 0.916 | 0.986 | 80.0% | 2.5% |

The ResNet variant ranked defects well in both categories. At the 95th percentile of 20 calibration scores, it missed **14 of 70 defective hazelnuts** and **1 of 63 defective bottles**. A threshold chosen on one small sample needs additional validation before deployment. On this CPU runner, p95 scoring latency was 9.1–9.5 ms for ResNet versus 0.63 ms for texture.

## How stable is the threshold?

[Reproducible run](https://github.com/Jkrek/industrial-defect-inspection/actions/runs/50696593403) · [Metrics by defect and feature extractor](benchmarks/calibration.json) · [Threshold code](calibration.py)

![Hazelnut recall across 200 calibration subsets. The conformal p10 to p90 range narrows from 65.7–95.7% to 78.6–81.4% when increasing the sample from 20 to 100.](benchmarks/calibration.svg)

The chart holds the fitted patch bank and test images fixed. Each of 200 seeded permutations draws 20 and 100 clean images without replacement from the same pool of 120. The smaller set is nested in the larger one. The ranges describe sensitivity to calibration choices. Overlapping draws cannot establish performance at a new factory.

On the **fixed split**, these are the ResNet-18 counts for the same 193 test images.

| Threshold | Bottle misses / 63 | False alarms / 20 | Hazelnut misses / 70 | False alarms / 40 |
|---|---:|---:|---:|---:|
| 95th percentile, 20 normals | 1 | 1 | 14 | 1 |
| Conformal, 20 normals | 2 | 1 | 18 | 0 |
| Conformal, 100 normals | 1 | 1 | 15 | 1 |

**Where the detector struggles.** At the original threshold it missed 8/17 cuts, 4/18 cracks, 2/17 print defects and 0/18 holes. More calibration data stabilized recall, yet the fixed split still missed 9/17 cuts. I would evaluate finer patch resolution on new cut examples before changing the default.

**How the rule works.** Following [Bates et al.](https://arxiv.org/abs/2104.08279), the split-conformal option flags a score when (1 + the number of clean calibration scores at least as large) / (n + 1) is at most 0.05. With 20 images that means exceeding the maximum. With 100 it means exceeding the 96th smallest. Ties stay accepted. Assuming exchangeable normal calibration and future images with a separately fitted model, the bound applies marginally to a new normal image. A particular calibration split can exceed 5% false alarms. The method gives no recall guarantee.

## Run the dashboard

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python app.py
```

Open [localhost:8080](http://localhost:8080). Switch between the clean and scratched panel, then try **Faint scratch**. The default detector misses this example. The overlay shows distances on a 16 × 16 grid, not a pixel-level segmentation.

Try the larger calibration set with `CALIBRATION=conformal CALIBRATION_COUNT=100 python app.py`. Use `--benchmark` to see aggregate metrics. The dashboard and POST response identify the active rule and sample count. The original percentile rule remains the default. Synthetic calibration expands with clean seeds 152–231, leaving fit and test seeds unchanged.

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

The first run downloads torchvision’s ImageNet ResNet-18 weights. The [PatchCore](https://arxiv.org/abs/2106.08265) variant pools layer 2 and 3 features, projects them for farthest-first selection and searches the original vectors. It uses maximum nearest-neighbor distance without neighborhood reweighting. The default split uses up to 100 shuffled normal images with one fifth reserved for calibration. Explicitly selecting 20 or 100 via CALIBRATION_COUNT requires 80 fit images plus that many calibration images. All test PNGs are scored. Unset FEATURES to run the texture comparison on the same data.

## API and monitoring

```bash
curl --data-binary @panel.png http://localhost:8080/inspect
curl http://localhost:8080/metrics
```

POST accepts raw JPEG or PNG bytes up to 4 MiB and 12 megapixels. The response includes the score, threshold, alert, heat grid, preview and latency. GET reports per-process counts and p95 over the last 100 requests. Alert volume alone cannot measure accuracy without labels.

The 128 × 128 resize loses fine detail. These synthetic results do not establish factory performance. Validate separately for each material, camera and lighting setup. Keep this experimental service local.

### Reproduce the two-category experiment

For non-commercial research only. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Bergmann et al., CVPR 2019, is provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [public image mirror](https://huggingface.co/datasets/foersben/mvtec-ad) is used for convenience. No images are committed.

After installing the deep requirements, install `huggingface_hub` and run `python mvtec_eval.py`. The script pins the mirror revision and shuffles normal paths with seed 42. Positions 20–99 fit the bank. Positions 0–19 followed by 100–199 form the calibration pool. Each fixed policy takes its first 20 or 100 images from this pool. The test split stays separate. Compare results.json with [the saved run](benchmarks/calibration.json). Run `python plot_calibration.py` to rebuild the chart from the saved metrics. File order and resizing can differ from a local PNG run.

## Local service monitoring

Run `docker compose up --build -d`, then `python load_demo.py`. The benchmark warms up the synthetic detector, alternates two known examples and checks each response at one and four concurrent clients. It measures end-to-end latency over loopback, including preview encoding. The default Gunicorn configuration runs one worker with two threads. The in-memory counters are per process.

[Prometheus](http://localhost:9090) scrapes `/prometheus` every five seconds. Try `sum by (result) (inspection_decisions_total)` for decision counts, or `histogram_quantile(0.95, rate(inspection_seconds_bucket[5m]))` for recent model latency. The readiness check is available at `/ready`. No image data is exported as metrics. Stop the stack with `docker compose down`. Keep these demo services on loopback.
