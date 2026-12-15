# Contributing

Include a clean and defective example in synthetic tests. Do not commit industrial photographs, model weights or licensed data. Separate threshold calibration from test labels.

## Before opening a pull request

Follow the setup in the [README](README.md), then run the offline checks from the repository root.

```bash
python -m unittest -v
python app.py --benchmark
```

Describe the behavior before and after the change, the command you ran and any remaining limitations. For benchmark changes include the input version, sample count and baseline. Explain any change in a reported metric.
