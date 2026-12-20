"""Rebuild the README interval chart from the aggregate benchmark, offline."""
import json
from pathlib import Path


def chart(report):
    policies = report["hazelnut"]["resnet18"]["calibration"]["policies"]
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 328" role="img"
 aria-labelledby="title desc">
<title id="title">Hazelnut recall over 200 calibration samples</title>
<desc id="desc">Each line spans the 10th to 90th percentile. Dots show medians. More calibration images narrow the range.</desc>
<rect width="900" height="328" rx="14" fill="#0d192a"/>
<g font-family="system-ui, sans-serif" fill="#edf5ff" font-size="16">
<text x="32" y="38" fill="#7fe6cc" font-size="14" letter-spacing="2">MVTEC AD  /  HAZELNUT  /  RESNET-18</text>
<text x="32" y="76" font-size="26" font-weight="650">How much does recall depend on the calibration set?</text>
<text x="32" y="105" fill="#b9cce3">200 resamples · Bar spans p10 to p90 · Dot marks the median · Same 70 defects</text>''']

    def x(rate):
        return 253 + (rate - .60) * 1040

    for tick in range(60, 101, 10):
        pos = x(tick / 100)
        parts.append(f'<path d="M{pos:.1f} 140v135" stroke="#334660"/>')
        parts.append(f'<text x="{pos:.1f}" y="303" text-anchor="middle" fill="#b9cce3">{tick}%</text>')
    for i, (key, label) in enumerate([("percentile_20", "Percentile · 20"),
                                      ("conformal_20", "Conformal · 20"),
                                      ("conformal_100", "Conformal · 100")]):
        lo, mid, hi = policies[key]["p10_p50_p90"]["recall"]
        if not .60 <= lo <= mid <= hi <= 1:
            raise ValueError("Update the recall axis for this report")
        y = 158 + 48 * i
        color = ["#ffbf87", "#8ebcff", "#72e1c6"][i]
        parts.extend([
            f'<text x="32" y="{y+6}">{label}</text>',
            f'<path d="M{x(lo):.2f} {y}H{x(hi):.2f}" stroke="{color}" stroke-width="8" stroke-linecap="round"/>',
            f'<circle cx="{x(mid):.2f}" cy="{y}" r="8" stroke="#0d192a" stroke-width="3" fill="{color}"/>',
            f'<text x="864" text-anchor="end" y="{y+6}" fill="{color}">{lo:.1%} – {hi:.1%}</text>',
        ])
    return "\n".join(parts + ["</g></svg>\n"])


if __name__ == "__main__":
    data = json.loads(Path("benchmarks/calibration.json").read_text())
    Path("benchmarks/calibration.svg").write_text(chart(data))
