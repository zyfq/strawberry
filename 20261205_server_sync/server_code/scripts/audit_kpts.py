"""Keypoint label audit for the strawberry seg-pose dataset.

Reads the custom label lines (`id: <cls> bbox: ... keypoints: ... segmentations: ...`) and reports:

* instance / visibility statistics per keypoint,
* how often the picking point falls inside its own polygon mask,
* bbox size distribution (in pixels at a given --imgsz),
* optionally renders random samples with boxes, mask outlines and keypoints.

Usage:
    python scripts/audit_kpts.py --labels /root/autodl-tmp/strawberry_segpose/labels/train --imgsz 960
    python scripts/audit_kpts.py --labels ... --images /root/autodl-tmp/strawberry_segpose/images/train \\
        --draw 50 --out /root/autodl-tmp/audit
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

KEY_RE = re.compile(r"keypoints: (.*?) segmentations:")
BBOX_RE = re.compile(r"bbox: ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+)")
SEG_RE = re.compile(r"segmentations: (.*)")


def parse_line(line: str):
    """Parse one label line into cls, bbox (cx, cy, w, h), keypoints (n, 3) and polygon points (m, 2)."""
    if not line.strip():
        return None
    b = BBOX_RE.search(line)
    k = KEY_RE.search(line)
    s = SEG_RE.search(line)
    if not b or not k or not s:
        return None
    cls = int(line.split("id:")[1].split("bbox:")[0].strip())
    bbox = np.array([float(x) for x in b.groups()], dtype=np.float32)
    kp = np.array([float(x) for x in k.group(1).split()], dtype=np.float32).reshape(-1, 3)
    poly = np.array([float(x) for x in s.group(1).split()], dtype=np.float32).reshape(-1, 2)
    return cls, bbox, kp, poly


def point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    """Ray casting test."""
    x, y = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="label split directory (labels/train)")
    ap.add_argument("--images", default=None, help="image dir for --draw")
    ap.add_argument("--imgsz", type=int, default=960, help="reference input size for pixel stats")
    ap.add_argument("--draw", type=int, default=0, help="render N random samples")
    ap.add_argument("--out", default="audit_out", help="output dir for rendered samples")
    args = ap.parse_args()

    files = sorted(Path(args.labels).glob("*.txt"))
    if not files:
        raise SystemExit(f"no label files in {args.labels}")

    n_inst = 0
    vis_counter = Counter()
    kpt_inside = [0, 0]
    kpt_total = [0, 0]
    widths, heights = [], []
    stem_len = []
    empty_files = 0
    samples = []

    for f in files:
        lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
        if not lines:
            empty_files += 1
            continue
        rows = [r for r in (parse_line(ln) for ln in lines) if r is not None]
        if args.draw and random.random() < min(1.0, args.draw / max(len(files), 1)):
            samples.append((f, rows))
        for cls, bbox, kp, poly in rows:
            n_inst += 1
            widths.append(float(bbox[2]))
            heights.append(float(bbox[3]))
            vis = tuple(int(v) for v in kp[:, 2])
            vis_counter[vis] += 1
            for i in range(kp.shape[0]):
                if kp[i, 2] > 0:
                    kpt_total[i] += 1
                    if point_in_polygon(kp[i, :2], poly):
                        kpt_inside[i] += 1
            if kp.shape[0] >= 2 and kp[0, 2] > 0 and kp[1, 2] > 0:
                stem_len.append(float(np.linalg.norm(kp[1, :2] - kp[0, :2])))

    def pct(a: float, b: float) -> str:
        return f"{100 * a / b:.1f}%" if b else "n/a"

    print(f"files        : {len(files)}  (empty: {empty_files})")
    print(f"instances    : {n_inst}")
    for i in range(len(kpt_total)):
        print(
            f"keypoint {i}   : visible {kpt_total[i]} ({pct(kpt_total[i], n_inst)}), "
            f"inside own mask {pct(kpt_inside[i], kpt_total[i])}"
        )
    print(f"visibility   : {dict(sorted(vis_counter.items(), key=lambda kv: -kv[1]))}")
    w = np.array(widths) * args.imgsz
    h = np.array(heights) * args.imgsz
    print(
        f"bbox px@{args.imgsz}: w median {np.median(w):.0f} (p10 {np.percentile(w, 10):.0f}, "
        f"p90 {np.percentile(w, 90):.0f}), h median {np.median(h):.0f}"
    )
    print(f"  width < 32px: {pct((w < 32).sum(), len(w))}   < 64px: {pct((w < 64).sum(), len(w))}")
    if stem_len:
        s = np.array(stem_len) * args.imgsz
        print(f"stem length px: median {np.median(s):.1f}, p10 {np.percentile(s, 10):.1f}")

    if args.draw and samples:
        try:
            import cv2
        except ImportError:
            print("opencv not installed, skip --draw")
            return
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        img_dir = Path(args.images) if args.images else Path(args.labels).parent.parent / "images"
        for f, rows in samples[: args.draw]:
            img_path = next((p for ext in (".jpg", ".png", ".JPG") if (p := img_dir / f"{f.stem}{ext}").exists()), None)
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            hh, ww = img.shape[:2]
            for cls, bbox, kp, poly in rows:
                cx, cy, bw, bh = bbox
                x1, y1 = int((cx - bw / 2) * ww), int((cy - bh / 2) * hh)
                x2, y2 = int((cx + bw / 2) * ww), int((cy + bh / 2) * hh)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.polylines(img, [np.round(poly * [ww, hh]).astype(np.int32)], True, (255, 128, 0), 1)
                for i, (kx, ky, v) in enumerate(kp):
                    if v > 0:
                        color = (0, 0, 255) if i == 1 else (255, 0, 255)
                        cv2.circle(img, (int(kx * ww), int(ky * hh)), 3, color, -1)
            cv2.imwrite(str(out / f"{f.stem}.jpg"), img)
        print(f"rendered  : {min(len(samples), args.draw)} -> {out}")


if __name__ == "__main__":
    main()
