"""Re-target the picking keypoint to a deterministic "grip point".

The annotated kp1 is placed at an arbitrary distance along the pedicel (22-84 px in the current data), which is the
dominant source of picking-point error. This script keeps kp0 as annotated and moves kp1 to

    grip = kp0 + alpha * unit(kp1 - kp0),   alpha = clip(frac * max(box_w, box_h), min_px, max_px)

i.e. a fixed distance along the (well-predicted) stem direction, so the target becomes consistent without any new
annotation. Only kp1 changes; kp0, boxes and masks are copied verbatim.

Usage:
    python scripts/make_grip_labels.py --labels .../labels/train --images .../images/train \
        --out-labels .../labels_grip/train --alpha-frac 0.3
    # add --draw 30 --out-dir /tmp/grip_check to render overlays
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

BB = re.compile(r"bbox: ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+)")
K = re.compile(r"keypoints: (.*?) segmentations:")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out-labels", default=None)
    ap.add_argument("--alpha-frac", type=float, default=0.3, help="grip distance as a fraction of the box long side")
    ap.add_argument("--min-px", type=float, default=12.0)
    ap.add_argument("--max-px", type=float, default=60.0)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--out-dir", default="grip_check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from PIL import Image

    lab_dir, img_dir = Path(args.labels), Path(args.images)
    out_dir = Path(args.out_labels) if args.out_labels else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    alpha_px, moved, stats = [], 0, Counter()
    dumped = []
    rng = np.random.default_rng(args.seed)

    for f in sorted(lab_dir.glob("*.txt")):
        img_path = next((p for ext in (".jpg", ".png", ".JPG", ".jpeg") if (p := img_dir / f"{f.stem}{ext}").exists()), None)
        if img_path is None:
            continue
        with Image.open(img_path) as im:
            w, h = im.size

        lines_out = []
        for ln in f.read_text().splitlines():
            if not ln.strip():
                continue
            b, k = BB.search(ln), K.search(ln)
            if not b or not k:
                lines_out.append(ln)
                stats["unparsed"] += 1
                continue
            bbox = np.array([float(x) for x in b.groups()])
            kp = np.array([float(x) for x in k.group(1).split()])
            if kp.size != 6:
                lines_out.append(ln)
                continue
            kp = kp.reshape(2, 3)
            if kp[0, 2] <= 0 or kp[1, 2] <= 0:
                lines_out.append(ln)  # no usable stem direction
                stats["no_pair"] += 1
                continue
            d = (kp[1, :2] - kp[0, :2]) * np.array([w, h])
            n = float(np.linalg.norm(d))
            if n < 1e-6:
                lines_out.append(ln)
                stats["degenerate"] += 1
                continue
            box_long = max(bbox[2] * w, bbox[3] * h)  # note: w/h are normalised by different image dims
            a = float(np.clip(args.alpha_frac * box_long, args.min_px, args.max_px))
            alpha_px.append(a)
            unit = d / n
            new_xy = kp[0, :2] + (unit * a) / np.array([w, h])
            nn = np.linalg.norm((new_xy - kp[0, :2]) * np.array([w, h]))
            if abs(nn - a) > 1e-6:
                stats["clip_failed"] += 1
                lines_out.append(ln)
                continue
            kp_new = kp.copy()
            kp_new[1, :2] = new_xy
            moved += 1
            lines_out.append(K.sub("keypoints: " + " ".join(f"{v:.8g}" for v in kp_new.reshape(-1)) + " segmentations:", ln))
            if args.draw and len(dumped) < args.draw and rng.random() < 0.10:
                dumped.append((f.stem, img_path, kp.copy(), kp_new.copy()))

        if out_dir:
            (out_dir / f.name).write_text("\n".join(lines_out) + ("\n" if lines_out else ""))

    a = np.array(alpha_px)
    print(f"moved {moved} instances, alpha px: median {np.median(a):.1f} (p10 {np.percentile(a,10):.1f}, "
          f"p90 {np.percentile(a,90):.1f}); skipped {dict(stats)}")
    if out_dir:
        print(f"labels written -> {out_dir}")

    if args.draw and dumped:
        import cv2

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for stem, img_path, kp, kp_new in dumped:
            img = cv2.imread(str(img_path))
            hh, ww = img.shape[:2]
            p0 = (int(kp[0, 0] * ww), int(kp[0, 1] * hh))
            old = (int(kp[1, 0] * ww), int(kp[1, 1] * hh))
            new = (int(kp_new[1, 0] * ww), int(kp_new[1, 1] * hh))
            cv2.line(img, p0, old, (255, 255, 255), 1)
            cv2.circle(img, p0, 5, (255, 0, 255), -1)
            cv2.circle(img, old, 4, (128, 128, 128), -1)  # original kp1
            cv2.drawMarker(img, new, (0, 255, 255), cv2.MARKER_CROSS, 18, 2)  # new grip point
            cv2.imwrite(str(out / f"{stem}_grip.jpg"), img)
        print(f"rendered {len(dumped)} -> {out}")


if __name__ == "__main__":
    main()
