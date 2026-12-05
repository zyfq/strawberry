"""Derive a deterministic "stem-fruit junction" keypoint from the existing labels.

The current picking point (kp1) is placed freely along the pedicel, which makes the target ambiguous (its distance to
the fruit outline varies 22-84 px). This script computes, for every instance with a visible kp0/kp1 pair, the
intersection **J** of the stem axis (kp0 -> kp1) with the instance polygon, i.e. the point where the stem leaves the
fruit. J is fully determined by the mask and the two existing keypoints, so it can be used as a consistent target
without any new annotation.

Modes:
    # statistics only
    python scripts/make_junction_kpts.py --labels .../labels/val --images .../images/val
    # write a parallel label set with kp1 replaced by J
    python scripts/make_junction_kpts.py --labels .../labels/train --images .../images/train --out-labels .../labels_j/train
    # render overlays for eyeballing
    python scripts/make_junction_kpts.py --labels .../labels/val --images .../images/val --draw 40 --out-dir /root/autodl-tmp/junction_check
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

BB = re.compile(r"bbox: ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+)")
K = re.compile(r"keypoints: (.*?) segmentations:")
S = re.compile(r"segmentations: (.*)")


def load_label(path: Path):
    """Yield (cls, bbox_cxcywh, kpts(n,3), poly(m,2)) per instance, all normalised."""
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        b, k, s = BB.search(ln), K.search(ln), S.search(ln)
        if not b or not k or not s:
            continue
        cls = int(ln.split("id:")[1].split("bbox:")[0].strip())
        bbox = np.array([float(x) for x in b.groups()], dtype=np.float64)
        kp = np.array([float(x) for x in k.group(1).split()], dtype=np.float64).reshape(-1, 3)
        poly = np.array([float(x) for x in s.group(1).split()], dtype=np.float64).reshape(-1, 2)
        yield ln, cls, bbox, kp, poly


def line_poly_intersections(p0: np.ndarray, p1: np.ndarray, poly: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Intersections of the infinite line p0->p1 with the closed polygon; returns [(t, point)] with t on the line."""
    d = p1 - p0
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        e = b - a
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-12:  # parallel
            continue
        ap = a - p0
        t = (ap[0] * (-e[1]) - ap[1] * (-e[0])) / den
        s = (d[0] * ap[1] - d[1] * ap[0]) / den
        if -1e-9 <= s <= 1 + 1e-9:
            out.append((float(t), p0 + t * d))
    return out


def junction(kp: np.ndarray, poly: np.ndarray) -> np.ndarray | None:
    """Return the polygon point on the kp0->kp1 axis closest to kp0 (the fruit-stem junction)."""
    p0, p1 = kp[0, :2], kp[1, :2]
    inter = line_poly_intersections(p0, p1, poly)
    if not inter:
        return None
    inter.sort(key=lambda ts: abs(ts[0]))
    return inter[0][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out-labels", default=None)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--out-dir", default="junction_check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from PIL import Image

    lab_dir, img_dir = Path(args.labels), Path(args.images)
    out_dir = Path(args.out_labels) if args.out_labels else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(lab_dir.glob("*.txt"))
    n_inst = n_ok = n_no_vis = n_fail = 0
    d_j1, d_01, t_j, out_box = [], [], [], []
    dumped = []
    rng = np.random.default_rng(args.seed)

    for f in files:
        img_path = None
        for ext in (".jpg", ".png", ".JPG", ".jpeg"):
            p = img_dir / f"{f.stem}{ext}"
            if p.exists():
                img_path = p
                break
        if img_path is None:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        scale = np.array([w, h], dtype=np.float64)

        lines_out = []
        for ln, cls, bbox, kp, poly in load_label(f):
            n_inst += 1
            lines_out.append(ln)
            if kp.shape[0] < 2 or kp[0, 2] <= 0 or kp[1, 2] <= 0:
                n_no_vis += 1
                continue
            kp_px = kp.copy()
            kp_px[:, :2] *= scale
            j = junction(kp_px, poly * scale)
            if j is None:
                n_fail += 1
                continue
            jn = j / scale
            n_ok += 1
            p0, p1 = kp[0, :2] * scale, kp[1, :2] * scale
            d_j1.append(float(np.linalg.norm(j - p1)))
            d_01.append(float(np.linalg.norm(j - p0)))
            d = p1 - p0
            t_j.append(float(np.dot(j - p0, d) / max(np.dot(d, d), 1e-9)))
            bx1, by1 = (bbox[0] - bbox[2] / 2) * w, (bbox[1] - bbox[3] / 2) * h
            bx2, by2 = (bbox[0] + bbox[2] / 2) * w, (bbox[1] + bbox[3] / 2) * h
            out_box.append(float(bx1 <= j[0] <= bx2 and by1 <= j[1] <= by2))
            # rewrite kp1 -> J
            kp_new = kp.copy()
            kp_new[1, :2] = jn
            kp_new[1, 2] = 1
            new_line = K.sub(
                "keypoints: " + " ".join(f"{v:.8g}" for v in kp_new.reshape(-1)) + " segmentations:", ln
            )
            lines_out[-1] = new_line
            if args.draw and len(dumped) < args.draw and rng.random() < 0.08:
                dumped.append((f.stem, img_path, poly, kp, jn, cls))

        if out_dir:
            (out_dir / f.name).write_text("\n".join(lines_out) + ("\n" if lines_out else ""))

    print(f"instances {n_inst}  computed {n_ok}  no visible kp pair {n_no_vis}  no intersection {n_fail}")
    if n_ok:
        a = np.array(d_j1)
        b = np.array(d_01)
        t = np.array(t_j)
        print(f"|J - kp1|  : mean {a.mean():.1f}px  median {np.median(a):.1f}  p10 {np.percentile(a,10):.1f}  p90 {np.percentile(a,90):.1f}")
        print(f"|J - kp0|  : median {np.median(b):.1f}px")
        print(f"t of J on kp0->kp1 (0=kp0, 1=kp1): median {np.median(t):.2f}  p10 {np.percentile(t,10):.2f}  "
              f"p90 {np.percentile(t,90):.2f}  outside [0,1]: {100*np.mean((t<0)|(t>1)):.0f}%")
        print(f"J inside bbox: {100*np.mean(out_box):.1f}%")

    if args.draw and dumped:
        import cv2

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for stem, img_path, poly, kp, jn, cls in dumped:
            img = cv2.imread(str(img_path))
            hh, ww = img.shape[:2]
            col = (0, 255, 0) if cls == 0 else (0, 200, 255)
            cv2.polylines(img, [np.round(poly * [ww, hh]).astype(np.int32)], True, col, 2)
            p0 = (int(kp[0, 0] * ww), int(kp[0, 1] * hh))
            p1 = (int(kp[1, 0] * ww), int(kp[1, 1] * hh))
            jp = (int(jn[0] * ww), int(jn[1] * hh))
            cv2.line(img, p0, p1, (255, 255, 255), 1)
            cv2.circle(img, p0, 5, (255, 0, 255), -1)  # kp0 fruit_top
            cv2.circle(img, p1, 5, (0, 0, 255), -1)  # kp1 picking point
            cv2.drawMarker(img, jp, (0, 255, 255), cv2.MARKER_CROSS, 16, 2)  # J junction
            cv2.imwrite(str(out / f"{stem}_j.jpg"), img)
        print(f"rendered {len(dumped)} -> {out}")


if __name__ == "__main__":
    main()
