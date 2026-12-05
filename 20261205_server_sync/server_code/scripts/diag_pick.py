"""Diagnose picking-point error of a trained pose_segment checkpoint.

Matches predictions to ground truth by class + box IoU (as the deploy metrics do) and reports:

* predicted vs GT offset of the picking point relative to its own box,
* error decomposed along the stem (kp0->kp1) and perpendicular to it,
* error bucketed by how far the GT picking point lies outside its box (reachability check).

Usage:
    python scripts/diag_pick.py --weights runs/pose_segment/r960_sigfix/weights/best.pt \
        --images /root/autodl-tmp/strawberry_segpose/images/val \
        --labels /root/autodl-tmp/strawberry_segpose/labels/val --imgsz 960
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

BB = re.compile(r"bbox: ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+) ([0-9.eE+-]+)")
K = re.compile(r"keypoints: (.*?) segmentations:")
PICK = 1  # picking-point keypoint index


def parse_labels(path: Path) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Return [(cls, bbox_xyxy_px, kpts_px)] for one label file; coords stay normalized until scaled."""
    out = []
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        b, k = BB.search(ln), K.search(ln)
        if not b or not k:
            continue
        cls = int(ln.split("id:")[1].split("bbox:")[0].strip())
        cx, cy, w, h = (float(x) for x in b.groups())
        kp = np.array([float(x) for x in k.group(1).split()], dtype=np.float32).reshape(-1, 3)
        out.append((cls, np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32), kp))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two xyxy boxes."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua


def outside_dist(pt: np.ndarray, box: np.ndarray) -> float:
    """How far a point lies outside a box (0 if inside)."""
    dx = max(box[0] - pt[0], pt[0] - box[2], 0.0)
    dy = max(box[1] - pt[1], pt[1] - box[3], 0.0)
    return float(np.hypot(dx, dy))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--match-iou", type=float, default=0.5)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    img_dir, lab_dir = Path(args.images), Path(args.labels)

    rec = []  # per matched instance
    n_gt = n_match = 0
    for r in model.predict(source=str(img_dir), imgsz=args.imgsz, conf=args.conf, iou=0.7,
                           max_det=300, verbose=False, stream=True, device=0):
        lbl = lab_dir / f"{Path(r.path).stem}.txt"
        if not lbl.exists():
            continue
        h, w = r.orig_shape
        gt = parse_labels(lbl)
        pb = r.boxes.xyxy.cpu().numpy()
        pc = r.boxes.cls.cpu().numpy().astype(int)
        pk = r.keypoints.xy.cpu().numpy()  # (n, k, 2) in original pixels
        n_gt += len(gt)
        used = set()
        cand = []
        for gi, (gcls, gbox, _) in enumerate(gt):
            gbox_px = gbox * np.array([w, h, w, h], dtype=np.float32)
            for pi in range(len(pb)):
                if pc[pi] != gcls or pi in used:
                    continue
                v = iou(gbox_px, pb[pi])
                if v >= args.match_iou:
                    cand.append((v, gi, pi, gbox_px))
        cand.sort(reverse=True)
        taken_g, taken_p = set(), set()
        for v, gi, pi, gbox_px in cand:
            if gi in taken_g or pi in taken_p:
                continue
            taken_g.add(gi)
            taken_p.add(pi)
            n_match += 1
            gcls, gbox, gkp = gt[gi]
            g = gkp[:, :2] * np.array([w, h], dtype=np.float32)
            p = pk[pi]
            if gkp[PICK, 2] <= 0:
                continue
            err = p[PICK] - g[PICK]
            stem = g[PICK] - g[0]
            n = float(np.linalg.norm(stem))
            u = stem / n if n > 1e-6 else np.array([0.0, 1.0], np.float32)
            along = float(np.dot(err, u))
            perp = float(np.linalg.norm(err - along * u))
            rec.append(
                dict(
                    err=float(np.linalg.norm(err)),
                    along=along,
                    perp=perp,
                    gt_out=outside_dist(g[PICK], gbox_px),
                    pr_out=outside_dist(p[PICK], gbox_px),
                    gt_box_off=float(np.linalg.norm(g[PICK] - np.array([(gbox_px[0] + gbox_px[2]) / 2,
                                                                        (gbox_px[1] + gbox_px[3]) / 2]))),
                    pr_box_off=float(np.linalg.norm(p[PICK] - np.array([(gbox_px[0] + gbox_px[2]) / 2,
                                                                        (gbox_px[1] + gbox_px[3]) / 2]))),
                    box_side=float(max(gbox_px[2] - gbox_px[0], gbox_px[3] - gbox_px[1])),
                    vis=int(gkp[PICK, 2]),
                )
            )

    if not rec:
        raise SystemExit("no matched instances with visible picking point")
    a = {k: np.array([r[k] for r in rec]) for k in rec[0]}
    print(f"GT instances {n_gt}, matched {n_match}, scored {len(rec)}")
    print(f"error         : mean {a['err'].mean():.1f}px  median {np.median(a['err']):.1f}px  "
          f"p25 {np.percentile(a['err'], 25):.1f}  p75 {np.percentile(a['err'], 75):.1f}  "
          f"p90 {np.percentile(a['err'], 90):.1f}")
    print(f"along stem    : mean {a['along'].mean():+.1f}px (negative = predicted closer to the fruit)  "
          f"median {np.median(a['along']):+.1f}")
    print(f"perpendicular : mean {a['perp'].mean():.1f}px  median {np.median(a['perp']):.1f}px")
    print(f"dist box ctr  : GT {np.median(a['gt_box_off']):.1f}px vs pred {np.median(a['pr_box_off']):.1f}px "
          f"(ratio {np.median(a['pr_box_off']) / max(np.median(a['gt_box_off']), 1e-6):.2f})")
    print(f"outside box   : GT {np.median(a['gt_out']):.1f}px vs pred {np.median(a['pr_out']):.1f}px")
    print("\nerror by how far GT picking point sits outside its box:")
    edges = [0, 16, 32, 64, 1e9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a["gt_out"] >= lo) & (a["gt_out"] < hi)
        if m.sum():
            print(f"  {lo:>4.0f}-{hi if hi < 1e8 else 'inf':<4} px  n={m.sum():3d}  "
                  f"err {a['err'][m].mean():6.1f}px  along {a['along'][m].mean():+6.1f}px  "
                  f"perp {a['perp'][m].mean():5.1f}px")
    print("\nerror by picking-point visibility flag:")
    for v in sorted(set(a["vis"].astype(int).tolist())):
        m = a["vis"].astype(int) == v
        print(f"  vis={v}  n={m.sum():3d}  err {a['err'][m].mean():6.1f}px  "
              f"along {a['along'][m].mean():+5.1f}+-{a['along'][m].std():.1f}  "
              f"perp {a['perp'][m].mean():5.1f}+-{a['perp'][m].std():.1f}")
    print(f"along std {a['along'].std():.1f}px, perp std {a['perp'].std():.1f}px")
    print("\nerror by fruit size (long box side):")
    for lo, hi in [(0, 64), (64, 128), (128, 256), (256, 1e9)]:
        m = (a["box_side"] >= lo) & (a["box_side"] < hi)
        if m.sum():
            print(f"  {lo:>4.0f}-{hi if hi < 1e8 else 'inf':<4} px  n={m.sum():3d}  err {a['err'][m].mean():6.1f}px")


if __name__ == "__main__":
    main()
