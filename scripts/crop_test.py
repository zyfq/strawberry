"""Test whether inference-time fruit cropping reduces the picking-point error.

For every matched instance on the val split, three predictions are compared against the same GT picking point:

1. full image at `--imgsz` (the normal pipeline, baseline),
2. crop around the **GT** box (upper bound: no detector error),
3. crop around the **predicted** box (what a real two-stage system would do).

Crops are square windows of `box_side * --zoom`, rescaled to `--imgsz`, predictions mapped back to original pixels.

Usage:
    python scripts/crop_test.py --weights runs/.../best.pt --images .../images/val --labels .../labels/val \
        --imgsz 960 --zoom 2.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from diag_pick import iou, parse_labels

PICK = 1


def crop_square(img: np.ndarray, box: np.ndarray, zoom: float) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Cut a square window around box centre; return the crop and its mapping back to the original image."""
    h, w = img.shape[:2]
    side = max(box[2] - box[0], box[3] - box[1]) * zoom
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = float(np.clip(cx - side / 2, 0, max(w - side, 0)))
    y0 = float(np.clip(cy - side / 2, 0, max(h - side, 0)))
    s = min(side, w, h)
    x1, y1 = int(round(x0)), int(round(y0))
    x2, y2 = int(round(min(x0 + s, w))), int(round(min(y0 + s, h)))
    return img[y1:y2, x1:x2], (float(x1), float(y1), float(x2 - x1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--zoom", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.weights)
    img_dir, lab_dir = Path(args.images), Path(args.labels)

    full_err, gt_err, pr_err = [], [], []
    crops, pending = [], []

    results = model.predict(source=str(img_dir), imgsz=args.imgsz, conf=args.conf, iou=0.7,
                            max_det=300, verbose=False, stream=True, device=0)
    for r in results:
        lbl = lab_dir / f"{Path(r.path).stem}.txt"
        if not lbl.exists():
            continue
        img = cv2.imread(str(r.path))
        h, w = r.orig_shape
        gt = parse_labels(lbl)
        pb = r.boxes.xyxy.cpu().numpy()
        pc = r.boxes.cls.cpu().numpy().astype(int)
        pk = r.keypoints.xy.cpu().numpy()
        cand = []
        for gi, (gcls, gbox, _) in enumerate(gt):
            gb = gbox * np.array([w, h, w, h], dtype=np.float32)
            for pi in range(len(pb)):
                v = iou(gb, pb[pi])
                if pc[pi] == gcls and v >= 0.5:
                    cand.append((v, gi, pi, gb))
        cand.sort(reverse=True)
        tg, tp = set(), set()
        for v, gi, pi, gb in cand:
            if gi in tg or pi in tp:
                continue
            tg.add(gi)
            tp.add(pi)
            gcls, _, gkp = gt[gi]
            if gkp[PICK, 2] <= 0:
                continue
            gpt = gkp[PICK, :2] * np.array([w, h], dtype=np.float32)
            full_err.append(float(np.linalg.norm(pk[pi][PICK] - gpt)))
            for mode, box in (("gt", gb), ("pr", pb[pi])):
                crop, (x0, y0, cw) = crop_square(img, box, args.zoom)
                if crop.size == 0:
                    continue
                crops.append((cv2.resize(crop, (args.imgsz, args.imgsz), interpolation=cv2.INTER_LINEAR),
                              (x0, y0, cw, gpt, mode, gcls)))
            pending.append(len(crops))

    if not crops:
        raise SystemExit("no crops built")

    print(f"crops: {len(crops)}")
    outs = []
    for i in range(0, len(crops), 16):  # chunked so a long crop list cannot blow up GPU memory
        outs += model.predict(source=[c[0] for c in crops[i : i + 16]], imgsz=args.imgsz, conf=0.01, iou=0.7,
                              max_det=20, verbose=False, device=0, batch=8)
    for out, (_, (x0, y0, cw, gpt, mode, gcls)) in zip(outs, crops):
        if out.keypoints is None or len(out.boxes) == 0:
            continue
        kp = out.keypoints.xy.cpu().numpy()
        cls = out.boxes.cls.cpu().numpy().astype(int)
        same = np.where(cls == gcls)[0]
        if len(same) == 0:
            continue
        k = kp[same[0]][PICK]
        back = np.array([x0 + k[0] * cw / args.imgsz, y0 + k[1] * cw / args.imgsz], dtype=np.float32)
        (gt_err if mode == "gt" else pr_err).append(float(np.linalg.norm(back - gpt)))

    def rep(name: str, e: list[float]) -> None:
        a = np.array(e)
        print(f"{name:<22} n={a.size:3d}  mean {a.mean():5.1f}px  median {np.median(a):5.1f}px  "
              f"<5px {100 * (a < 5).mean():5.1f}%  <3px {100 * (a < 3).mean():4.1f}%")

    rep("full image (baseline)", full_err)
    rep(f"crop GT box x{args.zoom}", gt_err)
    rep(f"crop pred box x{args.zoom}", pr_err)


if __name__ == "__main__":
    main()
