"""Diagnose box / mask / keypoint accuracy of a strawberry seg-pose checkpoint.

Matches predictions to ground truth by class + box IoU (the same rule the deploy metrics use),
then writes per-instance metrics, a Chinese Markdown report with worst cases, and overlay images.

Usage:
    python diag_all.py --weights runs/pose_segment/train-8/weights/best.pt \
        --images /root/autodl-tmp/strawberry_segpose/images/val \
        --labels /root/autodl-tmp/strawberry_segpose/labels/val \
        --imgsz 960 --out /root/autodl-tmp/diag_20261205/baseline_val --tag baseline_val --top 25
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

BB = re.compile(r"bbox:\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)")
K = re.compile(r"keypoints:\s*(.*?)\s+segmentations:")
S = re.compile(r"segmentations:\s*(.*)")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


# ----------------------------------------------------------------------------- IO
def parse_label(path: Path):
    """Parse a custom label file -> list of dicts with cls, box(cxcywh), kpts, poly (all normalised)."""
    out = []
    for ln in path.read_text(errors="replace").splitlines():
        if not ln.strip():
            continue
        b, k, s = BB.search(ln), K.search(ln), S.search(ln)
        if not b or not k:
            continue
        cls = int(ln.split("id:")[1].split("bbox:")[0].strip())
        cx, cy, bw, bh = (float(x) for x in b.groups())
        kp = np.array([float(x) for x in k.group(1).split()], dtype=np.float32)
        if kp.size % 3:
            continue
        kp = kp.reshape(-1, 3)
        poly = np.array([float(x) for x in s.group(1).split()], dtype=np.float32).reshape(-1, 2) if s else np.zeros((0, 2), np.float32)
        out.append({"cls": cls, "box": np.array([cx, cy, bw, bh], np.float32), "kpts": kp, "poly": poly})
    return out


def gt_in_px(gt, w, h):
    """Convert normalised GT dict fields to original-image pixels."""
    cx, cy, bw, bh = gt["box"]
    box = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], np.float32)
    kp = gt["kpts"].copy()
    kp[:, 0] *= w
    kp[:, 1] *= h
    poly = gt["poly"] * np.array([w, h], np.float32) if len(gt["poly"]) else np.zeros((0, 2), np.float32)
    return {"cls": gt["cls"], "box": box, "kpts": kp, "poly": poly}


# ----------------------------------------------------------------------------- geometry
def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def iou_matrix(gboxes: np.ndarray, pboxes: np.ndarray) -> np.ndarray:
    n, m = len(gboxes), len(pboxes)
    out = np.zeros((n, m), np.float32)
    for i, g in enumerate(gboxes):
        for j, p in enumerate(pboxes):
            out[i, j] = box_iou(g, p)
    return out


def match(gcls, gboxes, pcls, pboxes, thr=0.5):
    """Class-aware greedy matching by box IoU, identical in spirit to PoseSegmentValidator._greedy_match."""
    m = len(pboxes)
    if len(gboxes) == 0 or m == 0:
        return []
    iou = iou_matrix(gboxes, pboxes)
    iou[gcls[:, None] != pcls[None, :]] = 0
    flat = iou.flatten()
    used_g, used_p, pairs = set(), set(), []
    for idx in flat.argsort()[::-1]:
        if float(flat[idx]) < thr:
            break
        g, p = divmod(int(idx), m)
        if g in used_g or p in used_p:
            continue
        used_g.add(g)
        used_p.add(p)
        pairs.append((g, p))
    return pairs


def raster(poly: np.ndarray, w: int, h: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    if poly is not None and len(poly) >= 3:
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


def mask_iou(gpoly, ppoly, w, h):
    if gpoly is None or ppoly is None or len(gpoly) < 3 or len(ppoly) < 3:
        return None, None
    gm, pm = raster(gpoly, w, h), raster(ppoly, w, h)
    inter = int(np.logical_and(gm, pm).sum())
    union = int(np.logical_or(gm, pm).sum())
    ga, pa = int(gm.sum()), int(pm.sum())
    return (inter / union if union else 0.0), (pa / ga if ga else None)


def signed_dist(poly: np.ndarray, pt: np.ndarray):
    if poly is None or len(poly) < 3:
        return None
    return float(cv2.pointPolygonTest(poly.astype(np.float32), (float(pt[0]), float(pt[1])), True))


def dist_outside_box(pt, box):
    dx = max(box[0] - pt[0], pt[0] - box[2], 0.0)
    dy = max(box[1] - pt[1], pt[1] - box[3], 0.0)
    return float(math.hypot(dx, dy))


# ----------------------------------------------------------------------------- metrics helpers
def q(a):
    a = np.asarray([x for x in a if x is not None], dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
    }


def fmt(d):
    if not d or d.get("n", 0) == 0:
        return "—"
    return f"{d['mean']:.1f} / {d['median']:.1f} (p10 {d['p10']:.1f}, p90 {d['p90']:.1f}, n={d['n']})"


# ----------------------------------------------------------------------------- drawing
COL_GT_BOX = (0, 200, 0)
COL_PR_BOX = (0, 0, 255)
COL_GT_MASK = (0, 255, 0)
COL_PR_MASK = (0, 0, 255)
COL_GT_KP0 = (255, 0, 0)      # blue
COL_GT_KP1 = (255, 255, 255)  # white
COL_PR_KP0 = (255, 255, 0)    # cyan
COL_PR_KP1 = (0, 255, 255)    # yellow
COL_HL = (0, 165, 255)        # orange highlight


def put_text(img, text, org, scale=0.62, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_case(img_path: Path, gts_px, pred, highlight, kind, out_path: Path, info: str):
    """Draw GT/pred boxes, masks and keypoints. Low-confidence predictions (<0.25) are hidden to keep the image legible."""
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]
    hl_kind = highlight[0]
    hl_gi = highlight[1] if len(highlight) > 1 else -1
    hl_pi = highlight[2] if len(highlight) > 2 else -1
    CONF_DRAW = 0.25

    # GT: thin green, highlighted instance thick
    for gi, g in enumerate(gts_px):
        thick = 3 if hl_kind in ("pair", "fn") and gi == hl_gi else 1
        if len(g["poly"]):
            cv2.drawContours(img, [np.round(g["poly"]).astype(np.int32)], -1, COL_GT_MASK, thick)
        x1, y1, x2, y2 = map(int, g["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), COL_GT_BOX, thick)
        for k in range(min(2, len(g["kpts"]))):
            if g["kpts"][k, 2] > 0:
                c = COL_GT_KP0 if k == 0 else COL_GT_KP1
                r = 6 if hl_kind == "pair" and gi == hl_gi else 3
                cv2.circle(img, (int(g["kpts"][k, 0]), int(g["kpts"][k, 1])), r, c, -1)
        if hl_kind == "pair" and gi == hl_gi and len(g["kpts"]) > 1 and g["kpts"][0, 2] > 0 and g["kpts"][1, 2] > 0:
            cv2.line(img, tuple(int(v) for v in g["kpts"][0, :2]), tuple(int(v) for v in g["kpts"][1, :2]), COL_GT_MASK, 2)
        if hl_kind == "fn" and gi == hl_gi:
            put_text(img, "MISS (no pred)", (x1, max(18, y1 - 8)), 0.6, COL_HL)

    # predictions: only confident ones, plus the highlighted prediction
    for pi in range(len(pred["pb"])):
        conf = float(pred["pconf"][pi]) if pi < len(pred["pconf"]) else 0.0
        is_hl = hl_kind == "pair" and pi == hl_pi
        if conf < CONF_DRAW and not is_hl:
            continue
        thick = 3 if is_hl else 1
        box = pred["pb"][pi]
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255) if is_hl else COL_PR_BOX, thick)
        if pi < len(pred["polys"]) and pred["polys"][pi] is not None and len(pred["polys"][pi]) >= 3:
            cv2.drawContours(img, [np.round(pred["polys"][pi]).astype(np.int32)], -1,
                             (255, 0, 255) if is_hl else COL_PR_MASK, thick)
        if pi < len(pred["pk"]):
            for k in range(min(2, len(pred["pk"][pi]))):
                c = COL_PR_KP0 if k == 0 else COL_PR_KP1
                pt = (int(pred["pk"][pi][k, 0]), int(pred["pk"][pi][k, 1]))
                cv2.drawMarker(img, pt, c, cv2.MARKER_CROSS, 18 if is_hl else 10, 2)
        if is_hl and pi < len(pred["pk"]) and len(pred["pk"][pi]) > 1:
            cv2.line(img, tuple(int(v) for v in pred["pk"][pi][0]), tuple(int(v) for v in pred["pk"][pi][1]), (0, 255, 255), 2)
    put_text(img, info, (8, 22), 0.62)
    put_text(img, "GT green | pred red | GT kp: g0 blue / g1 white | pred kp: cyan / yellow", (8, h - 8), 0.48)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="split")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    img_dir, lab_dir = Path(args.images), Path(args.labels)
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix in IMG_EXTS)
    if args.limit:
        imgs = imgs[: args.limit]

    rows, cache = [], {}
    t0 = __import__("time").time()
    for n, img_path in enumerate(imgs, 1):
        lab_path = lab_dir / f"{img_path.stem}.txt"
        if not lab_path.exists():
            continue
        r = model.predict(source=str(img_path), imgsz=args.imgsz, conf=args.conf, iou=0.7,
                          max_det=300, device=args.device, verbose=False)[0]
        h, w = r.orig_shape
        gts = [gt_in_px(g, w, h) for g in parse_label(lab_path)]
        gt_start = len(rows)
        pb = r.boxes.xyxy.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.zeros((0, 4), np.float32)
        pcls = r.boxes.cls.cpu().numpy().astype(int) if len(pb) else np.zeros(0, int)
        pconf = r.boxes.conf.cpu().numpy() if len(pb) else np.zeros(0, np.float32)
        pk = r.keypoints.xy.cpu().numpy() if r.keypoints is not None and len(pb) else np.zeros((0, 2, 2), np.float32)
        polys = [np.asarray(p, np.float32) for p in r.masks.xy] if r.masks is not None else [None] * len(pb)
        cache[str(img_path)] = {"shape": (h, w), "pb": pb, "pcls": pcls, "pconf": pconf, "pk": pk, "polys": polys, "gts": gts}

        gboxes = np.array([g["box"] for g in gts], np.float32) if gts else np.zeros((0, 4), np.float32)
        gcls = np.array([g["cls"] for g in gts], int)
        pairs = match(gcls, gboxes, pcls, pb, args.match_iou)
        paired_g = {g for g, _ in pairs}
        paired_p = {p for _, p in pairs}

        for gi, g in enumerate(gts):
            kp = g["kpts"]
            vis0 = int(kp[0, 2]) if len(kp) > 0 else 0
            vis1 = int(kp[1, 2]) if len(kp) > 1 else 0
            # label geometry: mask bbox and box-vs-mask top margin (negative = box inflated above the fruit)
            if len(g["poly"]):
                mb = np.array([g["poly"][:, 0].min(), g["poly"][:, 1].min(), g["poly"][:, 0].max(), g["poly"][:, 1].max()])
                top_margin = float(g["box"][1] - mb[1])
            else:
                top_margin = None
            sd1 = signed_dist(g["poly"], kp[1, :2]) if len(kp) > 1 and vis1 > 0 else None
            sd0 = signed_dist(g["poly"], kp[0, :2]) if len(kp) > 0 and vis0 > 0 else None
            stem_gt = float(np.linalg.norm(kp[1, :2] - kp[0, :2])) if len(kp) > 1 and vis0 > 0 and vis1 > 0 else None
            row = {
                "tag": args.tag, "image": img_path.name, "gi": gi, "pi": -1, "cls": g["cls"],
                "vis0": vis0, "vis1": vis1, "matched": 0, "fp": 0, "conf": None,
                "box_iou": 0.0, "box_cx_err": None, "box_w_err": None, "box_h_err": None,
                "mask_iou": None, "mask_area_ratio": None,
                "kp0_err": None, "kp1_err": None, "kp0_along": None, "kp0_perp": None,
                "kp1_along": None, "kp1_perp": None,
                "stem_len": stem_gt, "stem_vec_err": None, "stem_along_err": None, "stem_perp_err": None,
                "stem_angle_err": None,
                "gt_box_long": float(max(g["box"][2] - g["box"][0], g["box"][3] - g["box"][1])),
                "box_top_vs_mask": top_margin,
                "kp1_out_box": dist_outside_box(kp[1, :2], g["box"]) if len(kp) > 1 and vis1 > 0 else None,
                "kp1_out_mask": max(0.0, -sd1) if sd1 is not None else None,
                "kp0_out_mask": max(0.0, -sd0) if sd0 is not None else None,
            }
            rows.append(row)

        for gi, pi in pairs:
            g = gts[gi]
            kp, gbox = g["kpts"], g["box"]
            pbox = pb[pi]
            iou = box_iou(gbox, pbox)
            gc = (gbox[:2] + gbox[2:]) / 2
            pc = (pbox[:2] + pbox[2:]) / 2
            bw, bh = max(gbox[2] - gbox[0], 1e-6), max(gbox[3] - gbox[1], 1e-6)
            miou, mare = mask_iou(g["poly"], polys[pi], w, h)
            vs1 = int(kp[1, 2]) if len(kp) > 1 else 0
            vs0 = int(kp[0, 2]) if len(kp) > 0 else 0
            k0 = k1 = a0 = p0 = a1 = p1 = s_len = s_err = s_a = s_p = s_ang = None
            if len(kp) > 0 and vs0 > 0:
                d0 = pk[pi][0] - kp[0, :2]
                k0 = float(np.linalg.norm(d0))
            if len(kp) > 1 and vs1 > 0:
                d1 = pk[pi][1] - kp[1, :2]
                k1 = float(np.linalg.norm(d1))
            if len(kp) > 1 and vs0 > 0 and vs1 > 0:
                u = kp[1, :2] - kp[0, :2]
                s_len = float(np.linalg.norm(u))
                if s_len > 1e-6:
                    u = u / s_len
                    if k0 is not None:
                        a0 = float(np.dot(pk[pi][0] - kp[0, :2], u))
                        p0 = float(np.linalg.norm((pk[pi][0] - kp[0, :2]) - a0 * u))
                    if k1 is not None:
                        a1 = float(np.dot(pk[pi][1] - kp[1, :2], u))
                        p1 = float(np.linalg.norm((pk[pi][1] - kp[1, :2]) - a1 * u))
                    sv = (pk[pi][1] - pk[pi][0]) - (kp[1, :2] - kp[0, :2])
                    s_err = float(np.linalg.norm(sv))
                    s_a = float(np.dot(sv, u))
                    s_p = float(np.linalg.norm(sv - s_a * u))
                    pv = pk[pi][1] - pk[pi][0]
                    cos = float(np.dot(pv, kp[1, :2] - kp[0, :2]) / (np.linalg.norm(pv) * s_len + 1e-9))
                    s_ang = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
            # update the GT row
            row = rows[gt_start + gi]
            row.update({
                "pi": pi, "matched": 1, "conf": float(pconf[pi]),
                "box_iou": iou,
                "box_cx_err": float(np.linalg.norm(pc - gc)),
                "box_w_err": float(abs((pbox[2] - pbox[0]) - bw) / bw),
                "box_h_err": float(abs((pbox[3] - pbox[1]) - bh) / bh),
                "mask_iou": miou, "mask_area_ratio": mare,
                "kp0_err": k0, "kp1_err": k1, "kp0_along": a0, "kp0_perp": p0,
                "kp1_along": a1, "kp1_perp": p1,
                "stem_len": s_len, "stem_vec_err": s_err, "stem_along_err": s_a,
                "stem_perp_err": s_p, "stem_angle_err": s_ang,
            })

        # false-positive rows (pred without a GT)
        for pi in range(len(pb)):
            if pi in paired_p:
                continue
            rows.append({
                "tag": args.tag, "image": img_path.name, "gi": -1, "pi": pi, "cls": int(pcls[pi]),
                "vis0": -1, "vis1": -1, "matched": 0, "fp": 1, "conf": float(pconf[pi]),
                "box_iou": 0.0, "box_cx_err": None, "box_w_err": None, "box_h_err": None,
                "mask_iou": None, "mask_area_ratio": None,
                "kp0_err": None, "kp1_err": None, "kp0_along": None, "kp0_perp": None,
                "kp1_along": None, "kp1_perp": None,
                "stem_len": None, "stem_vec_err": None, "stem_along_err": None, "stem_perp_err": None,
                "stem_angle_err": None, "gt_box_long": None, "box_top_vs_mask": None,
                "kp1_out_box": None, "kp1_out_mask": None, "kp0_out_mask": None,
            })
        if n % 25 == 0 or n == len(imgs):
            print(f"[{n}/{len(imgs)}] {img_path.name}  rows={len(rows)}  {__import__('time').time()-t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- aggregate
    def vals(key, subset=None):
        src = subset if subset is not None else rows
        return [r[key] for r in src]

    gt_rows = [r for r in rows if r["fp"] == 0]
    mt = [r for r in rows if r["matched"] == 1]
    fn = [r for r in rows if r["fp"] == 0 and r["matched"] == 0]
    fp = [r for r in rows if r["fp"] == 1]
    fp_hi = [r for r in fp if (r.get("conf") or 0.0) >= 0.25]
    kp1_ok = [r for r in mt if r["vis1"] > 0 and r["kp1_err"] is not None]
    kp0_ok = [r for r in mt if r["vis0"] > 0 and r["kp0_err"] is not None]
    stem_ok = [r for r in mt if r["stem_len"] is not None]

    summary = {
        "tag": args.tag,
        "weights": args.weights,
        "images": len(imgs),
        "gt_instances": len(gt_rows),
        "pred_instances": len([r for r in rows if r["fp"] == 1]) + len(mt),
        "matched": len(mt), "fn": len(fn), "fp": len(fp), "fp_hi": len(fp_hi), "fp_hi_conf": 0.25,
        "recall": len(mt) / max(len(gt_rows), 1),
        "box_iou": q(vals("box_iou", mt)),
        "box_iou_hit50": len(mt) / max(len(gt_rows), 1),  # matching already requires IoU >= 0.5
        "box_iou_hit75": sum(1 for r in mt if r["box_iou"] >= 0.75) / max(len(gt_rows), 1),
        "box_cx_err": q(vals("box_cx_err", mt)),
        "box_w_err": q(vals("box_w_err", mt)),
        "box_h_err": q(vals("box_h_err", mt)),
        "mask_iou": q(vals("mask_iou", mt)),
        "mask_hit50": sum(1 for r in mt if r["mask_iou"] is not None and r["mask_iou"] >= 0.5) / max(len(gt_rows), 1),
        "mask_hit75": sum(1 for r in mt if r["mask_iou"] is not None and r["mask_iou"] >= 0.75) / max(len(gt_rows), 1),
        "kp0_err": q(vals("kp0_err", kp0_ok)),
        "kp0_along": q(vals("kp0_along", kp0_ok)),
        "kp0_abs_along": q([abs(x) for x in vals("kp0_along", kp0_ok) if x is not None]),
        "kp0_perp": q(vals("kp0_perp", kp0_ok)),
        "kp1_err": q(vals("kp1_err", kp1_ok)),
        "kp1_hit3": float(np.mean([r["kp1_err"] < 3 for r in kp1_ok])) if kp1_ok else 0.0,
        "kp1_hit5": float(np.mean([r["kp1_err"] < 5 for r in kp1_ok])) if kp1_ok else 0.0,
        "kp1_hit10": float(np.mean([r["kp1_err"] < 10 for r in kp1_ok])) if kp1_ok else 0.0,
        "kp1_along": q(vals("kp1_along", kp1_ok)),
        "kp1_abs_along": q([abs(x) for x in vals("kp1_along", kp1_ok) if x is not None]),
        "kp1_perp": q(vals("kp1_perp", kp1_ok)),
        "stem_vec_err": q(vals("stem_vec_err", stem_ok)),
        "stem_along_err": q(vals("stem_along_err", stem_ok)),
        "stem_perp_err": q(vals("stem_perp_err", stem_ok)),
        "stem_angle_err": q(vals("stem_angle_err", stem_ok)),
        "stem_angle_hit10": float(np.mean([r["stem_angle_err"] < 10 for r in stem_ok])) if stem_ok else 0.0,
        "vis_counts": {f"v0_{a}_v1_{b}": c for (a, b), c in Counter((int(r["vis0"]), int(r["vis1"])) for r in gt_rows).items()},
        "label": {
            "kp1_out_mask_pct": float(np.mean([r["kp1_out_mask"] > 0 for r in gt_rows if r["kp1_out_mask"] is not None])) if gt_rows else 0.0,
            "kp1_out_mask_dist": q([r["kp1_out_mask"] for r in gt_rows if r["kp1_out_mask"] is not None]),
            "kp0_out_mask_dist": q([r["kp0_out_mask"] for r in gt_rows if r["kp0_out_mask"] is not None]),
            "stem_len": q([r["stem_len"] for r in gt_rows if r["stem_len"] is not None]),
            "box_top_vs_mask": q([r["box_top_vs_mask"] for r in gt_rows if r["box_top_vs_mask"] is not None]),
            "box_top_vs_mask_visible": q([r["box_top_vs_mask"] for r in gt_rows if r["box_top_vs_mask"] is not None and r["vis0"] > 0 and r["vis1"] > 0]),
            "n_visible_pairs": int(sum(1 for r in gt_rows if r["vis0"] > 0 and r["vis1"] > 0)),
            "kp1_out_gt_box_pct": float(np.mean([r["kp1_out_box"] > 0 for r in gt_rows if r["kp1_out_box"] is not None])) if gt_rows else 0.0,
        },
        "elapsed_s": round(__import__("time").time() - t0, 1),
    }
    # correlations that explain the box/keypoint coupling
    corr_rows = [r for r in mt if r["vis1"] > 0 and r["box_h_err"] is not None and r["kp1_along"] is not None]
    if len(corr_rows) > 3:
        summary["corr_boxh_absalong"] = float(np.corrcoef([r["box_h_err"] for r in corr_rows], [abs(r["kp1_along"]) for r in corr_rows])[0, 1])
        summary["corr_boxcx_kp1err"] = float(np.corrcoef([r["box_cx_err"] for r in corr_rows], [r["kp1_err"] for r in corr_rows])[0, 1])
    both_kp = [r for r in mt if r["kp0_err"] is not None and r["kp1_err"] is not None]
    if len(both_kp) > 3:
        summary["corr_kp0_kp1"] = float(np.corrcoef([r["kp0_err"] for r in both_kp], [r["kp1_err"] for r in both_kp])[0, 1])

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    (out / "summary.txt").write_text(
        f"tag={args.tag} images={len(imgs)} gt={len(gt_rows)} matched={len(mt)} fn={len(fn)} fp={len(fp)}\n"
        f"box IoU mean/med {summary['box_iou'].get('mean',0):.3f}/{summary['box_iou'].get('median',0):.3f}\n"
        f"mask IoU mean/med {summary['mask_iou'].get('mean',0):.3f}/{summary['mask_iou'].get('median',0):.3f}\n"
        f"kp0 err {summary['kp0_err'].get('mean',0):.1f}px\n"
        f"kp1 err {summary['kp1_err'].get('mean',0):.1f}px hit5={summary['kp1_hit5']:.1%}\n"
        f"kp1 along abs {summary['kp1_abs_along'].get('mean',0):.1f}px perp {summary['kp1_perp'].get('mean',0):.1f}px\n"
    )

    # per-instance CSV
    keys = list(rows[0].keys()) if rows else []
    with (out / "per_instance.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    # ---------------------------------------------------------------- worst cases
    picked = []  # (kind, gi, pi, image, info, sortkey)
    seen = set()
    kp_rank = sorted([r for r in kp1_ok if r["kp1_err"] is not None], key=lambda r: r["kp1_err"], reverse=True)
    for r in kp_rank:
        key = (r["image"], r["gi"], "kp")
        if len([p for p in picked if p[0] == "kp"]) >= args.top or key in seen:
            continue
        seen.add(key)
        info = f"{r['image']} g{r['gi']}  kp1={r['kp1_err']:.1f}px along={r['kp1_along']:+.1f} perp={r['kp1_perp']:.1f}  kp0={r['kp0_err'] or 0:.1f}"
        picked.append(("kp", r["gi"], r["pi"], r["image"], info, r))
    box_rank = sorted([r for r in mt], key=lambda r: r["box_iou"])
    for r in box_rank:
        key = (r["image"], r["gi"], "box")
        if len([p for p in picked if p[0] == "box"]) >= args.top or key in seen:
            continue
        seen.add(key)
        info = f"{r['image']} g{r['gi']}  boxIoU={r['box_iou']:.3f} ctr={r['box_cx_err']:.1f}px w/h err={r['box_w_err']:.2f}/{r['box_h_err']:.2f}"
        picked.append(("box", r["gi"], r["pi"], r["image"], info, r))
    mask_rank = sorted([r for r in mt if r["mask_iou"] is not None], key=lambda r: r["mask_iou"])
    for r in mask_rank:
        key = (r["image"], r["gi"], "mask")
        if len([p for p in picked if p[0] == "mask"]) >= args.top or key in seen:
            continue
        seen.add(key)
        info = f"{r['image']} g{r['gi']}  maskIoU={r['mask_iou']:.3f} area ratio={r['mask_area_ratio'] or 0:.2f}"
        picked.append(("mask", r["gi"], r["pi"], r["image"], info, r))
    # detection misses (FN)
    for r in fn[: args.top]:
        info = f"{r['image']} g{r['gi']}  MISS  cls={r['cls']}"
        picked.append(("fn", r["gi"], -1, r["image"], info, r))

    drawn = []
    for kind, gi, pi, image, info, r in picked:
        img_path = img_dir / image
        pred = cache.get(str(img_path))
        if pred is None:
            continue
        if kind == "fn":
            hl = ("fn", gi)
        elif kind == "fp":
            hl = ("fp", pi)
        else:
            hl = ("pair", gi, pi)
        name = f"{kind}_{Path(image).stem}_g{gi}.jpg"
        draw_case(img_path, pred["gts"], pred, hl, kind, out / "preds" / name, info)
        r["case"] = f"preds/{name}"
        drawn.append((kind, r, f"preds/{name}", info))

    # ---------------------------------------------------------------- report
    L = []
    A = L.append
    A(f"# 草莓 seg-pose 诊断报告 · {args.tag}\n")
    A(f"- 权重：`{args.weights}`")
    A(f"- 数据：`{args.images}`（{len(imgs)} 张图，{len(gt_rows)} 个 GT 实例）")
    A(f"- imgsz={args.imgsz}，conf={args.conf}，匹配 IoU≥{args.match_iou}，耗时 {summary['elapsed_s']}s\n")
    A("## 1. 总体")
    A("| 指标 | 数值 |")
    A("|---|---|")
    A(f"| 匹配 / GT / FN / FP | {len(mt)} / {len(gt_rows)} / {len(fn)} / {len(fp)}（conf≥0.25 的 FP {len(fp_hi)}；recall {summary['recall']:.1%}） |")
    A(f"| 框 IoU（mean/median） | {summary['box_iou'].get('mean',0):.3f} / {summary['box_iou'].get('median',0):.3f}；占全部 GT：IoU≥0.5 {summary['box_iou_hit50']:.1%}，≥0.75 {summary['box_iou_hit75']:.1%} |")
    A(f"| 框中心误差 / 宽误差 / 高误差 | {fmt(summary['box_cx_err'])} px / {summary['box_w_err'].get('mean',0):.1%} / {summary['box_h_err'].get('mean',0):.1%} |")
    A(f"| 掩膜 IoU（mean/median） | {summary['mask_iou'].get('mean',0):.3f} / {summary['mask_iou'].get('median',0):.3f}；占全部 GT：IoU≥0.5 {summary['mask_hit50']:.1%}，≥0.75 {summary['mask_hit75']:.1%} |")
    A(f"| kp0 误差（mean/median） | {summary['kp0_err'].get('mean',0):.1f} / {summary['kp0_err'].get('median',0):.1f} px |")
    A(f"| kp0 沿柄 / 垂直 | mean {summary['kp0_along'].get('mean',0):+.1f} px（|along| {summary['kp0_abs_along'].get('mean',0):.1f}）/ perp {summary['kp0_perp'].get('mean',0):.1f} px |")
    A(f"| kp1 误差（mean/median） | {summary['kp1_err'].get('mean',0):.1f} / {summary['kp1_err'].get('median',0):.1f} px；hit@3/5/10 {summary['kp1_hit3']:.1%} / {summary['kp1_hit5']:.1%} / {summary['kp1_hit10']:.1%} |")
    A(f"| kp1 沿柄 / 垂直 | mean {summary['kp1_along'].get('mean',0):+.1f} px（|along| {summary['kp1_abs_along'].get('mean',0):.1f}）/ perp {summary['kp1_perp'].get('mean',0):.1f} px |")
    A(f"| 果柄向量误差 / 角度误差 | {summary['stem_vec_err'].get('mean',0):.1f} px / {summary['stem_angle_err'].get('mean',0):.1f}°（<10° {summary['stem_angle_hit10']:.1%}） |")
    A("")
    A("## 2. 标签几何（这批数据本身的问题）")
    lab = summary["label"]
    A(f"- kp1 在自身 mask 外：**{lab['kp1_out_mask_pct']:.1%}**，到轮廓距离 {fmt(lab['kp1_out_mask_dist'])} px")
    A(f"- kp0 到 mask 轮廓距离（外侧）：{fmt(lab['kp0_out_mask_dist'])} px")
    A(f"- kp0→kp1 柄长：{fmt(lab['stem_len'])} px")
    A(f"- **框顶边 − mask 顶边**：全部实例 {fmt(lab['box_top_vs_mask'])} px；仅 kp0/kp1 双可见（n={lab['n_visible_pairs']}） {fmt(lab['box_top_vs_mask_visible'])} px（负值=框被 kp1 撑到果实上方）")
    A(f"- kp1 落在 GT 框外的比例：{lab['kp1_out_gt_box_pct']:.1%}")
    A(f"- 可见度组合 (kp0,kp1) 计数：{dict(summary['vis_counts'])}")
    A("")
    A("## 3. 误差按框大小分组")
    A("| 框长边 (px) | n | box IoU | mask IoU | kp1 err (px) | kp1 hit@5 |")
    A("|---|---|---|---|---|---|")
    if mt:
        sizes = np.array([r["gt_box_long"] for r in mt], float)
        qs = np.percentile(sizes, [25, 50, 75])
        edges = [-1e9, *qs.tolist(), 1e9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sub = [r for r in mt if lo <= r["gt_box_long"] < hi]
            if not sub:
                continue
            ks = [r for r in sub if r["vis1"] > 0]
            hi_s = f"{hi:.0f}" if hi < 1e9 else "∞"
            A(f"| {max(0,lo):.0f}–{hi_s} | {len(sub)} | {np.mean([r['box_iou'] for r in sub]):.3f} | "
              f"{np.mean([r['mask_iou'] for r in sub if r['mask_iou'] is not None]):.3f} | "
              f"{np.mean([r['kp1_err'] for r in ks]) if ks else 0:.1f} | {np.mean([r['kp1_err']<5 for r in ks]) if ks else 0:.1%} |")
    A("")
    A("## 4. 误差按 kp1 离 mask 的距离分组")
    A("| kp1 在 mask 外 (px) | n | kp1 err (px) | along (px) | perp (px) |")
    A("|---|---|---|---|---|")
    sub = [r for r in kp1_ok if r["kp1_out_mask"] is not None]
    if sub:
        ds = np.array([r["kp1_out_mask"] for r in sub], float)
        qs = np.percentile(ds, [50, 75, 90])
        edges = [-1, 0, *qs.tolist(), 1e9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            ss = [r for r in sub if lo < r["kp1_out_mask"] <= hi]
            if not ss:
                continue
            hi_s = f"{hi:.0f}" if hi < 1e9 else "∞"
            A(f"| {max(0,lo):.0f}–{hi_s} | {len(ss)} | {np.mean([r['kp1_err'] for r in ss]):.1f} | "
              f"{np.mean([r['kp1_along'] for r in ss]):+.1f} | {np.mean([r['kp1_perp'] for r in ss]):.1f} |")
    A("")
    A("## 5. 最差案例")
    for kind, title in (("kp", "关键点最差（kp1 误差）"), ("box", "框最差（IoU 最低）"), ("mask", "分割最差（mask IoU 最低）"), ("fn", "漏检（FN）")):
        ss = [(r, rel, info) for k, r, rel, info in drawn if k == kind]
        if not ss:
            continue
        A(f"### {title}\n")
        A("| 图 | 详情 | 叠加图 |")
        A("|---|---|---|")
        for r, rel, info in ss[: args.top]:
            A(f"| {r['image']} | {info.split('  ', 1)[-1]} | [看]({rel}) |")
        A("")
    # interpretation
    A("## 6. 结论（自动生成）")
    k1 = summary["kp1_err"]
    al = summary["kp1_abs_along"].get("mean", 0)
    pe = summary["kp1_perp"].get("mean", 0)
    if k1.get("n"):
        if al > 1.5 * max(pe, 1e-6):
            A(f"- **kp1 误差各向异性明显**：沿柄 |along| {al:.1f}px 是垂直 {pe:.1f}px 的 {al/max(pe,1e-6):.1f} 倍 —— 模型知道果柄线，但不知道点标的沿柄位置。")
        else:
            A(f"- kp1 误差沿柄 {al:.1f}px、垂直 {pe:.1f}px，各向差异不大。")
    if summary["kp0_err"].get("n"):
        c = summary.get("corr_kp0_kp1")
        c_s = f"{c:+.2f}" if isinstance(c, float) else "—"
        A(f"- **kp0（fruit_top）误差 {summary['kp0_err']['mean']:.1f}px**，与 kp1 误差相关系数 {c_s}；任何从 kp0 出发的 grip/junction 公式都会把这部分误差 1:1 带下去。")
    if summary.get("corr_boxh_absalong") is not None:
        A(f"- 框高相对误差与 |kp1 along| 的相关系数：{summary['corr_boxh_absalong']:+.2f}（框高误差会通过 0.3×框长 这类公式直接传到采摘点）。")
    if summary.get("corr_boxcx_kp1err") is not None:
        A(f"- 框中心误差与 kp1 误差的相关系数：{summary['corr_boxcx_kp1err']:+.2f}。")
    A(f"- 检测：recall {summary['recall']:.1%}，FN {len(fn)}，FP {len(fp)}；框 IoU 中位 {summary['box_iou'].get('median',0):.3f}。")
    A(f"- 分割：mask IoU 中位 {summary['mask_iou'].get('median',0):.3f}。")
    A(f"- 标签：kp1 在 mask 外 {lab['kp1_out_mask_pct']:.1%}（仅可见），双可见实例框顶比 mask 顶高 {abs(lab['box_top_vs_mask_visible'].get('median',0)):.0f}px —— 检测框本身编码了 kp1 的位置。")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")

    print(f"done: {out}  rows={len(rows)}  drawn={len(drawn)}")
    print(f"kp1 err {summary['kp1_err'].get('mean',0):.1f}px  box IoU {summary['box_iou'].get('median',0):.3f}  "
          f"mask IoU {summary['mask_iou'].get('median',0):.3f}  recall {summary['recall']:.1%}")


if __name__ == "__main__":
    main()
