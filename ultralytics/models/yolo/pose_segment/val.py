# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.metrics import OKS_SIGMA, PoseSegmentMetrics, box_iou, kpt_iou


class PoseSegmentValidator(SegmentationValidator):
    """A class extending the SegmentationValidator class for joint pose-segment validation.

    This validator handles the evaluation of joint detection, instance segmentation, and keypoint estimation models,
    computing box mAP, mask mAP, and pose mAP from a single set of predictions.

    Attributes:
        sigma (np.ndarray): Sigma values for OKS calculation: dataset `kpt_oks_sigmas` if provided, else OKS_SIGMA for
            COCO keypoints or ones divided by number of keypoints.
        kpt_shape (list[int]): Shape of the keypoints, e.g. [2, 3].
        args (dict): Arguments for the validator including task set to "pose_segment".
        metrics (PoseSegmentMetrics): Metrics object for pose-segment evaluation.

    Examples:
        >>> from ultralytics.models.yolo.pose_segment import PoseSegmentValidator
        >>> args = dict(model="yolov8n-seg-pose.yaml", data="strawberry_segpose.yaml")
        >>> validator = PoseSegmentValidator(args=args)
        >>> validator()
    """

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """Initialize PoseSegmentValidator and set task and joint metrics.

        Args:
            dataloader (torch.utils.data.DataLoader, optional): DataLoader to use for validation.
            save_dir (Path, optional): Directory to save results.
            args (dict, optional): Arguments for the validator.
            _callbacks (dict, optional): Dictionary of callback functions.
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.sigma = None
        self.kpt_shape = None
        self.args.task = "pose_segment"
        self.metrics = PoseSegmentMetrics()

    def preprocess(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Preprocess batch by converting masks and keypoints data to float."""
        batch = super().preprocess(batch)  # cast masks to float
        batch["keypoints"] = batch["keypoints"].float()
        return batch

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize evaluation metrics for YOLO pose-segment validation.

        Args:
            model (torch.nn.Module): Model to validate.

        Raises:
            ValueError: If dataset `kpt_oks_sigmas` does not contain one positive value per keypoint.
        """
        super().init_metrics(model)
        self.kpt_shape = self.data["kpt_shape"]
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]
        if sigmas := self.data.get("kpt_oks_sigmas"):  # optional custom OKS sigmas from the dataset YAML
            self.sigma = np.array(sigmas, dtype=np.float32).flatten()
            if len(self.sigma) != nkpt or not np.all(self.sigma > 0):
                raise ValueError(f"'kpt_oks_sigmas' must be {nkpt} positive values, got {sigmas}")
        else:
            self.sigma = OKS_SIGMA if is_pose else np.ones(nkpt) / nkpt
        self.pick_idx = int(self.data.get("pick_kpt_idx", 1) or 1)  # picking-point keypoint index
        self.deploy_iou = float(self.data.get("deploy_iou", 0.5))  # box IoU needed to pair pred with GT
        self.pick_errors = []  # per-instance picking-point pixel errors
        self.angle_errors = []  # per-instance stem-angle errors in degrees

    def get_desc(self) -> str:
        """Return a formatted description of evaluation metrics."""
        return ("%22s" + "%11s" * 14) % (
            "Class",
            "Images",
            "Instances",
            "Box(P",
            "R",
            "mAP50",
            "mAP50-95)",
            "Mask(P",
            "R",
            "mAP50",
            "mAP50-95)",
            "Pose(P",
            "R",
            "mAP50",
            "mAP50-95)",
        )

    def postprocess(self, preds: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        """Post-process YOLO predictions into boxes, masks, and keypoints.

        Args:
            preds (list[torch.Tensor]): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed predictions with masks and keypoints.
        """
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds = DetectionValidator.postprocess(self, preds[0])  # split "extra" into masks and keypoints below
        nk = self.kpt_shape[0] * self.kpt_shape[1]
        imgsz = [4 * x for x in proto.shape[2:]]  # get image size from proto
        for i, pred in enumerate(preds):
            extra = pred.pop("extra")
            coefficient = extra[:, : extra.shape[1] - nk]
            pred["keypoints"] = extra[:, extra.shape[1] - nk :].view(-1, *self.kpt_shape)
            pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
        return preds

    def _prepare_batch(self, si: int, batch: dict[str, Any]) -> dict[str, Any]:
        """Prepare a batch by processing images, masks, and keypoints.

        Args:
            si (int): Sample index within the batch.
            batch (dict[str, Any]): Batch data containing images and annotations.

        Returns:
            (dict[str, Any]): Prepared batch with processed masks and keypoints.
        """
        pbatch = super()._prepare_batch(si, batch)  # box + mask preparation
        kpts = batch["keypoints"][batch["batch_idx"] == si].clone()
        h, w = pbatch["imgsz"]
        kpts[..., 0] *= w
        kpts[..., 1] *= h
        pbatch["keypoints"] = kpts
        return pbatch

    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        """Return correct prediction matrices from box IoU, mask IoU, and keypoint OKS.

        Args:
            preds (dict[str, torch.Tensor]): Dictionary containing predictions with 'cls', 'masks', and 'keypoints'.
            batch (dict[str, Any]): Dictionary containing ground truth with 'cls', 'bboxes', 'masks', and 'keypoints'.

        Returns:
            (dict[str, np.ndarray]): Dictionary containing 'tp', 'tp_m', and 'tp_p' matrices.
        """
        tp = super()._process_batch(preds, batch)  # box + mask
        gt_cls = batch["cls"]
        if gt_cls.shape[0] == 0 or preds["cls"].shape[0] == 0:
            tp_p = np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)
        else:
            # `0.53` is from https://github.com/jin-s13/xtcocoapi/blob/master/xtcocotools/cocoeval.py#L384
            area = ops.xyxy2xywh(batch["bboxes"])[:, 2:].prod(1) * 0.53
            iou = kpt_iou(batch["keypoints"], preds["keypoints"], sigma=self.sigma, area=area)
            tp_p = self.match_predictions(preds["cls"], gt_cls, iou).cpu().numpy()
        tp.update({"tp_p": tp_p})  # update tp with keypoint OKS
        self._update_deploy_errors(preds, batch)
        return tp

    @staticmethod
    def _greedy_match(
        gt_cls: torch.Tensor, pred_cls: torch.Tensor, iou: torch.Tensor, threshold: float = 0.5
    ) -> list[tuple[int, int]]:
        """Greedily pair ground-truth and predicted instances by class-aware IoU, one-to-one.

        Args:
            gt_cls (torch.Tensor): Ground-truth class indices of shape (G,).
            pred_cls (torch.Tensor): Predicted class indices of shape (P,).
            iou (torch.Tensor): Pairwise box IoU of shape (G, P).
            threshold (float): Minimum IoU for a valid pair.

        Returns:
            (list[tuple[int, int]]): Matched (gt_index, pred_index) pairs.
        """
        if iou.numel() == 0:
            return []
        iou = iou.clone()
        iou[gt_cls[:, None] != pred_cls[None, :]] = 0  # class-aware matching
        flat = iou.flatten()
        n_pred = iou.shape[1]
        used_g, used_p, pairs = set(), set(), []
        for idx in flat.argsort(descending=True).tolist():
            if float(flat[idx]) < threshold:
                break
            g, p = divmod(idx, n_pred)
            if g in used_g or p in used_p:
                continue
            used_g.add(g)
            used_p.add(p)
            pairs.append((g, p))
        return pairs

    def _update_deploy_errors(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> None:
        """Accumulate picking-point pixel error and stem-angle error for matched instances.

        Both errors are measured in original-image pixels/degrees. The picking point is `pick_kpt_idx` (default 1) and
        the stem direction is `picking_point - keypoint 0` (fruit top). Pairs are matched by box IoU >= 0.5.
        """
        if self.kpt_shape[0] < 2 or preds["cls"].shape[0] == 0 or batch["cls"].shape[0] == 0:
            return
        pick = getattr(self, "pick_idx", 1)
        if not 0 <= pick < self.kpt_shape[0]:
            return
        iou = box_iou(batch["bboxes"], preds["bboxes"])  # (G, P)
        pairs = self._greedy_match(
            batch["cls"].view(-1), preds["cls"].view(-1), iou, threshold=getattr(self, "deploy_iou", 0.5)
        )
        if not pairs:
            return
        gt_kpts = ops.scale_coords(
            batch["imgsz"], batch["keypoints"].clone(), batch["ori_shape"], ratio_pad=batch["ratio_pad"]
        )
        pred_kpts = ops.scale_coords(
            batch["imgsz"], preds["keypoints"].clone(), batch["ori_shape"], ratio_pad=batch["ratio_pad"]
        )
        top = 0  # fruit_top keypoint index used as the stem origin
        for g, p in pairs:
            gk, pk = gt_kpts[g], pred_kpts[p]
            if float(gk[pick, 2]) > 0:  # only score visible picking points
                self.pick_errors.append(float(torch.linalg.norm(pk[pick, :2] - gk[pick, :2])))
            if float(gk[top, 2]) > 0 and float(gk[pick, 2]) > 0:  # angle needs both points annotated
                theta_g = torch.atan2(gk[pick, 1] - gk[top, 1], gk[pick, 0] - gk[top, 0])
                theta_p = torch.atan2(pk[pick, 1] - pk[top, 1], pk[pick, 0] - pk[top, 0])
                diff = torch.rad2deg(torch.abs(torch.remainder(theta_p - theta_g + math.pi, 2 * math.pi) - math.pi))
                self.angle_errors.append(float(diff))

    def gather_stats(self) -> None:
        """Gather stats from all GPUs."""
        super().gather_stats()  # gather box and mask stats
        self._gather_image_metrics(self.metrics.pose)

    def _deploy_stats(self) -> dict[str, Any]:
        """Return picking-point pixel error and stem-angle error summaries."""
        pick = np.asarray(getattr(self, "pick_errors", []), dtype=np.float32)
        angle = np.asarray(getattr(self, "angle_errors", []), dtype=np.float32)
        return {
            "metrics/pick_err_mean(px)": float(pick.mean()) if pick.size else 0.0,
            "metrics/pick_err_median(px)": float(np.median(pick)) if pick.size else 0.0,
            "metrics/pick_hit3": float((pick < 3).mean()) if pick.size else 0.0,
            "metrics/pick_hit5": float((pick < 5).mean()) if pick.size else 0.0,
            "metrics/angle_err_mean(deg)": float(angle.mean()) if angle.size else 0.0,
            "metrics/angle_hit10": float((angle < 10).mean()) if angle.size else 0.0,
            "metrics/pick_pairs": int(pick.size),
            "metrics/angle_pairs": int(angle.size),
        }

    def get_stats(self) -> dict[str, Any]:
        """Return validation stats with the deployment errors added."""
        stats = super().get_stats()
        deploy = self._deploy_stats()
        stats.update(deploy)
        for k, v in deploy.items():  # expose on the metrics object, e.g. model.val().pick_err_mean
            setattr(self.metrics, k.split("/")[-1].split("(")[0], v)
        return stats

    def print_results(self) -> None:
        """Print the standard table plus picking-point pixel error and stem-angle error."""
        super().print_results()
        d = self._deploy_stats()
        if d["metrics/pick_pairs"] or d["metrics/angle_pairs"]:
            LOGGER.info(
                f"Deploy metrics - picking point: mean {d['metrics/pick_err_mean(px)']:.2f}px, "
                f"median {d['metrics/pick_err_median(px)']:.2f}px, <3px {d['metrics/pick_hit3']:.1%}, "
                f"<5px {d['metrics/pick_hit5']:.1%} (n={d['metrics/pick_pairs']}) | stem angle: "
                f"mean {d['metrics/angle_err_mean(deg)']:.1f}deg, <10deg {d['metrics/angle_hit10']:.1%} "
                f"(n={d['metrics/angle_pairs']})"
            )

    def scale_preds(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Scale boxes, masks, and keypoints to the original image size."""
        return {
            **super().scale_preds(predn, pbatch),  # scale boxes and masks
            "keypoints": ops.scale_coords(
                pbatch["imgsz"],
                predn["keypoints"].clone(),
                pbatch["ori_shape"],
                ratio_pad=pbatch["ratio_pad"],
            ),
        }

    def pred_to_json(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> None:
        """Convert YOLO predictions to COCO JSON format, including masks and keypoints.

        Args:
            predn (dict[str, torch.Tensor]): Prediction dictionary containing 'bboxes', 'conf', 'cls', 'masks', and
                'keypoints' tensors.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.
        """
        super().pred_to_json(predn, pbatch)  # boxes and segmentation
        kpts = predn["keypoints"]
        for i, k in enumerate(kpts.flatten(1, 2).tolist()):
            self.jdict[-len(kpts) + i]["keypoints"] = k
