# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import DEFAULT_CFG, ops


class PoseSegmentPredictor(DetectionPredictor):
    """A class extending the DetectionPredictor class for prediction based on a joint pose-segment model.

    This predictor post-processes a single combined output containing boxes, class scores, mask coefficients, and
    keypoints, and returns Results objects that carry both masks and keypoints.

    Attributes:
        args (dict): Configuration arguments for the predictor.
        model (torch.nn.Module): The loaded YOLO pose-segment model.

    Methods:
        postprocess: Apply NMS and process segmentation masks and keypoints.
        construct_results: Construct a list of Results objects from predictions.
        construct_result: Construct a single Results object from one image prediction.

    Examples:
        >>> from ultralytics.utils import ASSETS
        >>> from ultralytics.models.yolo.pose_segment import PoseSegmentPredictor
        >>> args = dict(model="yolov8n-seg-pose.yaml", source=ASSETS, task="pose_segment")
        >>> predictor = PoseSegmentPredictor(overrides=args)
        >>> predictor.predict_cli()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks: dict | None = None):
        """Initialize the PoseSegmentPredictor with configuration, overrides, and callbacks.

        Args:
            cfg (dict): Configuration for the predictor.
            overrides (dict, optional): Configuration overrides that take precedence over cfg.
            _callbacks (dict, optional): Dictionary of callback functions to be invoked during prediction.
        """
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = "pose_segment"

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        """Apply non-maximum suppression and process masks and keypoints for each image in the batch.

        Args:
            preds (tuple): Model predictions, containing boxes, scores, classes, mask coefficients, and keypoints.
            img (torch.Tensor): Input image tensor in model format, with shape (B, C, H, W).
            orig_imgs (list | torch.Tensor | np.ndarray): Original image or batch of images.
            **kwargs (Any): Additional keyword arguments forwarded to the parent postprocess.

        Returns:
            (list[Results]): List of Results objects containing boxes, masks, and keypoints.
        """
        protos = preds[0][1] if isinstance(preds[0], tuple) else preds[1]  # tuple if PyTorch model or array if exported
        return super().postprocess(preds[0], img, orig_imgs, protos=protos, **kwargs)

    def construct_results(self, preds, img, orig_imgs, protos):
        """Construct a list of Results objects from the predictions.

        Args:
            preds (list[torch.Tensor]): List of predicted boxes, scores, mask coefficients, and keypoints.
            img (torch.Tensor): The image after preprocessing.
            orig_imgs (list[np.ndarray]): List of original images before preprocessing.
            protos (torch.Tensor): Prototype masks tensor with shape (B, C, H, W).

        Returns:
            (list[Results]): List of Results objects containing boxes, masks, and keypoints.
        """
        return [
            self.construct_result(pred, img, orig_img, img_path, proto)
            for pred, orig_img, img_path, proto in zip(preds, orig_imgs, self.batch[0], protos)
        ]

    def construct_result(self, pred, img, orig_img, img_path, proto):
        """Construct a single Results object from one image prediction.

        Args:
            pred (torch.Tensor): Predicted boxes, scores, mask coefficients, and keypoints with shape (N, 6 + nm + nk).
            img (torch.Tensor): The image after preprocessing.
            orig_img (np.ndarray): The original image before preprocessing.
            img_path (str): The path to the original image.
            proto (torch.Tensor): The prototype masks.

        Returns:
            (Results): Results object containing boxes, masks, and keypoints.
        """
        kpt_shape = self.model.kpt_shape
        nk = kpt_shape[0] * kpt_shape[1]
        nm = pred.shape[1] - 6 - nk  # mask coefficients before the flattened keypoints
        pred_kpts = pred[:, 6 + nm :].view(pred.shape[0], *kpt_shape)
        pred_kpts = ops.scale_coords(img.shape[2:], pred_kpts, orig_img.shape)

        if pred.shape[0] == 0:  # save empty boxes
            masks = None
        elif self.args.retina_masks:
            pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            masks = ops.process_mask_native(proto, pred[:, 6 : 6 + nm], pred[:, :4], orig_img.shape[:2])  # NHW
        else:
            masks = ops.process_mask(proto, pred[:, 6 : 6 + nm], pred[:, :4], img.shape[2:], upsample=True)  # NHW
            pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)

        if masks is not None:
            keep = masks.amax((-2, -1)) > 0  # only keep predictions with masks
            if not all(keep):
                pred, masks, pred_kpts = pred[keep], masks[keep], pred_kpts[keep]  # keep masks and keypoints aligned

        return Results(
            orig_img, path=img_path, names=self.model.names, boxes=pred[:, :6], masks=masks, keypoints=pred_kpts
        )
