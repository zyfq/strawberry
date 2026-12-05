# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import torch

from ultralytics.models import yolo
from ultralytics.nn.tasks import PoseSegmentModel
from ultralytics.utils import DEFAULT_CFG, RANK


class PoseSegmentTrainer(yolo.detect.DetectionTrainer):
    """A class extending the DetectionTrainer class for joint pose-segment training.

    This trainer specializes in handling the joint detection, instance segmentation, and keypoint estimation task,
    extending the detection trainer with model initialization, keypoint attributes, validation, and visualization.

    Attributes:
        loss_names (tuple[str]): Names of the loss components, derived from the loss dict returned by the criterion.

    Examples:
        >>> from ultralytics.models.yolo.pose_segment import PoseSegmentTrainer
        >>> args = dict(model="yolov8n-seg-pose.yaml", data="strawberry_segpose.yaml", epochs=3)
        >>> trainer = PoseSegmentTrainer(overrides=args)
        >>> trainer.train()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None):
        """Initialize a PoseSegmentTrainer object.

        Args:
            cfg (dict): Configuration dictionary with default training settings.
            overrides (dict, optional): Dictionary of parameter overrides for the default configuration.
            _callbacks (dict, optional): Dictionary of callback functions to be executed during training.
        """
        if overrides is None:
            overrides = {}
        overrides["task"] = "pose_segment"
        super().__init__(cfg, overrides, _callbacks)

    def get_model(
        self,
        cfg: str | Path | dict[str, Any] | None = None,
        weights: torch.nn.Module | None = None,
        verbose: bool = True,
    ) -> PoseSegmentModel:
        """Initialize and return a PoseSegmentModel with specified configuration and weights.

        Args:
            cfg (str | Path | dict, optional): Model configuration. Can be a dictionary, a path to a YAML file, or None.
            weights (torch.nn.Module, optional): Pretrained model whose weights are loaded into the new model.
            verbose (bool): Whether to display model information during initialization.

        Returns:
            (PoseSegmentModel): Initialized pose-segment model with loaded weights if specified.
        """
        model = self.set_model_names_for_load(
            PoseSegmentModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data["channels"],
                data_kpt_shape=self.data["kpt_shape"],
                verbose=verbose and RANK == -1,
            )
        )
        if weights:
            model.load(weights)

        return model

    def set_model_attributes(self):
        """Set keypoint shape, OKS sigmas, and keypoint names on the PoseSegmentModel."""
        super().set_model_attributes()
        self.model.kpt_shape = self.data["kpt_shape"]
        self.model.kpt_oks_sigmas = self.data.get("kpt_oks_sigmas")
        self.model.kpt_weights = self.data.get("kpt_weights")  # 可选：按关键点加权，如 [1.0, 2.0] 侧重采摘点
        kpt_names = self.data.get("kpt_names")
        if not kpt_names:
            names = list(map(str, range(self.model.kpt_shape[0])))
            kpt_names = {i: names for i in range(self.model.nc)}
        self.model.kpt_names = kpt_names

    def get_validator(self):
        """Return an instance of the PoseSegmentValidator class for validation."""
        return yolo.pose_segment.PoseSegmentValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def get_dataset(self) -> dict[str, Any]:
        """Retrieve the dataset and ensure it contains the required `kpt_shape` key.

        Returns:
            (dict): A dictionary containing the training/validation/test dataset and category names.

        Raises:
            KeyError: If the `kpt_shape` key is not present in the dataset.
        """
        data = super().get_dataset()
        if "kpt_shape" not in data:
            raise KeyError(f"No `kpt_shape` in the {self.args.data}. See https://docs.ultralytics.com/datasets/pose")
        return data
