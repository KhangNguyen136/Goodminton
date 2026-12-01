"""Person detectors behind one small interface, so the model can be swapped.

RF-DETR (Apache 2.0, Roboflow) in the Nano to Large sizes only: the larger sizes use a
different license. COCO-pretrained weights download on first use to ~/.roboflow/models.
Never Ultralytics YOLO (AGPL-3.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np

Image = np.ndarray


@dataclass
class PersonBoxes:
    xyxy: np.ndarray  # (N, 4) float pixels
    conf: np.ndarray  # (N,)

    @classmethod
    def empty(cls) -> PersonBoxes:
        return cls(np.zeros((0, 4)), np.zeros(0))

    def __len__(self) -> int:
        return len(self.conf)

    def offset(self, dx: float, dy: float) -> PersonBoxes:
        return PersonBoxes(self.xyxy + [dx, dy, dx, dy], self.conf)

    @property
    def feet(self) -> np.ndarray:
        """Bottom center of each box: where the player stands on the floor."""
        return np.column_stack([(self.xyxy[:, 0] + self.xyxy[:, 2]) / 2, self.xyxy[:, 3]])


class PersonDetector(Protocol):
    name: str

    def detect(self, img: Image) -> PersonBoxes:
        """People in a BGR image."""
        ...


def pick_device(mps_on_macos14: bool = False) -> str:
    """cuda (cloud GPU), mps (Apple GPU), else cpu. Never hard-code one.

    SHUTTLE_DEVICE=cpu|mps|cuda overrides the choice. mps needs macOS 15+: on macOS 14,
    PyTorch's MPS kernels call an Apple API that only exists from 15 on, and the process
    aborts (NSInvalidArgumentException in RF-DETR's linear layers), so it runs on the CPU.
    mps_on_macos14: the model has no such layers and was checked on mps there (TrackNetV3:
    same positions as the CPU on the doubles example, 4.4x faster).
    """
    import os
    import platform

    import torch

    forced = os.environ.get("SHUTTLE_DEVICE", "").strip().lower()
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    macos = platform.mac_ver()[0]
    min_macos = 14 if mps_on_macos14 else 15
    if mps is not None and mps.is_available() and macos and int(macos.split(".")[0]) >= min_macos:
        return "mps"
    return "cpu"


class RFDETRPersonDetector:
    SIZES: ClassVar[dict[str, str]] = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
             "large": "RFDETRLarge"}  # the Apache 2.0 sizes

    def __init__(self, size: str = "nano", threshold: float = 0.3, device: str | None = None):
        import warnings

        import rfdetr
        from rfdetr.assets.coco_classes import COCO_CLASSES

        if size not in self.SIZES:
            raise ValueError(f"RF-DETR size must be one of {list(self.SIZES)} (license)")
        self.name = f"rfdetr-{size}"
        self.threshold = threshold
        self.device = device or pick_device()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = getattr(rfdetr, self.SIZES[size])(device=self.device)
        self.person_ids = np.array([k for k, v in COCO_CLASSES.items() if v == "person"])

    def detect(self, img: Image) -> PersonBoxes:
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        d = self.model.predict(rgb, threshold=self.threshold, include_source_image=False)
        keep = np.isin(d.class_id, self.person_ids)
        return PersonBoxes(np.asarray(d.xyxy[keep], float), np.asarray(d.confidence[keep], float))


def make_detector(name: str = "rfdetr-nano", **kw) -> PersonDetector:
    if name.startswith("rfdetr-"):
        return RFDETRPersonDetector(size=name.removeprefix("rfdetr-"), **kw)
    raise ValueError(f"unknown detector {name!r}")
