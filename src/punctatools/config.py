from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


def _ensure_sequence(value: Any) -> Tuple[int, ...]:
    if isinstance(value, (list, tuple, set)):
        return tuple(int(v) for v in value)
    return (int(value),)


def load_json_config(path: Path) -> Dict[str, Any]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class ROISegmentationConfig:
    input_folder: Path
    output_folder: Path
    cellpose_model: str = "cyto3"
    channels: Tuple[int, int] = (1, 0)
    diameter: Optional[int] = 130
    flow_threshold: float = 0.5
    cellprob_threshold: float = 0.0
    use_gpu: bool = True
    overlap_threshold: float = 0.5

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "ROISegmentationConfig":
        return cls(
            input_folder=Path(mapping["input_folder"]),
            output_folder=Path(mapping["output_folder"]),
            cellpose_model=mapping.get("cellpose_model", cls.cellpose_model),
            channels=tuple(mapping.get("channels", cls.channels)),  # type: ignore[arg-type]
            diameter=mapping.get("diameter", cls.diameter),
            flow_threshold=mapping.get("flow_threshold", cls.flow_threshold),
            cellprob_threshold=mapping.get("cellprob_threshold", cls.cellprob_threshold),
            use_gpu=bool(mapping.get("use_gpu", cls.use_gpu)),
            overlap_threshold=mapping.get("overlap_threshold", cls.overlap_threshold),
        )


@dataclass
class CellposePunctaConfig:
    input_folder: Path
    output_folder: Path
    cellpose_model: str = "nuclei"
    roi_ch: int = 3
    trgt_ch: int = 2
    diameter: Optional[int] = 7
    flow_threshold: float = 1.0
    cellprob_threshold: float = -2.0
    use_gpu: bool = True
    coverage_threshold: float = 0.5
    percentile: int = 95
    blur_ksize: Tuple[int, int] = (5, 5)
    blur_sigma: float = 3.0
    overlap_threshold: float = 0.0
    min_Kp: float = 2.0
    LP_percentile: int =50

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "CellposePunctaConfig":
        return cls(
            input_folder=Path(mapping["input_folder"]),
            output_folder=Path(mapping["output_folder"]),
            cellpose_model=mapping.get("cellpose_model", cls.cellpose_model),
            roi_ch=int(mapping.get("roi_ch", cls.roi_ch)) - 1,
            trgt_ch=int(mapping.get("trgt_ch", cls.trgt_ch)) - 1,
            diameter=mapping.get("diameter", cls.diameter),
            flow_threshold=mapping.get("flow_threshold", cls.flow_threshold),
            cellprob_threshold=mapping.get("cellprob_threshold", cls.cellprob_threshold),
            use_gpu=bool(mapping.get("use_gpu", cls.use_gpu)),
            coverage_threshold=mapping.get("coverage_threshold", cls.coverage_threshold),
            percentile=int(mapping.get("percentile", cls.percentile)),
            blur_ksize=tuple(mapping.get("blur_ksize", cls.blur_ksize)),  # type: ignore[arg-type]
            blur_sigma=mapping.get("blur_sigma", cls.blur_sigma),
            overlap_threshold=mapping.get("overlap_threshold", cls.overlap_threshold),
            min_Kp = mapping.get("min_Kp", cls.min_Kp),
            LP_percentile = mapping.get("Lp_percentile", cls.Lp_percentile)
        )


@dataclass
class IlastikPunctaConfig:
    input_dir: Path
    output_dir: Path
    ilastik_path: Path
    ilastik_model: Path
    norm_method: str = "IQR_scaling"
    show_score: bool = False
    signal_ch: int = 2
    roi_ch: int = 3

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "IlastikPunctaConfig":
        return cls(
            input_dir=Path(mapping["input_dir"]),
            output_dir=Path(mapping["output_dir"]),
            ilastik_path=Path(mapping["ilastik_path"]),
            ilastik_model=Path(mapping["ilastik_model"]),
            norm_method=mapping.get("norm_method", cls.norm_method),
            show_score=bool(mapping.get("show_score", cls.show_score)),
            signal_ch=int(mapping.get("signal_ch", cls.signal_ch)) - 1,
            roi_ch=int(mapping.get("roi_ch", cls.roi_ch)) - 1,
        )


@dataclass
class IlastikTrainingConfig:
    input_dir: Path
    output_dir: Path
    norm_method: str = "IQR_scaling"
    signal_ch: int = 2
    roi_ch: int = 3

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "IlastikTrainingConfig":
        required = ["input_dir", "output_dir"]
        missing = [p for p in required if p not in mapping or mapping[p] in (None, "")]
        if missing:
            raise ValueError(f"Missing Ilastik training parameters: {', '.join(missing)}")
        return cls(
            input_dir=Path(mapping["input_dir"]),
            output_dir=Path(mapping["output_dir"]),
            norm_method=mapping.get("norm_method", cls.norm_method),
            signal_ch=int(mapping.get("signal_ch", cls.signal_ch)) - 1 ,
            roi_ch=int(mapping.get("roi_ch", cls.roi_ch)) -1 ,
        )


@dataclass
class QuantificationConfig:
    input_dir: Path
    output_dir: Path
    file_extension: str
    intensity_chs: Tuple[int, ...]
    ROI_chs: Tuple[int, ...]
    sub_ROI_chs: Tuple[int, ...]
    ch_names: Optional[Sequence[str]] = None
    options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "QuantificationConfig":
        required = ["input_dir", "output_dir", "intensity_chs", "ROI_chs", "sub_ROI_chs", "file_extension"]
        missing = [param for param in required if param not in mapping or mapping[param] in (None, "")]
        if missing:
            raise ValueError(f"Missing quantification parameters: {', '.join(missing)}")
        known = {
            "input_dir",
            "output_dir",
            "file_extension",
            "intensity_chs",
            "ROI_chs",
            "sub_ROI_chs",
            "ch_names",
        }
        extras = {k: v for k, v in mapping.items() if k not in known}
        return cls(
            input_dir=Path(mapping["input_dir"]),
            output_dir=Path(mapping["output_dir"]),
            file_extension=str(mapping.get("file_extension", ".tif")),
            intensity_chs=tuple(ch - 1 for ch in _ensure_sequence(mapping["intensity_chs"])),
            ROI_chs=tuple(ch - 1 for ch in _ensure_sequence(mapping["ROI_chs"])),
            sub_ROI_chs=tuple(ch - 1 for ch in _ensure_sequence(mapping["sub_ROI_chs"])),
            ch_names=mapping.get("ch_names"),
            options=extras,
        )
