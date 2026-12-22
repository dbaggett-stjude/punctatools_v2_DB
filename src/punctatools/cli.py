from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from punctatools.config import (
    IlastikTrainingConfig,
    ROISegmentationConfig,
    load_json_config,
)
from punctatools.quantification.roi import run_quantification
from punctatools.segmentation.ilastik_training import run_ilastik_training
from punctatools.segmentation.puncta import run_puncta_segmentation
from punctatools.segmentation.roi import run_roi_segmentation


def _run_roi(args: argparse.Namespace) -> None:
    config_data = load_json_config(Path(args.config))
    cfg = ROISegmentationConfig.from_mapping(config_data)
    run_roi_segmentation(cfg)


def _run_puncta(args: argparse.Namespace) -> None:
    config_data = load_json_config(Path(args.config))
    run_puncta_segmentation(config_data)


def _run_quant(args: argparse.Namespace) -> None:
    run_quantification(Path(args.config))


def _run_train_ilastik(args: argparse.Namespace) -> None:
    config_data = load_json_config(Path(args.config))
    cfg = IlastikTrainingConfig.from_mapping(config_data)
    run_ilastik_training(
        input_dir=cfg.input_dir,
        output_dir=cfg.output_dir,
        norm_method=cfg.norm_method,
        signal_ch=cfg.signal_ch,
        roi_ch=cfg.roi_ch,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PunctaTools CLI  - test message 261222 DB")
    subparsers = parser.add_subparsers(dest="command", required=True)

    roi_parser = subparsers.add_parser("roi-seg", help="Run ROI segmentation")
    roi_parser.add_argument("config", type=str, help="Path to ROI segmentation JSON config")
    roi_parser.set_defaults(func=_run_roi)

    puncta_parser = subparsers.add_parser("puncta-seg", help="Run puncta segmentation")
    puncta_parser.add_argument("config", type=str, help="Path to puncta segmentation JSON config")
    puncta_parser.set_defaults(func=_run_puncta)

    quant_parser = subparsers.add_parser("quantify", help="Run ROI/puncta quantification")
    quant_parser.add_argument("config", type=str, help="Path to quantification JSON config")
    quant_parser.set_defaults(func=_run_quant)

    train_parser = subparsers.add_parser("train-ilastik", help="Generate normalized ROI training data for Ilastik")
    train_parser.add_argument("config", type=str, help="Path to Ilastik training JSON config")
    train_parser.set_defaults(func=_run_train_ilastik)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    print ("Verify changes took -DB 261222")
    args.func(args)
    
