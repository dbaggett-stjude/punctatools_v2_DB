# PunctaTools v2.0

PunctaTools v2.0 is a Python toolkit for fluorescence microscopy workflows that bundles ROI segmentation, puncta segmentation, and downstream quantification utilities into a single, reproducible package. The library mirrors the processing logic from the original research notebooks while presenting it through a modular API and CLI suited for automated pipelines.

## Features
- Cellpose-based whole-cell ROI segmentation with label stitching across z-stacks.
- Dual puncta segmentation modes: pure Cellpose masks or Ilastik-assisted predictions with ROI-aware normalization.
- Bio-Formats powered ROI/puncta quantification with an extensive suite of intensity, morphology, and colocalization metrics.
- JSON-driven configuration for reproducible processing pipelines.

## Installation

```bash
pip install -e .
```

The package targets Python 3.9+ and expects CUDA/cuDNN configured if you intend to run Cellpose in GPU mode. Ilastik must be installed separately for the Ilastik puncta workflow.

## Command Line

```
punctatools roi-seg   params.json
punctatools puncta-seg params.json
punctatools quantify   params.json
```

Each sub-command consumes a JSON config analogous to the original scripts. See `examples/` for templates.

## Development

```
python -m build
```

To run linting/tests, plug in your preferred tooling (e.g., Ruff, pytest) and point them at `src/`.
