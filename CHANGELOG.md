# Changelog

## [Unreleased]

- **BREAKING** The `sparsehydro.calibration.solvers.nsga2` module was removed.
  Use `from sparsehydro.calibration import NSGAIISolver`.
- Add SWMM RTK models for NumPy and Torch with shared parameter bounds
  and constraints.

- Omit local CSV paths from the SWMM RTK calibration summary and skip
  CUDA-dependent RTK tests when CUDA is unavailable.

- Add fixed whole-storm holdouts and shared `WeightedRMSE` calibration so
  related events stay together and long storms do not dominate the score.

- Add registry-backed `LSTMModel` using the same bounded Adam calibration,
  vector parameters and experiment lifecycle as Torch RTK, with chronological
  training/validation/test comparisons and per-epoch validation plots.

- Add `TorchRTKModel` (`rtk-torch`) with batched differentiable RTK physics,
  CUDA support and the existing RDII lifecycle and parameter registry.
- Expose `AdamSolver` for bounded multi-start calibration, inner checkpoint
  selection, CUDA graphs and standard progress callbacks.
- Add an executed three/1,000-triangle notebook, technical memo and Plotly
  presentation figures with recorded timing, fit-quality and VRAM benchmarks.
