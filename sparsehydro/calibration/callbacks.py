"""Built-in callbacks for solver progress reporting.

A callback is any callable with the signature::

    def my_callback(info: dict) -> None: ...

The ``info`` dict contains:

+------------------+--------+-----------------------------------------------+
| Key              | Type   | Description                                   |
+==================+========+===============================================+
| ``generation``   | int    | Current generation / iteration (1-based)      |
| ``n_evals``      | int    | Total function evaluations so far             |
| ``n_pareto``     | int    | Number of non-dominated solutions             |
| ``pareto_F``     | ndarray| Pareto objectives in **minimisation form**,   |
|                  |        | shape ``(n_pareto, n_obj)``                   |
| ``objective_names`` | list | Objective names (same order as columns)    |
| ``minimize_flags``  | list | ``True`` for minimised objectives          |
| ``completed``       | int  | Completed generations or evaluations       |
| ``total``           | int  | Configured stopping budget                  |
| ``progress``        | float| Fraction of the stopping budget completed  |
| ``elapsed_seconds`` | float| Wall-clock runtime                          |
| ``eta_seconds``     | float| Estimated remaining runtime                 |
+------------------+--------+-----------------------------------------------+

Pass any callable to a solver via its ``callback`` parameter::

    from sparsehydro.calibration import NSGAIISolver, ProgressCallback

    cb = ProgressCallback(frequency=10)
    solver = NSGAIISolver(pop_size=100, n_gen=200, callback=cb)
    result = solver.solve(problem)
"""

from __future__ import annotations

import time

import numpy as np


class EarlyStopping:
    """Request termination after an objective stops improving.

    :param patience: Consecutive stale callback invocations allowed.
    :type patience: int
    :param min_delta: Minimum decrease required to count as improvement.
    :type min_delta: float
    :param objective: Zero-based Pareto objective column to monitor.
    :type objective: int
    :raises ValueError: If *patience* is less than one, or an objective index or
        minimum delta is negative.
    """

    def __init__(self, patience: int = 20, min_delta: float = 0.0, objective: int = 0) -> None:
        """Initialize the stopping rule and its state."""
        if patience < 1:
            raise ValueError("patience must be at least 1")
        if min_delta < 0:
            raise ValueError("min_delta must be non-negative")
        if objective < 0:
            raise ValueError("objective must be non-negative")
        self.patience, self.min_delta, self.objective = patience, min_delta, objective
        self.reset()

    def reset(self) -> None:
        """Clear the best value, stale count, and stop request."""
        self.best, self.stale, self.stop_requested = np.inf, 0, False

    def __call__(self, info: dict) -> None:
        """Update stopping state from a standard solver progress event.

        :param info: Progress data containing a two-dimensional ``pareto_F``.
        :type info: dict
        :returns: Nothing.
        :rtype: None
        """
        front = np.asarray(info["pareto_F"], dtype=float)
        if front.size == 0:
            return
        value = float(front[:, self.objective].min())
        if value < self.best - self.min_delta:
            self.best, self.stale = value, 0
        else:
            self.stale += 1
            self.stop_requested = self.stale >= self.patience


class ProgressCallback:
    """Standard progress reporter shared by every solver backend.

    Output format::

          gen |   n_eval |  n_nds | progress |  elapsed |      eta | objectives
            1 |       60 |      4 |     0.6% |     2.1s |   347.9s | rmse=1.2345

    :param frequency: Print every *frequency* callback invocations (default 1).
    :type frequency: int
    :param verbose: Whether to print progress.  The wrapped callback still runs
        when this is ``False``.
    :type verbose: bool
    :param callback: Optional callable receiving the enriched standard progress
        dictionary after every optimizer iteration.
    :type callback: Callable or None
    """

    def __init__(self, frequency: int = 1, verbose: bool = True, callback=None) -> None:
        if frequency < 1:
            raise ValueError(f"frequency must be >= 1; got {frequency!r}")
        self.frequency = frequency
        self.verbose = verbose
        self.callback = callback
        self.reset()

    def reset(self) -> None:
        """Reset counters and timing so the callback can be reused."""
        self._call_count = 0
        self._started = time.perf_counter()
        self._header_printed = False
        if hasattr(self.callback, "reset"):
            self.callback.reset()

    @property
    def stop_requested(self) -> bool:
        """Whether the wrapped callback requested graceful termination.

        :returns: Whether the wrapped callback requested termination.
        :rtype: bool
        """
        return bool(getattr(self.callback, "stop_requested", False))

    def __call__(self, info: dict) -> None:
        """Print a progress line if the invocation count hits *frequency*.

        :param info: Progress dictionary supplied by the solver (see the module
            docstring for the expected keys).
        :type info: dict
        :returns: ``None``.
        :rtype: None
        """
        self._call_count += 1
        elapsed = time.perf_counter() - self._started
        completed = info.get("completed", info["generation"])
        total = info.get("total")
        progress = min(completed / total, 1.0) if total else None
        eta = elapsed * (1.0 - progress) / progress if progress else None
        event = {
            **info,
            "completed": completed,
            "total": total,
            "progress": progress,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
        }

        if self.callback is not None:
            self.callback(event)
        if not self.verbose or self._call_count % self.frequency != 0:
            return

        pareto_F = np.asarray(event["pareto_F"])
        obj_names     = info["objective_names"]
        minimize_flags = info["minimize_flags"]

        best_parts: list[str] = []
        if pareto_F.ndim == 2 and len(pareto_F) > 0:
            for j, (name, minimize) in enumerate(zip(obj_names, minimize_flags)):
                # pareto_F is in minimisation form; argmin is always "best"
                raw = float(pareto_F[:, j].min())
                display = raw if minimize else -raw
                best_parts.append(f"{name}={display:.4f}")
        else:
            best_parts = [f"{name}=N/A" for name in obj_names]

        if not self._header_printed:
            print(
                "  gen |   n_eval |  n_nds | progress |  elapsed |      eta | objectives",
                flush=True,
            )
            print(
                "------|----------|--------|----------|----------|----------|-----------",
                flush=True,
            )
            self._header_printed = True

        progress_str = f"{progress:8.1%}" if progress is not None else "     N/A"
        eta_str = f"{eta:8.1f}s" if eta is not None else "      N/A"
        print(
            f"{event['generation']:5d} | {event['n_evals']:8d} |"
            f" {event['n_pareto']:6d} | {progress_str} | {elapsed:8.1f}s |"
            f" {eta_str} | {'  '.join(best_parts)}",
            flush=True,
        )
