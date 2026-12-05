# (c) Copyright Riverlane 2020-2026. All rights reserved.
"""Pilot sampling to choose intervals for error-budget gradients."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
from numbers import Integral, Real
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from deltakit_circuit import Circuit

from . import _lambda
from ._discretisation import DiscretisationStrategy
from ._memory import MemoryGenerator, get_rotated_surface_code_memory_circuit
from ._parameters import FittingParameters, SamplingParameters
from ._post_processing import _compute_lambda_from_results


@dataclass(frozen=True)
class BoundSearchParameters:
    """Limits for a pilot search, independent of production sampling.

    Attributes:
        parameter_domains: Finite (lower, upper) limits, one per noise parameter.
        shots_per_trial: Shots per distance/round circuit at each probed value.
        min_logical_failures: Required failures in every pilot circuit.
        max_lep: Exclusive upper limit on each circuit's logical error probability.
        sensitivity_z_score: Required endpoint inverse-Lambda signal-to-noise ratio.
        max_iterations: Maximum endpoint pairs, in addition to the centre probe.

    Raises:
        ValueError: If domains, counts, or thresholds are invalid.
    """

    parameter_domains: Sequence[tuple[float, float]]
    shots_per_trial: int = 10_000
    min_logical_failures: int = 10
    max_lep: float = 0.45
    sensitivity_z_score: float = 3.0
    max_iterations: int = 8

    def __post_init__(self) -> None:
        domains = np.asarray(self.parameter_domains, dtype=float)
        if (
            domains.ndim != 2
            or domains.shape[1] != 2
            or not len(domains)
            or not np.isfinite(domains).all()
            or np.any(domains[:, 0] >= domains[:, 1])
        ):
            msg = "parameter_domains must contain finite, ordered pairs."
            raise ValueError(msg)
        object.__setattr__(self, "parameter_domains", tuple(map(tuple, domains)))
        for value in (
            self.shots_per_trial,
            self.min_logical_failures,
            self.max_iterations,
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                msg = "Pilot shot, failure, and iteration counts must be positive integers."
                raise ValueError(msg)
        if (
            not 0 < self.max_lep < 0.5
            or not np.isfinite(self.sensitivity_z_score)
            or self.sensitivity_z_score <= 0
        ):
            msg = (
                "Require 0 < max_lep < 0.5 and a finite positive "
                "signal-to-noise ratio threshold."
            )
            raise ValueError(msg)


@dataclass
class BoundsSearchResult:
    """A scalar interval and the evidence used to select it.

    Attributes:
        bounds: Validated (lower, upper) endpoints, or None if unresolved.
        pilot_data: All raw circuit counts, including unusable probes. Columns
            inverse_lambda and inverse_lambda_stddev retain available estimates;
            NaN denotes an unusable point. noise_0 is the varied scalar parameter.
        failure_reason: Explanation of an unresolved search, if available.
    """

    bounds: tuple[float, float] | None
    pilot_data: pd.DataFrame
    failure_reason: str | None = None


class BoundsDiscoveryError(RuntimeError):
    """Automatic budgeting failed to find a usable interval.

    Args:
        result: Unresolved scalar search, including all its pilot evidence.
    """

    def __init__(self, result: BoundsSearchResult) -> None:
        super().__init__(
            result.failure_reason
            or "No usable bounds found; inspect result.pilot_data, increase pilot shots, or supply explicit bounds."
        )
        self.result = result


@dataclass
class _ProbeResult:
    report: pd.DataFrame
    estimate: tuple[float, float] | None
    failure_reason: str | None = None


class _Separation(Enum):
    SUFFICIENT = auto()
    INSUFFICIENT = auto()
    REVERSED = auto()


def _scalar_noise(
    model: Callable[[Circuit, float], Circuit],
    circuit: Circuit,
    vector: npt.NDArray[np.floating],
) -> Circuit:
    # Keep the original circuit intact if the noise model mutates its input.
    return model(deepcopy(circuit), float(vector[0]))


def find_error_budget_bounds(
    noise_model: Callable[[Circuit, float], Circuit],
    noise_parameter: float,
    num_rounds_by_distances: Mapping[int, Sequence[int]],
    *,
    search_parameters: BoundSearchParameters,
    gradient_evaluation_scale: float = 0.5,
    fitting_parameters: FittingParameters = FittingParameters(),
    sampling_parameters: SamplingParameters = SamplingParameters(),
    memory_generator: MemoryGenerator
    | Mapping[int, Mapping[int, Circuit]] = get_rotated_surface_code_memory_circuit,
) -> BoundsSearchResult:
    """Find a scalar interval whose endpoints have distinguishable inverse-Lambda.

    First sample the evaluation point, then probe a quarter of its magnitude
    below and above it, within the domain. Expand until the endpoint difference
    divided by its standard deviation reaches the required signal-to-noise
    ratio. Bisect between feasible and infeasible points when a pilot fails.
    The search assumes a connected feasible interval around the evaluation
    point.

    Increasing the parameter must increase physical noise strength. A statistically
    significant decrease in inverse-Lambda leaves the bounds unresolved. Invalid
    calibration, experiments, or execution settings raise ``ValueError``.

    Args:
        noise_model: Callable adding noise using one scalar parameter.
        noise_parameter: Finite nonzero calibration value.
        num_rounds_by_distances: Round counts greater than one for at least two distances.
        search_parameters: Pilot limits with exactly one parameter domain.
        gradient_evaluation_scale: Positive calibration multiplier. The default
            evaluates the gradient at half the calibration value.
        fitting_parameters: Discretisation strategy used for the gradient fit.
        sampling_parameters: Batch size and worker count for the fixed-shot pilots.
        memory_generator: Noiseless circuit generator or precomputed circuit mapping.

    Returns:
        The selected interval, if found, with pilot counts and inverse-Lambda estimates.
    """
    strategy = fitting_parameters.discretisation_strategy
    logarithmic = strategy == DiscretisationStrategy.LOGARITHMIC
    center, domain, required = _validate_search_inputs(
        noise_parameter,
        gradient_evaluation_scale,
        num_rounds_by_distances,
        search_parameters,
        sampling_parameters,
        logarithmic,
    )
    sampling = replace(
        sampling_parameters,
        max_shots=search_parameters.shots_per_trial,
        lep_target_rse=0.0,
    )
    cache: dict[float, _ProbeResult] = {}

    def probe(value: float) -> tuple[float, float] | None:
        if value not in cache:
            cache[value] = _evaluate_probe(
                value,
                noise_model,
                num_rounds_by_distances,
                sampling,
                memory_generator,
                required,
                search_parameters,
            )
        return cache[value].estimate

    bounds, failure_reason = _search_bounds(
        probe, center, domain, logarithmic, search_parameters
    )
    if bounds is None and failure_reason is None:
        # Preserve the most recent diagnostic from a newly sampled probe.
        for result in reversed(cache.values()):
            if result.failure_reason is not None:
                failure_reason = result.failure_reason
                break
    reports = [result.report for result in cache.values()]
    pilot_data = pd.concat(reports, ignore_index=True)
    return BoundsSearchResult(bounds, pilot_data, failure_reason)


def _validate_search_inputs(
    noise_parameter: float,
    gradient_evaluation_scale: float,
    num_rounds_by_distances: Mapping[int, Sequence[int]],
    search: BoundSearchParameters,
    sampling_parameters: SamplingParameters,
    logarithmic: bool,
) -> tuple[float, tuple[float, float], set[tuple[int, int]]]:
    if (
        any(
            isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
            for x in (noise_parameter, gradient_evaluation_scale)
        )
        or gradient_evaluation_scale <= 0
    ):
        msg = "Calibration must be finite and gradient_evaluation_scale positive."
        raise ValueError(msg)
    center = float(noise_parameter * gradient_evaluation_scale)
    if len(search.parameter_domains) != 1:
        msg = "Scalar discovery requires exactly one parameter domain."
        raise ValueError(msg)
    domain = search.parameter_domains[0]
    valid_center = domain[0] < center < domain[1] and center != 0
    if not valid_center or (logarithmic and center <= 0):
        msg = "The evaluation point must be nonzero, inside its domain, and positive for a logarithmic fit."
        raise ValueError(msg)
    required = {(d, r) for d, rounds in num_rounds_by_distances.items() for r in rounds}
    if len(num_rounds_by_distances) < 2 or any(
        not isinstance(d, Integral)
        or d < 1
        or not len(rounds)
        or len(set(rounds)) != len(rounds)
        or any(not isinstance(r, Integral) or r <= 1 for r in rounds)
        for d, rounds in num_rounds_by_distances.items()
    ):
        msg = "Require two distances and distinct round counts greater than one."
        raise ValueError(msg)
    if any(
        isinstance(x, bool) or not isinstance(x, Integral) or x < 1
        for x in (sampling_parameters.batch_size, sampling_parameters.max_workers)
    ):
        msg = "batch_size and max_workers must be positive integers."
        raise ValueError(msg)
    return center, domain, required


def _evaluate_probe(
    value: float,
    noise_model: Callable[[Circuit, float], Circuit],
    num_rounds_by_distances: Mapping[int, Sequence[int]],
    sampling: SamplingParameters,
    memory_generator: MemoryGenerator | Mapping[int, Mapping[int, Circuit]],
    required: set[tuple[int, int]],
    search: BoundSearchParameters,
) -> _ProbeResult:
    _, _, report = _lambda._run_lambda_engine(
        partial(_scalar_noise, noise_model),
        [value],
        num_rounds_by_distances,
        sampling,
        memory_generator,
    )
    report = report.assign(inverse_lambda=np.nan, inverse_lambda_stddev=np.nan)
    usable, failure_reason = _validate_probe_counts(report, required, search, value)
    if not usable:
        return _ProbeResult(report, None, failure_reason)

    estimate = _estimate_inverse_lambda(num_rounds_by_distances, report)
    if estimate is not None:
        report[["inverse_lambda", "inverse_lambda_stddev"]] = estimate
    return _ProbeResult(report, estimate)


def _validate_probe_counts(
    report: pd.DataFrame,
    required: set[tuple[int, int]],
    search: BoundSearchParameters,
    value: float,
) -> tuple[bool, str | None]:
    counts = report.groupby(["distance", "num_rounds"]).sum(numeric_only=True)
    for key, row in counts.iterrows():
        if row.fails < search.min_logical_failures:
            constraint = f"below min_logical_failures={search.min_logical_failures}"
        elif row.fails / row.shots >= search.max_lep:
            constraint = f"LEP at or above max_lep={search.max_lep}"
        else:
            continue
        distance, num_rounds = cast("tuple[int, int]", key)
        reason = (
            f"Pilot probe at p={value:g} was infeasible: "
            f"distance={distance}, num_rounds={num_rounds} produced "
            f"{row.fails:g} logical failures after {row.shots:g} shots; "
            f"{constraint}. Inspect result.pilot_data, increase pilot "
            "shots, or supply explicit bounds."
        )
        return False, reason

    usable = (
        set(counts.index) == required
        and (counts.shots == search.shots_per_trial).all()
        and (counts.fails >= search.min_logical_failures).all()
        and (counts.fails / counts.shots < search.max_lep).all()
    )
    return bool(usable), None


def _estimate_inverse_lambda(
    num_rounds_by_distances: Mapping[int, Sequence[int]], report: pd.DataFrame
) -> tuple[float, float] | None:
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            fit = _compute_lambda_from_results(num_rounds_by_distances, report)
            estimate = (
                1 / fit.lambda_,
                _lambda.reciprocal_stddev(fit.lambda_, fit.lambda_std),
            )
    except (np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError):
        return None
    if np.isfinite(estimate).all() and min(estimate) > 0:
        return estimate
    return None


def _search_bounds(
    probe: Callable[[float], tuple[float, float] | None],
    center: float,
    domain: tuple[float, float],
    logarithmic: bool,
    search: BoundSearchParameters,
) -> tuple[tuple[float, float] | None, str | None]:
    center_estimate = probe(center)
    if center_estimate is None:
        return None, None

    feasible = [(center, center_estimate), (center, center_estimate)]
    infeasible: list[float | None] = [None, None]
    candidates = [
        max(domain[0], center - abs(center) / 4),
        min(domain[1], center + abs(center) / 4),
    ]
    for _ in range(search.max_iterations):
        for side, value in enumerate(candidates):
            estimate = probe(value)
            if estimate is None:
                infeasible[side] = value
            else:
                feasible[side] = (value, estimate)

        (lower, low_estimate), (upper, high_estimate) = feasible
        if lower < center < upper:
            separation = _classify_separation(
                low_estimate, high_estimate, search.sensitivity_z_score
            )
            if separation is _Separation.REVERSED:
                return None, (
                    "Inverse-Lambda decreases significantly as the parameter "
                    "increases; automatic bounds require increasing physical "
                    "noise strength."
                )
            if separation is _Separation.SUFFICIENT:
                return (lower, upper), None

        candidates = [
            _next_candidate(center, lower, infeasible[0], domain, logarithmic),
            _next_candidate(center, upper, infeasible[1], domain, logarithmic),
        ]
    return None, None


def _next_candidate(
    center: float,
    feasible: float,
    infeasible: float | None,
    domain: tuple[float, float],
    logarithmic: bool,
) -> float:
    if infeasible is None:
        value = np.clip(center + 2 * (feasible - center), *domain)
    else:
        value = feasible / 2 + infeasible / 2
    if logarithmic and value <= 0:
        return feasible / 2
    return float(value)


def _classify_separation(
    low: tuple[float, float], high: tuple[float, float], z_score: float
) -> _Separation:
    low_value, low_stddev = low
    high_value, high_stddev = high
    separation = high_value - low_value
    threshold = z_score * np.hypot(low_stddev, high_stddev)
    if separation < -threshold:
        return _Separation.REVERSED
    if separation >= threshold:
        return _Separation.SUFFICIENT
    return _Separation.INSUFFICIENT
