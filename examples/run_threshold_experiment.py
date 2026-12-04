# (c) Copyright Riverlane 2020-2026. All rights reserved.

"""Estimate the surface-code threshold from pairwise crossing points.

This example uses :class:`~deltakit_explorer.analysis.threshold.ThresholdEstimator`
to find where the logical error probability (LEP) curves of neighbouring code
distances cross. Below that physical error rate, a larger code does better;
above it, a larger code does worse.

Setup (the estimator's defaults unless noted):

* Code: rotated planar (surface) code, Z-basis memory experiment with
  ``d`` rounds.
* Noise: SI1000 circuit-level noise.
* Decoder: MWPM (PyMatching).
* Search range: ``p`` in [0.001, 0.01]. The upper bound is lowered from the
  default 0.05 because above ~0.01 every distance saturates at LEP ~ 0.5.
* Distance pairs: (3, 5), (5, 7), (7, 9).

For each pair, the script bisects on ``p``. At each step it adds shots until
the two LEP error bars separate. It logs each crossing point with its
uncertainty, which is half the width of the final bisection bracket. That
figure is the search's resolution, not a rigorous confidence interval.

No finite-size-scaling extrapolation is done, so each crossing point is a
finite-size estimate of the threshold. For SI1000 they should cluster
around p ~ 0.004.

Output:
    ``threshold_plot.png`` in the current working directory. It shows LEP
    against physical error rate for each distance, with the crossing points
    and their uncertainties marked.

Usage:
    python run_threshold_experiment.py

Runtime grows quickly with distance: d = 9 at up to 10^5+ shots per point
can take several minutes.
"""


import logging

from deltakit_explorer.analysis.threshold import ThresholdEstimator

# Import the central dispatcher instead of the specific threshold plot
from deltakit_explorer.plotting import plot
from deltakit_explorer.plotting.plotting import ThresholdData

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_threshold_experiment() -> None:
    """Estimate pairwise threshold crossing points and save a threshold plot.

    For each pair of neighbouring code distances, bisect on the physical error
    rate to find where their logical error probabilities cross. Log each
    crossing point with its uncertainty, then plot every simulated point with
    the crossings marked.

    Side effects:
        Writes ``threshold_plot.png`` to the current working directory.
    """
    logger.info("Starting quantum simulations across multiple code distances...")

    # SI1000 crossings sit around p~0.004; above ~0.01 every distance saturates
    # at LEP~0.5, so comparisons there are pure noise and mislead the bisection.
    estimator = ThresholdEstimator(max_p=0.01)

    # Only neighbouring distances are compared. Each pair gives its own
    # finite-size estimate of the threshold, and the estimates should get
    # closer together as the distances grow.
    distance_pairs = [(3, 5), (5, 7), (7, 9)]

    logger.info("Running bisection searches for each distance pair...")

    # Only neighbouring distances are compared. Each pair gives its own
    # finite-size estimate of the threshold, and the estimates should get
    # closer together as the distances grow.
    crossing_points = estimator.estimate_crossing_points(distance_pairs)

    # Half-width of each pair's final bisection bracket. This is the search's
    # resolution, not a confidence interval: a bisection step decided on a
    # statistical fluctuation can leave the true crossing outside the bracket.
    crossing_errors = estimator.get_crossing_uncertainties()

    logger.info("--- Pairwise Crossing Points ---")
    for (d_low, d_high), p_cross in sorted(crossing_points.items()):
        logger.info(
            "d = (%d, %d): p_cross = %.2e ± %.0e",
            d_low,
            d_high,
            p_cross,
            crossing_errors[(d_low, d_high)],
        )

    logger.info("Generating threshold graph...")

    # The search history holds every (p, LEP, error bar) point simulated during
    # bisection, grouped by distance. These points are the curves on the plot.
    fig, _ = plot(
        ThresholdData(
            history_data=estimator.get_search_history(),
            crossing_points=crossing_points,
            crossing_errors=crossing_errors,
        )
    )

    output_filename = "threshold_plot.png"
    # The white facecolor keeps the PNG readable in dark-themed viewers.
    fig.savefig(output_filename, dpi=300, bbox_inches="tight", facecolor="white")
    logger.info("Saved threshold plot to %s", output_filename)

if __name__ == "__main__":
    run_threshold_experiment()
