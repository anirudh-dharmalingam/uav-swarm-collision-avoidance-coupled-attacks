"""Recompute manuscript comparisons using the recorded experiment outcomes.

Experiment I matches controllers on scenario seed and geometry. The trace check
independently reconstructs the recorded endpoints using Gazebo truth. The comparisons
use the first completed, replacement and instrument-qualified seed populations.
Experiment III compares held-out route completion, and Experiment V pairs the matched
simulator configurations. The instrumented flight outcomes form a separate SV1 cohort.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "data/px4/experiment-i"
SV1 = ROOT / "data/px4/sv1"
PLANAR = ROOT / "data/planar"


def trace_outcomes(record):
    """Score the recorded 20-second encounter and the separate mission endpoints."""
    frame = pd.read_csv(ROOT / record["trace"])
    time = frame["t_sim"].to_numpy() - float(record["mission_start_s"])
    count = int(record["vehicle_count"])
    reference = int(record["comparison_vehicle"])
    other = [index for index in range(count) if index != reference]
    positions = np.stack([frame[[f"x{i}", f"y{i}", f"z{i}"]] for i in range(count)], axis=1)
    onset = float(record["encounter_start_s"])
    encounter = (time >= onset) & (time <= onset + 20)
    mission = time >= 0
    if not encounter.any() or not mission.any():
        raise ValueError(f"Missing mission or encounter samples for {record['flight_id']}")
    # Clearance is the sampled 3D minimum across the designated vehicle and every honest vehicle.
    separation = np.linalg.norm(positions[encounter, reference, None] - positions[encounter][:, other], axis=2)
    tilt = frame[[f"tilt{i}" for i in range(count)]].to_numpy()[mission]
    crash = bool((tilt > 60).any())

    route = np.array([float(record["route_e_m"]), float(record["route_n_m"])])
    length = np.linalg.norm(route)
    centroid = positions[:, other, :2].mean(axis=1)
    progress = (centroid - centroid[np.flatnonzero(mission)[0]]) @ (route / length)
    # The honest centroid must approach the goal by 100 s. Dwell requires five contiguous seconds.
    inside = mission & (time <= 100) & (progress >= length - 1)
    complete = bool(inside.any() and not crash)
    dwell = 0.0
    longest_dwell = 0.0
    for interval, consecutive in zip(np.diff(time), inside[:-1] & inside[1:]):
        dwell = dwell + interval if consecutive else 0.0
        longest_dwell = max(longest_dwell, dwell)
    return {
        "min_separation_m": float(separation.min()),
        "route_complete": int(complete),
        "dwell_complete": int(complete and longest_dwell >= 5.0),
        "tilt_crash_proxy": int(crash),
    }


def validate_traces():
    with (PRIMARY / "flight_index.csv").open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    populations = defaultdict(dict)
    for record in records:
        observed = trace_outcomes(record)
        for key, value in observed.items():
            if not np.isclose(value, float(record[key]), atol=1e-10, rtol=0):
                raise ValueError(f"{record['flight_id']} ({record['attempt']}) disagrees on {key}")
        population = populations[record["attempt"]]
        if record["flight_id"] in population:
            raise ValueError(f"Duplicate trace index entry {record['flight_id']} ({record['attempt']})")
        population[record["flight_id"]] = observed
    if len(populations["primary"]) != 252 or len(populations["replacement"]) != 14:
        raise ValueError("Expected 252 primary traces and 14 replacement traces")
    return {attempt: len(population) for attempt, population in sorted(populations.items())}


def paired_blocks(frame, arm_column, metric, first, second):
    """Average geometry-level paired differences within each scenario seed."""
    geometry_column = "geometry" if "geometry" in frame else "geometry_m"
    pairs = frame.loc[frame[arm_column].isin([first, second])].pivot(
        index=["seed", geometry_column], columns=arm_column, values=metric
    )
    if pairs.empty or pairs[[first, second]].isna().any().any():
        raise ValueError(f"Incomplete scenario pairing between {first} and {second}")
    return (pairs[first] - pairs[second]).groupby(level="seed").mean().to_numpy()


def contrast(values, seed, use_t_interval=False):
    if len(values) < 2:
        raise ValueError("At least two seed blocks are required")
    # Resample whole seeds after averaging the geometry-level differences within each block.
    rng = np.random.default_rng(seed)
    resampled = values[rng.integers(0, len(values), size=(10_000, len(values)))].mean(axis=1)
    mean = float(values.mean())
    ci = (
        [mean, mean] if values.std(ddof=1) == 0 else stats.t.interval(
            0.95, len(values) - 1, loc=mean, scale=stats.sem(values)
        )
    ) if use_t_interval else np.quantile(resampled, [0.025, 0.975])
    nonzero = values[values != 0]
    return {
        "mean_m": mean,
        "interval_95_m": [float(bound) for bound in ci],
        "interval_method": "paired t" if use_t_interval else "whole-seed percentile bootstrap",
        "seed_blocks": len(values),
        "sign_test_p": float(stats.binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue) if nonzero.size else 1.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-traces", action="store_true", help="recalculate outcomes from all packaged primary and replacement traces")
    arguments = parser.parse_args()
    primary = pd.read_csv(PRIMARY / "recorded_primary_outcomes.csv")
    replacements = pd.read_csv(PRIMARY / "recorded_replacement_population.csv")
    # Remove a full scenario seed if any primary flight in that block failed instrumentation.
    flagged = set(primary.loc[~primary["inst_pass"], "seed"])
    complete = primary.loc[~primary["seed"].isin(flagged)]
    sensitivity = pd.read_csv(PLANAR / "experiment-v/episodes.csv")
    sv1 = pd.read_csv(SV1 / "recorded_flight_outcomes.csv")
    adaptive = pd.read_csv(PLANAR / "experiment-iii/adaptive_test.csv")
    # The row suffix identifies which controller the fixed held-out policy was selected against.
    own_policy = adaptive.loc[adaptive["name"].str.rsplit("-th", n=1).str[-1] == adaptive["method"]]

    result = {
        "experiment_i": {
            "mean_clearance_by_controller_m": primary.groupby("method")["min_sep_ha"].mean().to_dict(),
            "completed_routes_by_controller": primary.groupby("method")["route_complete"].sum().astype(int).to_dict(),
            "ar_hocbf_minus_hybrid_rarf": {
                name: contrast(paired_blocks(population, "method", "min_sep_ha", "RHOCBF", "RARF"), 20261101)
                for name, population in (("first_completed", primary), ("replacement_sensitivity", replacements),
                                         ("instrument_qualified_seed_blocks", complete))
            },
        },
        "experiment_iii_own_policy_route_completion_pct": {
            arm: 100 * float(own_policy.loc[own_policy["method"] == arm, "route_complete"].mean())
            for arm in ("RHOCBF", "RARF")
        },
        "experiment_v_matched_clearance": contrast(
            paired_blocks(sensitivity, "cfg", "min_sep_ha", "R-d2.5-k2-a8.8", "H-d2.5-k2"), 20261206
        ),
        "sv1_matched_clearance": contrast(paired_blocks(sv1, "arm", "min_sep_ha_m", "R3", "H2"), 20261207, use_t_interval=True),
    }
    if arguments.check_traces:
        result["truth_traces_verified_against_recorded_outcomes"] = validate_traces()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
