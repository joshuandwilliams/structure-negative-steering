"""HPC tier: assert the reversion chain actually executed.

Four stages had never run on hardware. tests/test_run/config.yml drives both
entry points and across five cluster runs produced zero reversion verdicts,
because bin/reversion.py only contamination-checks candidates already under
negsteer_rmsd_threshold and on 6G10 no steered pose ever is. The stages were
covered by laptop-tier tests on synthetic trees and by -stub-run, and by
nothing on a GPU.

tests/test_run_reversion/config.yml exists to close that, and these assert on
what it produces:

    ./scripts/submit.sh test-run --config tests/test_run_reversion/config.yml

Point elsewhere with NEGSTEER_REVERSION_RUN_DIR. They skip cleanly when that
tree is absent, so they cost nothing on a laptop.

What is deliberately NOT asserted is which verdict came back. The first run,
job 25371003, gave pose_collapses on a reverted ra_eff of 27.936 Å. That is a
real outcome and not a failure of the chain: reverting the contaminating
mutation put the pose somewhere else again. Requiring pose_holds would make
this test a claim about Boltz rather than about whether the stages ran, and it
would fail for a reason unrelated to the engine. The verdict must be one the
engine can assign, and the reverted value must be recorded, which is what these
check.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(os.environ.get(
    "NEGSTEER_REVERSION_RUN_DIR",
    REPO_ROOT / "tests" / "test_run_reversion"))
RUN = RUN_ROOT / "run"
CYCLE0 = RUN / "cycle_0"

# The verdicts harvest-reversions can assign. pose_holds is the one that keeps
# a design; the rest are its documented failure routes, and
# negative-steering-analyses treats each of them as a failed seed.
KNOWN_VERDICTS = {"pose_holds", "pose_collapses", "new_contamination",
                  "pose_holds_not_intact", "missing_verdict", "unknown"}

needs_run = pytest.mark.skipif(
    not (CYCLE0 / "contaminated.json").is_file(),
    reason=f"no reversion run under {RUN}. Run: ./scripts/submit.sh test-run "
           "--config tests/test_run_reversion/config.yml")


def _json(path: Path):
    return json.loads(path.read_text())


def _rows() -> list[dict]:
    with (RUN / "raw_per_seed_results.csv").open() as fh:
        return list(csv.DictReader(fh))


@pytest.mark.check_test_run
@needs_run
def test_steering_was_not_skipped():
    """The upper bound on the threshold, checked on the run rather than on the
    config. Above the cold start, the plan sets skip_steering and every stage
    below this is unreachable. A 25.0 threshold did exactly that."""
    plan = _json(CYCLE0 / "plan.json")
    assert not plan.get("skip_steering"), (
        "the plan skipped steering, so no steered design existed to "
        "contamination-check and this whole tier tested nothing")
    assert float(plan["rmsd_threshold"]) > 5.0, (
        "this tree was produced with the shipped 5 A threshold, which cannot "
        "reach reversion on this target. It is the wrong run to assert on.")


@pytest.mark.check_test_run
@needs_run
def test_the_ra_eff_gate_both_passed_and_skipped_candidates():
    """Both branches in one run. A threshold that passed everything would
    leave the skip branch untested, and one that passed nothing would leave
    the whole chain untested."""
    cont = _json(CYCLE0 / "contaminated.json")
    n_checked = cont["n_checked"]
    steered = [r for r in _rows() if r.get("design") != "initial"]
    assert n_checked >= 1, "no candidate passed the gate, so nothing was checked"
    assert n_checked < len(steered), (
        f"all {n_checked} candidates passed the gate, so the skip branch at "
        f"bin/reversion.py:1258 never ran")


@pytest.mark.check_test_run
@needs_run
def test_contamination_was_found_and_cleared_the_majority_gate():
    """build-contaminated has to find contamination and the per-design
    majority rule has to trigger, or plan-reversions writes an empty plan and
    the fan-out below is a no-op."""
    cont = _json(CYCLE0 / "contaminated.json")
    assert cont["n_contaminated"] >= 1, (
        "no checked candidate was contaminated, so no reversion was queued")
    assert cont.get("contaminated"), "contaminated.json lists no entries"
    entry = cont["contaminated"][0]
    for key in ("label", "design_idx", "seed_index", "design_workdir"):
        assert key in entry, f"a contaminated entry carries no {key}"


@pytest.mark.check_test_run
@needs_run
def test_a_non_empty_reversion_plan_was_staged():
    plan = _json(CYCLE0 / "reversion_plan.json")
    staged = plan.get("reversions") or plan.get("entries") or []
    assert staged, (
        f"reversion_plan.json staged nothing. Keys present: {sorted(plan)}")


@pytest.mark.check_test_run
@needs_run
def test_the_reversion_fan_out_produced_predictions():
    """The stage that costs GPU time. One reverted sequence is predicted once
    per seed, so this is the fan-out rather than a single call."""
    revs = sorted(p for p in (CYCLE0 / "reversions").iterdir() if p.is_dir())
    assert revs, "no reversion prediction directories"
    assert len(revs) > 1, (
        f"only {len(revs)} reversion prediction, so the per-seed fan-out did "
        f"not happen")
    assert (CYCLE0 / "reversion_results.json").is_file()
    assert (CYCLE0 / "reversion_results_per_seed.json").is_file()


@pytest.mark.check_test_run
@needs_run
def test_a_verdict_and_a_reverted_value_reached_the_per_seed_table():
    """The output the analyses read. A verdict with no reverted_ra_eff is a
    hole: confidence_common._final_seed_value routes on the verdict and then
    reads the reverted value, so one without the other makes the seed
    unusable."""
    with_verdict = [r for r in _rows()
                    if (r.get("reversion_verdict") or "").strip()]
    assert with_verdict, (
        "no row carries a reversion_verdict, so harvest-reversions wrote "
        "nothing into the per-seed table even though a plan was staged")

    for r in with_verdict:
        verdict = r["reversion_verdict"].strip()
        assert verdict in KNOWN_VERDICTS, (
            f"{r['design']}: verdict {verdict!r} is not one the engine "
            f"assigns. Known: {sorted(KNOWN_VERDICTS)}")
        ra = (r.get("reverted_ra_eff_vs_truth") or "").strip()
        assert ra, (
            f"{r['design']}: verdict {verdict!r} with no "
            f"reverted_ra_eff_vs_truth. The analyses read that pair together.")
        float(ra)


@pytest.mark.check_test_run
@needs_run
def test_the_reverted_rows_are_the_ones_that_were_contaminated():
    """The chain has to stay joined up. A verdict on a design that was never
    contaminated would mean the harvest matched the wrong rows."""
    cont = _json(CYCLE0 / "contaminated.json")
    labels = {e["label"] for e in cont["contaminated"]}
    verdicted = {r["design"] for r in _rows()
                 if (r.get("reversion_verdict") or "").strip()}
    assert verdicted <= labels, (
        f"rows carry a verdict without having been contaminated: "
        f"{sorted(verdicted - labels)}")
