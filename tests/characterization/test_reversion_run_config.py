"""tests/test_run_reversion/config.yml has to sit inside a narrow window.

That config exists to reach the reversion chain, which the main test config
never has. Its threshold is the only thing that differs, and it gates two
different stages in opposite directions:

    too high   the plan stage sets skip_steering, because every cold-start
               seed is under the threshold, and no steering runs at all
    too low    no steered design passes the ra_eff gate in
               bin/reversion.py, so build-contaminated checks nothing

Both failures are quiet. The run exits 0 and produces a tree either way, and
the only trace is an empty reversion plan. The first attempt at this config set
25.0 and hit the upper failure: job 25370914 came back with skip_steering true
after 7m19s having tested nothing.

So the window is asserted here, in the laptop tier, against the measured poses
recorded in the config's own header. The numbers are 6G10's, and the main
config's committed run is where they come from.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN = REPO_ROOT / "tests" / "test_run" / "config.yml"
REVERSION = REPO_ROOT / "tests" / "test_run_reversion" / "config.yml"

# Measured on 6G10, job 25370914 for the cold start and the run of 2026-11-28
# for the steered poses. Both are quoted in the reversion config's header.
COLD_START_SEEDS = (23.881, 23.689, 24.187)
BEST_STEERED = 22.128

pytestmark = pytest.mark.skipif(
    not REVERSION.is_file(), reason="no reversion config in this checkout")


def _scalars(path: Path) -> dict[str, str]:
    """Scalar `key: value` lines, comments stripped. Hand-parsed, because this
    module runs in the laptop tier where yaml is in the `runtime` extra."""
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, _, v = line.partition(":")
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


@pytest.fixture(scope="module")
def cfg() -> dict[str, str]:
    return _scalars(REVERSION)


@pytest.mark.logic
def test_the_threshold_leaves_the_cold_start_failing(cfg):
    """The upper bound. If every cold-start seed is under the threshold the
    plan stage short-circuits and nothing downstream runs."""
    t = float(cfg["negsteer_rmsd_threshold"])
    assert t <= min(COLD_START_SEEDS), (
        f"negsteer_rmsd_threshold is {t}, at or above the lowest cold-start "
        f"seed {min(COLD_START_SEEDS)}. The plan stage will set skip_steering "
        f"and the run will test nothing while still exiting 0.")


@pytest.mark.logic
def test_the_threshold_lets_one_steered_design_through(cfg):
    """The lower bound. build-contaminated only checks candidates under the
    threshold, so below the best steered pose it checks none."""
    t = float(cfg["negsteer_rmsd_threshold"])
    assert t > BEST_STEERED, (
        f"negsteer_rmsd_threshold is {t}, at or below the best steered pose "
        f"{BEST_STEERED}. No candidate will pass the ra_eff gate, "
        f"build-contaminated will report 0 checked, and plan-reversions will "
        f"write an empty plan, which is the state this config exists to fix.")


@pytest.mark.logic
def test_the_threshold_is_the_only_thing_that_differs(cfg):
    """Everything else must track the main config, or this stops being the
    same run with one gate moved and becomes a second configuration to
    maintain. The name differs so the two runs are distinguishable."""
    main = _scalars(MAIN)
    allowed = {"name", "negsteer_rmsd_threshold"}
    differing = {k for k in set(main) | set(cfg)
                 if main.get(k) != cfg.get(k)} - allowed
    assert not differing, (
        "the reversion config has drifted from tests/test_run/config.yml on "
        f"{sorted(differing)}. Only the name and the threshold may differ.")


@pytest.mark.logic
def test_the_header_says_the_setting_is_not_scientific(cfg):
    """A 23 A threshold calls a badly wrong pose passing. Anyone who finds
    this file needs to know that before copying it, so the warning is part of
    the file rather than part of a commit message."""
    body = REVERSION.read_text()
    assert "NOT A SCIENTIFIC SETTING" in body
    assert "negative-steering-analyses" in body, (
        "the header no longer says the analyses do not use this setting")


@pytest.mark.logic
def test_the_runner_can_be_pointed_at_it():
    """The config is only reachable because tests/test_run.slurm.sh takes
    --config. Without that it is a file nothing runs."""
    runner = (REPO_ROOT / "tests" / "test_run.slurm.sh").read_text()
    assert "--config" in runner, (
        "tests/test_run.slurm.sh no longer accepts --config, so the reversion "
        "config cannot be run at all")
    assert "test_run_reversion/config.yml" in runner, (
        "the runner's usage block no longer shows how to reach the reversion "
        "config, which is the only way anyone will find it")
