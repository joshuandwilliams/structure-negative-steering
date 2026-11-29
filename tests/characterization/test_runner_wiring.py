"""tests/test_run.slurm.sh must hand each assertion module the tree it needs.

This is a text-level check on the runner, in the laptop tier, because the path
it guards runs only on a GPU node with NEGSTEER_TEST_CONTAINER set. Nothing
else exercises it, which is exactly how it came to be wrong.

What was wrong: the runner builds a `.cli_view` directory whose `run` is a
symlink to `run_cli`, so test_engine_single_run.py can assert on the CLI output
without learning a second layout. It then handed that same directory to
test_single_run_cli_matches_orchestrator.py, which reads <dir>/run and
<dir>/run_cli as two separate trees. Against `.cli_view` the orchestrator side
resolves to the CLI run and the CLI side does not exist, so the comparison
could only skip. Had both resolved it would have compared the CLI run against
itself and passed without comparing anything.

The comparison module carries its own guard against that, in
test_the_two_run_directories_are_not_the_same_tree. These assert the runner
does not put it in that position to begin with.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "tests" / "test_run.slurm.sh"

COMPARISON = "test_single_run_cli_matches_orchestrator.py"


@pytest.fixture(scope="module")
def body() -> str:
    """The runner with its comment lines removed.

    The module names appear in the header comments too, so matching against
    the raw text would find prose rather than an invocation.
    """
    return "\n".join(line for line in RUNNER.read_text().splitlines()
                      if not line.lstrip().startswith("#"))


@pytest.mark.logic
def test_the_runner_still_runs_the_comparison(body):
    assert COMPARISON in body, (
        "the runner no longer invokes the orchestrator-to-CLI comparison, so "
        "--via-cli proves only that the tool ran, not that it agrees")


@pytest.mark.logic
def test_the_comparison_is_given_the_real_tree_not_the_cli_view(body):
    """The invocation that names the comparison must set
    NEGSTEER_SINGLE_RUN_DIR to SINGLE_RUN_DIR, the directory holding both
    run/ and run_cli/, and not to SINGLE_RUN_ASSERT_DIR, which is .cli_view
    under --via-cli."""
    # The comparison's own invocation: the nearest env assignment above the
    # line that names the module.
    upto = body[:body.index(COMPARISON)]
    assignment = upto[upto.rindex('env NEGSTEER_SINGLE_RUN_DIR'):].splitlines()[0]
    assert '"$SINGLE_RUN_DIR"' in assignment, (
        f"the comparison is invoked with {assignment.strip()}, which under "
        "--via-cli is the .cli_view shim. It would then compare the CLI run "
        "against itself.")


@pytest.mark.logic
def test_the_engine_assertions_keep_the_cli_view(body):
    """The other half of the same split. test_engine_single_run.py does want
    the view, because it asserts on one run and the view is how the CLI run is
    presented as `run`."""
    head = body[:body.index(COMPARISON)]
    assignment = head[head.index('env NEGSTEER_SINGLE_RUN_DIR'):].splitlines()[0]
    assert '"$SINGLE_RUN_ASSERT_DIR"' in assignment, (
        "the engine assertions are no longer given SINGLE_RUN_ASSERT_DIR, so "
        "a --via-cli run would assert on the orchestrator's output instead of "
        "the CLI's")


@pytest.mark.logic
def test_a_failing_comparison_cannot_be_masked(body):
    """Two pytest invocations mean two exit codes. The script must not report
    success because the first one passed."""
    assert '[ "$PYTEST_RC" -eq 0 ] && PYTEST_RC=$CMP_RC' in body, (
        "the comparison's exit code is not folded into the script's, so a "
        "failing comparison would leave the job green")


REVERSION = "test_reversion_run.py"


@pytest.mark.logic
def test_the_runner_runs_the_reversion_assertions(body):
    """test_reversion_run.py asserts that the reversion chain executed. If the
    runner does not invoke it, it is a module nothing runs, which is the
    failure this tier exists to catch."""
    assert REVERSION in body, (
        "the runner no longer invokes the reversion assertions, so a run that "
        "reached the reversion chain would assert nothing about it")


@pytest.mark.logic
def test_the_reversion_assertions_are_gated_on_contamination_being_found(body):
    """The gate has to read contaminated.json's CONTENTS, not test that the
    file exists.

    build-contaminated writes it on every run, carrying "n_checked": 0 when no
    candidate cleared the ra_eff gate. An earlier version here tested
    `[ -f ... ]` on the strength of a comment claiming otherwise, so the module
    was included on runs with no reversion and job 25372831 failed 8
    assertions.
    """
    block = body[:body.index(REVERSION)]
    assert "n_contaminated" in block, (
        "the reversion assertions are not gated on n_contaminated, so they "
        "will be included on a run that reached no reversion at all")
    gate = block[block.rindex("contaminated.json"):]
    assert "-f " not in gate.splitlines()[0], (
        "the gate tests for the file rather than reading it")


@pytest.mark.logic
def test_the_reversion_module_is_given_its_tree(body):
    """It reads NEGSTEER_REVERSION_RUN_DIR, not NEGSTEER_SINGLE_RUN_DIR, and
    it needs the real tree rather than the .cli_view shim, because it reads
    cycle_0/ directly."""
    assert 'NEGSTEER_REVERSION_RUN_DIR="$SINGLE_RUN_ASSERT_DIR"' in body, (
        "the reversion assertions are not given SINGLE_RUN_ASSERT_DIR. They "
        "read <dir>/run, and under --via-cli the run this job produced is "
        "run_cli, which only the .cli_view shim presents as `run`. Given "
        "SINGLE_RUN_DIR they would assert on the orchestrator's tree instead, "
        "which is what happened in job 25372831.")


@pytest.mark.logic
def test_the_cli_view_shim_carries_the_config(body):
    """single_run.py derives every expected value from <dir>/config.yml, so the
    shim has to present one.

    The shim linked `run` and `inputs` and not `config.yml`, so under --via-cli
    the parser read nothing and the assertions compared against 0 seeds and an
    empty run name. Job 25376313 failed two assertions that way. It stayed
    hidden until NEGSTEER_TEST_CONTAINER was set, because until then nothing
    ran this path.
    """
    shim = [ln for ln in body.splitlines() if ".cli_view/" in ln]
    assert shim, "the .cli_view shim is gone; re-read this test before deleting it"
    linked = {ln.rsplit("/", 1)[-1].strip().strip('"') for ln in shim}
    for needed in ("run", "inputs", "config.yml"):
        assert needed in linked, (
            f"the .cli_view shim does not present {needed!r}. It links "
            f"{sorted(linked)}. single_run.py reads config.yml from there and "
            f"test_engine_single_run.py reads run/ and inputs/.")
