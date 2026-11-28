"""The greedy tracker can be trapped by a stationary distractor. This cannot.

On m388 the failure is not detection and not scoring: the animal was among the
candidates in all three annotated frames and was the TOP-scoring candidate in
two of them, while the tracker reported a commutator rod 112-378 px away. The
mechanism is `pick()`'s distance gate -- once on a stationary object, the
animal is permanently outside `allow = max_step * (gap + 1)`, and because the
rod is always within the gate of itself no miss is ever recorded, so the gate
never widens.

These tests build that exact situation and require the global pass to escape
it. The first one is the control: it asserts the greedy rule STAYS trapped, so
that if `pick()` is ever fixed independently these tests do not silently start
passing for the wrong reason.
"""

from __future__ import annotations

import numpy as np
import pytest

from blob_tracker import pick
from viterbi_track import viterbi_path

ROD = (395.0, 185.0)
N = 120
MAX_STEP = 22.0


def _trellis(animal_score=30.0, rod_score=29.0):
    """Animal runs across the maze; a stationary rod is offered every frame.

    The animal starts beside the rod (so the greedy rule can latch onto either)
    and then leaves at a speed well inside `max_step`. The rod always scores
    slightly LESS, so nothing here depends on the rod winning on score -- only
    on the distance gate, which is the real mechanism.
    """
    frames = np.arange(N)
    xs = np.linspace(ROD[0], 120.0, N)
    ys = np.linspace(ROD[1], 420.0, N)
    cands = []
    for k in range(N):
        cands.append([
            {"x": ROD[0], "y": ROD[1], "score": rod_score},
            {"x": float(xs[k]), "y": float(ys[k]), "score": animal_score},
        ])
    return frames, cands, np.column_stack([xs, ys])


def _greedy(cands, max_step=MAX_STEP):
    out, prev, gap = [], None, 0
    for cs in cands:
        c = pick(cs, prev, max_step, gap)
        if c is None:
            out.append((np.nan, np.nan)); gap += 1
        else:
            out.append((c["x"], c["y"])); prev, gap = (c["x"], c["y"]), 0
    return np.array(out)


def test_the_greedy_rule_is_trapped_by_a_stationary_distractor():
    """The control. If this ever fails, the premise of the others is gone."""
    frames, cands, truth = _trellis()
    got = _greedy(cands)
    err = np.hypot(got[:, 0] - truth[:, 0], got[:, 1] - truth[:, 1])
    # It tracks correctly at first -- both candidates are close -- then the
    # animal outruns the gate and the rod is all that remains viable.
    assert err[-1] > 200.0
    assert np.hypot(got[-1, 0] - ROD[0], got[-1, 1] - ROD[1]) < 1.0


def test_the_global_pass_follows_the_animal_instead():
    frames, cands, truth = _trellis()
    got = viterbi_path(frames, cands, max_step=MAX_STEP)
    err = np.hypot(got[:, 0] - truth[:, 0], got[:, 1] - truth[:, 1])
    assert np.nanmax(err) < 1.0, f"max error {np.nanmax(err):.1f} px"


def test_an_intermittent_score_loss_does_not_capture_the_path():
    """m388 frame 140: the rod outscored the animal by 4% IN THAT FRAME and the
    greedy rule took it. A path method should absorb such frames.

    Note what is NOT claimed. If a distractor outscores the animal in *every*
    frame and never moves, it is the higher-scoring path and this method will
    and should return it -- no amount of trajectory reasoning rescues a
    detector that is simply wrong throughout. The realistic case, and the one
    that matters here, is intermittent."""
    frames, cands, truth = _trellis(animal_score=30.0, rod_score=29.0)
    rng = np.random.default_rng(0)
    lost = rng.choice(np.arange(5, N - 5), size=N // 4, replace=False)
    for k in lost:                      # rod wins these frames by 4%, as on f140
        cands[k][0]["score"] = 31.2
        cands[k][1]["score"] = 30.0
    assert _greedy(cands)[-1][0] == pytest.approx(ROD[0]), "greedy must still be trapped"
    got = viterbi_path(frames, cands, max_step=MAX_STEP)
    err = np.hypot(got[:, 0] - truth[:, 0], got[:, 1] - truth[:, 1])
    # Early on the animal is still beside the rod, so swapping costs almost no
    # movement and a score-losing frame legitimately takes it -- an error of a
    # body length while the two objects overlap is not the failure in
    # question. What must not happen is the LOCK: the path staying on the rod
    # once the animal has left.
    sep = np.hypot(truth[:, 0] - ROD[0], truth[:, 1] - ROD[1])
    apart = sep > 50.0
    assert np.nanmax(err[apart]) < 1.0, (
        f"max error {np.nanmax(err[apart]):.1f} px once the animal is clear of the rod")
    assert err[-1] < 1.0


def test_a_genuinely_absent_animal_becomes_a_miss_not_a_lock():
    """When only the rod is on offer, the path should prefer MISS to asserting
    a position -- otherwise the output looks confident where it is blind."""
    frames = np.arange(40)
    cands = [[{"x": ROD[0], "y": ROD[1], "score": 2.0}] for _ in frames]
    got = viterbi_path(frames, cands, max_step=MAX_STEP, miss_cost=8.0)
    assert np.isnan(got[:, 0]).all()


def test_a_strong_single_candidate_is_still_taken():
    """The miss state must not swallow good frames."""
    frames = np.arange(40)
    cands = [[{"x": 100.0 + k, "y": 200.0, "score": 30.0}] for k in frames]
    got = viterbi_path(frames, cands, max_step=MAX_STEP)
    assert np.isfinite(got[:, 0]).all()


def test_recovery_after_a_run_of_misses_is_possible():
    """A lock is escapable only if re-entry after MISS is unconstrained by
    distance. This pins that: the animal vanishes, reappears far away, and the
    path must pick it up rather than hold the old position."""
    frames = np.arange(60)
    cands = []
    for k in frames:
        if k < 20:
            cands.append([{"x": 100.0, "y": 100.0, "score": 30.0}])
        elif k < 30:
            cands.append([])
        else:
            cands.append([{"x": 600.0, "y": 400.0, "score": 30.0}])
    got = viterbi_path(frames, cands, max_step=MAX_STEP)
    assert np.hypot(got[0, 0] - 100.0, got[0, 1] - 100.0) < 1.0
    assert np.isnan(got[25, 0])
    assert np.hypot(got[-1, 0] - 600.0, got[-1, 1] - 400.0) < 1.0


def test_an_independent_estimate_breaks_ties_in_its_favour():
    frames, cands, truth = _trellis(animal_score=29.0, rod_score=29.0)
    got = viterbi_path(frames, cands, max_step=MAX_STEP,
                       dlc_xy=truth.copy(), dlc_weight=5.0)
    assert np.hypot(got[-1, 0] - truth[-1, 0], got[-1, 1] - truth[-1, 1]) < 1.0


def test_the_prior_is_bounded_by_the_candidate_score_gap():
    """A WRONG prior must not be able to drag the path while the candidate
    evidence is clear -- but it is a bonus, not a veto, so a prior worth more
    than the score gap WILL win. That is the trade, and it sets the rule for
    `dlc_weight`: keep it below the typical margin between the animal and a
    distractor, here ~2 points.

    This is not the behaviour I first asserted. I expected trajectory evidence
    to override a persistently wrong prior; it does not, and pretending
    otherwise would have put an unjustified prior into production."""
    frames, cands, truth = _trellis(animal_score=31.0, rod_score=29.0)
    on_rod = np.tile(np.array(ROD, float), (N, 1))

    weak = viterbi_path(frames, cands, max_step=MAX_STEP, dlc_xy=on_rod, dlc_weight=1.0)
    assert np.hypot(weak[-1, 0] - truth[-1, 0], weak[-1, 1] - truth[-1, 1]) < 1.0

    strong = viterbi_path(frames, cands, max_step=MAX_STEP, dlc_xy=on_rod, dlc_weight=6.0)
    assert np.hypot(strong[-1, 0] - ROD[0], strong[-1, 1] - ROD[1]) < 1.0


def test_the_prior_must_match_the_frame_count():
    frames, cands, _ = _trellis()
    with pytest.raises(ValueError, match="dlc_xy"):
        viterbi_path(frames, cands, dlc_xy=np.zeros((5, 2)), dlc_weight=1.0)
