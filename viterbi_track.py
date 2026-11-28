#!/usr/bin/env python
"""Choose the animal's path through the candidates, instead of frame by frame.

`blob_tracker.pick()` extends one position greedily: it admits only candidates
within ``allow = max_step * (gap + 1)`` of the previous accepted point and
takes the best-scoring of those. That rule has a trap, and on 388 it is the
dominant error.

Measured on three frames the user annotated: the animal was among the
candidates in all three and was the TOP-scoring candidate in two, yet the
tracker reported a stationary commutator rod 112-378 px away. Once the track
latches onto a stationary object the animal is outside the 44 px gate forever;
and because the rod is always within the gate of ITSELF, no miss is recorded,
so `gap` never increments and the gate never widens. The tracker cannot
escape, however far the animal outscores it. Locks of 37 frames (2.5 s) occur,
and 3.5% of the session sits within 35 px of that rod.

A global pass has no such failure mode. Scoring whole paths, sitting on the rod
while a coherent animal path exists costs more in total than following the
animal, so the rod path is never the argmax. This is the standard Viterbi
recursion over a trellis whose states are the per-frame candidates:

    V[k][j] = emission(c_kj) + max_i ( V[k-1][i] - transition_cost(i -> j) )

with an explicit MISS state per frame so the animal may genuinely leave view,
and a backward pass to read off the best path. Candidates are few (median 2,
max 16 on this session), so the whole thing is O(n_frames * n_cand^2) with a
tiny constant.

Two design points worth stating, because both were wrong in my first draft:

* The transition cost must be *finite* for long jumps, not infinite. A hard
  gate here would rebuild the same trap one level up. Instead a jump is
  charged in proportion to how far it exceeds what the animal can do, so a
  large jump is possible when the evidence either side is strong.
* Re-entry after a miss must be cheaper than staying wrong. The miss state
  carries a fixed cost and no position, so a run of misses lets the path move
  anywhere -- which is how it recovers from a lock the greedy tracker cannot.

Usage:
    python viterbi_track.py --candidates cand.npz --out track.csv
    python viterbi_track.py --candidates cand.npz --dlc m388_dlc.npz --out track.csv

`cand.npz` is written by `blob_tracker.py track --dump-candidates`.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def viterbi_path(frames, cands, max_step=22.0, accept_score=8.0, miss_cost=4.0,
                 jump_scale=0.35, dlc_xy=None, dlc_weight=0.0, dlc_radius=60.0):
    """Best-scoring path through the per-frame candidate lists.

    Parameters
    ----------
    frames : (n,) int array of frame numbers.
    cands : list of n lists; each a list of dicts with x, y, score.
    max_step : px/frame the animal can plausibly cover. Not a gate -- the
        scale at which a transition starts being charged.
    accept_score : a candidate's emission is ``score - accept_score``, so one
        scoring below this is WORSE than admitting ignorance. Without it the
        MISS state is unreachable: every emission is positive, so the path
        always prefers a bad candidate to no candidate, and the output looks
        confident where it is blind. (My first draft had exactly that bug; the
        test for an absent animal caught it.)
    miss_cost : one-off penalty for ENTERING the miss state, not a per-frame
        charge. It suppresses flicker between a marginal candidate and MISS
        without making a genuine dropout expensive to represent.
    jump_scale : cost per px of excess movement beyond `max_step`.
    dlc_xy : optional (n, 2) array of an independent position estimate (NaN
        where unavailable). Used as a BONUS on candidates near it, never as a
        constraint -- see `dlc_weight`.
    dlc_weight : size of that bonus, in the same units as a candidate score.
        0 disables it. The bonus is applied only within `dlc_radius`, so a
        wrong DLC frame cannot drag the path anywhere; it can only fail to
        help.

    Returns
    -------
    (n, 2) array of positions, NaN where the path chose MISS.
    """
    n = len(frames)
    if n == 0:
        return np.zeros((0, 2))
    if dlc_xy is not None and dlc_weight > 0:
        dlc_xy = np.asarray(dlc_xy, float)
        if dlc_xy.shape != (n, 2):
            raise ValueError(f"dlc_xy must be ({n}, 2), got {dlc_xy.shape}")

    # emission: candidate score, plus the optional independent-estimate bonus
    emit, pos = [], []
    for k in range(n):
        cs = cands[k]
        e = np.array([c["score"] for c in cs], float) - accept_score
        p = np.array([[c["x"], c["y"]] for c in cs], float).reshape(-1, 2)
        if dlc_xy is not None and dlc_weight > 0 and len(cs) and np.isfinite(dlc_xy[k, 0]):
            d = np.hypot(p[:, 0] - dlc_xy[k, 0], p[:, 1] - dlc_xy[k, 1])
            e = e + dlc_weight * (d < dlc_radius)
        emit.append(e)
        pos.append(p)

    NEG = -1e18
    # state 0 .. m-1 are candidates, state m is MISS
    V_prev = np.array([0.0])          # before the first frame: a single origin
    P_prev = np.zeros((1, 2))
    back = []
    origin = True
    m_prev = None                     # index of the previous frame's MISS state
    for k in range(n):
        m = len(emit[k])
        V_cur = np.full(m + 1, NEG)
        bk = np.full(m + 1, -1, dtype=np.int32)
        for j in range(m):
            if origin:
                V_cur[j] = emit[k][j]
                bk[j] = 0
                continue
            # transition from every previous state
            d = np.hypot(P_prev[:, 0] - pos[k][j, 0], P_prev[:, 1] - pos[k][j, 1])
            cost = jump_scale * np.maximum(0.0, d - max_step)
            cost[~np.isfinite(d)] = 0.0        # from MISS: free to re-enter anywhere
            cand_v = V_prev - cost
            i = int(np.argmax(cand_v))
            V_cur[j] = cand_v[i] + emit[k][j]
            bk[j] = i
        # MISS state: zero emission, and entering it costs `miss_cost` once.
        # Staying in it is free, so a long genuine dropout is cheap while a
        # one-frame flicker is not.
        if origin:
            V_cur[m] = 0.0
            bk[m] = 0
        else:
            entry = V_prev - miss_cost
            entry[m_prev] = V_prev[m_prev] if m_prev is not None else entry[-1]
            i = int(np.argmax(entry))
            V_cur[m] = entry[i]
            bk[m] = i
        back.append(bk)
        P_cur = np.vstack([pos[k], [[np.nan, np.nan]]]) if m else np.array([[np.nan, np.nan]])
        V_prev, P_prev, origin, m_prev = V_cur, P_cur, False, m

    # backward pass
    out = np.full((n, 2), np.nan)
    j = int(np.argmax(V_prev))
    for k in range(n - 1, -1, -1):
        m = len(emit[k])
        if j < m:
            out[k] = pos[k][j]
        j = int(back[k][j])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True, help="npz from blob_tracker --dump-candidates")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-step", type=float, default=22.0)
    ap.add_argument("--accept-score", type=float, default=8.0)
    ap.add_argument("--miss-cost", type=float, default=4.0)
    ap.add_argument("--jump-scale", type=float, default=0.35)
    ap.add_argument("--dlc", default=None, help="npz with body_center_{x,y,likelihood}")
    ap.add_argument("--dlc-weight", type=float, default=0.0)
    ap.add_argument("--dlc-p", type=float, default=0.6)
    ap.add_argument("--dlc-radius", type=float, default=60.0)
    a = ap.parse_args()

    z = np.load(a.candidates, allow_pickle=True)
    frames = z["frame"]
    flat = z["cand"]            # object array: one list of dicts per frame
    cands = [list(c) for c in flat]

    dlc_xy = None
    if a.dlc and a.dlc_weight > 0:
        d = np.load(a.dlc)
        L = d["body_center_likelihood"].astype(float)
        dx = d["body_center_x"].astype(float).copy()
        dy = d["body_center_y"].astype(float).copy()
        dx[L < a.dlc_p] = np.nan
        dy[L < a.dlc_p] = np.nan
        idx = np.clip(frames, 0, len(dx) - 1)
        dlc_xy = np.column_stack([dx[idx], dy[idx]])
        print(f"DLC prior: {np.isfinite(dlc_xy[:, 0]).mean():.4f} of frames above p={a.dlc_p}")

    xy = viterbi_path(frames, cands, max_step=a.max_step,
                      accept_score=a.accept_score, miss_cost=a.miss_cost,
                      jump_scale=a.jump_scale, dlc_xy=dlc_xy,
                      dlc_weight=a.dlc_weight, dlc_radius=a.dlc_radius)
    out = pd.DataFrame(dict(frame=frames, x=xy[:, 0], y=xy[:, 1]))
    out["status"] = np.where(np.isfinite(xy[:, 0]), "ok", "miss")
    out.to_csv(a.out, index=False)
    print(f"{len(out)} frames, {np.isfinite(xy[:, 0]).mean():.4f} tracked -> {a.out}")


if __name__ == "__main__":
    main()
