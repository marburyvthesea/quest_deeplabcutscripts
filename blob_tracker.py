#!/usr/bin/env python
"""
Track a dark animal on a saturated floor, with the search mask taken from the
video's own background rather than from hand-drawn ROIs.

Why a derived mask: in these T-maze recordings the floor is blown out (median
253/255) while the maze frame contains open voids with cable tangles beneath.
Hand-drawn ROIs cannot separate those voids from the running surface, and the
tangle is the most animal-shaped dark object in the image -- it is what defeats
SuperAnimal here. Thresholding the background at near-saturation isolates the
running surface exactly, and on that surface the animal is the only thing that
darkens it.

Candidates are scored on how much darker than background they are, how well
they fill their bounding box, and how elongated they are, so that cable
segments crossing the floor lose to the animal. A constant-velocity gate then
rejects candidates that would require an implausible jump.

  # build the mask and check it before tracking anything
  python blob_tracker.py mask --video C.avi --geom maze_geometry_C.json \
         --out C_mask.png

  # tune on a window, with an overlay to watch
  python blob_tracker.py track --video C.avi --geom maze_geometry_C.json \
         --start 5100 --n 500 --overlay C_qc_5100.mp4 --out C_win5100.csv

  # full session
  python blob_tracker.py track --video C.avi --geom maze_geometry_C.json \
         --out C_blobtrack.csv --fig C_blobtrack.png
"""
import argparse
import json
import sys

import cv2
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- background

def background(cap, n_frames, stride, verbose=True):
    """Median of frames sampled every `stride`, as float32 grey."""
    samp = []
    for f in range(0, n_frames, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if ok:
            samp.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if not samp:
        raise SystemExit("could not read any frames for the background model")
    if verbose:
        print(f"background from {len(samp)} sampled frames", flush=True)
    return np.median(np.stack(samp), 0).astype(np.float32)


def invert_polarity(a):
    """Flip grey polarity so a BRIGHT animal becomes a dark one.

    Every gate downstream assumes the 2026 rig: a blown-out floor and an animal
    much darker than it. `surface_mask` keeps `bg >= sat_thr` and `candidates`
    keeps `grey < dark_thr`, so on a session where the animal is the brighter
    object neither gate can ever fire -- blob_calibrate.py reports this as "the
    animal is BRIGHTER than its surround here" and refuses to recommend
    thresholds, because no threshold exists.

    Subtracting from 255 is all that is needed, provided it is applied to the
    background and the frame ALIKE: `depth` is `bg - grey` over the blob, which
    is invariant under inverting both, so the contrast gate keeps its meaning
    and its units. Inverting only one would silently negate it.

    The cached *_bg.npy is written in the video's OWN polarity and inverted on
    load, so one cache serves both modes and a cache cannot carry a hidden
    polarity that disagrees with the flag it is reused under.
    """
    return 255.0 - np.asarray(a, np.float32)


def surface_mask(bg, geom, sat_thr=245, erode=0, close=5):
    """Runnable surface = near-saturated background inside the maze rectangle.

    `sat_thr` is an ABSOLUTE brightness gate, which assumes the 2026 rig's
    blown-out floor. On 388 the delay-box floor sits at 61 against a corridor
    at 82 and islands at 28-35, so the default 245 excludes the box entirely --
    not because the animal is invisible there (it is 38 grey levels darker than
    its own floor) but because the floor is not bright in absolute terms. For
    such a session pass a threshold between the islands and the dimmest floor,
    and use `depth_thr` in `candidates` so the darkness gate is relative too.
    """
    H, W = bg.shape
    m = (bg >= sat_thr).astype(np.uint8)
    b = geom["maze_outer"]
    keep = np.zeros_like(m)
    keep[max(0, b["y"]):b["y"] + b["h"], max(0, b["x"]):b["x"] + b["w"]] = 1
    m *= keep
    # the voids are mostly dark and drop out on their own, but equipment visible
    # through them can be saturated, so the hand-measured islands are subtracted
    # explicitly -- the one piece of information the video cannot supply
    for b in geom.get("exclude_islands", []):
        m[max(0, b["y"]):b["y"] + b["h"], max(0, b["x"]):b["x"] + b["w"]] = 0
    if close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    if erode > 0:
        m = cv2.erode(m, np.ones((erode, erode), np.uint8))
    for b in geom.get("exclude_islands", []):  # again, so closing cannot bridge in
        m[max(0, b["y"]):b["y"] + b["h"], max(0, b["x"]):b["x"] + b["w"]] = 0
    return m


def search_region(shape, geom):
    """Pixels eligible for the surface mask before intensity thresholding."""
    H, W = shape
    keep = np.zeros((H, W), dtype=np.uint8)
    b = geom["maze_outer"]
    keep[max(0, b["y"]):b["y"] + b["h"],
         max(0, b["x"]):b["x"] + b["w"]] = 1
    for b in geom.get("exclude_islands", []):
        keep[max(0, b["y"]):b["y"] + b["h"],
             max(0, b["x"]):b["x"] + b["w"]] = 0
    return keep


# ---------------------------------------------------------------- candidates

def candidates(grey, bg, mask, dark_thr, amin, amax, min_depth=40, open_k=3,
               close_k=7, depth_thr=None, min_extent=None, max_elong=None):
    """Dark connected components on the surface, with shape/darkness features.

    Two ways to find the dark pixels:

    * `dark_thr` (default) -- ABSOLUTE: keep `grey < dark_thr`. Correct when
      every runnable surface has the same brightness.
    * `depth_thr` -- RELATIVE: keep pixels at least that many grey levels
      darker than their OWN background. Scale-free, so one value covers a
      bright corridor and a dim delay box together.

    The relative form is what `min_depth` already applies per component, but
    that test runs after the absolute gate has formed the component -- an
    animal on a floor dimmer than `dark_thr` never forms one, so the component
    whose depth would have passed is never offered. Setting `depth_thr` moves
    the same test to the pixel level, where it can still create components.

    Measured on 388 frames 216-221 (animal in the box) against 1035-1041 (box
    empty): depth_thr=25 gives 932-1406 px with the animal and 0 px without,
    in every frame of both, and tracks the stem descent with the same value.
    """
    if depth_thr is not None:
        d = ((bg.astype(np.int16) - grey.astype(np.int16)) >= depth_thr).astype(np.uint8) * mask
    else:
        d = ((grey < dark_thr).astype(np.uint8)) * mask
    if open_k:
        d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    if close_k:
        d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    nl, lab, st, cen = cv2.connectedComponentsWithStats(d, 8)
    out = []
    for i in range(1, nl):
        a = int(st[i, cv2.CC_STAT_AREA])
        if not (amin <= a <= amax):
            continue
        x, y = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        sel = lab[y:y + h, x:x + w] == i
        depth = float((bg[y:y + h, x:x + w][sel] - grey[y:y + h, x:x + w][sel]).mean())
        if depth < min_depth:
            # dark in the background model too, so it is furniture, not the animal
            continue
        extent = a / float(w * h)
        ys, xs = np.nonzero(sel)
        if ys.size >= 5:
            c = np.cov(np.vstack([xs, ys]))
            ev = np.sort(np.linalg.eigvalsh(c))[::-1]
            elong = float(np.sqrt(max(ev[0], 1e-6) / max(ev[1], 1e-6)))
        else:
            elong = 1.0
        # dark and compact wins; long thin things (cables) are penalised
        score = depth * extent / (1.0 + max(0.0, elong - 3.0))
        # Hard gates, off by default. The score above only DOWN-WEIGHTS a thin
        # object; when the animal is absent from the mask the best cable
        # fragment still wins, because it is the best of what is there. On 388
        # that put 11% of frames on apparatus. A gate removes such a candidate
        # from the running rather than ranking it, so the frame becomes an
        # honest miss instead of a confident wrong answer.
        if min_extent is not None and extent < min_extent:
            continue
        if max_elong is not None and elong > max_elong:
            continue
        out.append(dict(x=float(cen[i][0]), y=float(cen[i][1]), area=a, depth=depth,
                        extent=extent, elong=elong, score=score, label=i))
    return out, d, lab


def pick(cands, prev, max_step, gap, jump_penalty=0.5):
    """Best candidate given the previous accepted position (constant-velocity gate)."""
    if not cands:
        return None
    if prev is None:
        return max(cands, key=lambda c: c["score"])
    allow = max_step * max(1, gap + 1)
    viable = []
    for c in cands:
        dist = float(np.hypot(c["x"] - prev[0], c["y"] - prev[1]))
        if dist <= allow:
            viable.append((c["score"] * (1.0 - jump_penalty * dist / max(allow, 1e-6)), dist, c))
    if not viable:
        return None
    s, dist, c = max(viable, key=lambda t: t[0])
    c = dict(c)
    c["dist"] = dist
    return c


# ---------------------------------------------------------------- commands

def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    return cap, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def cmd_mask(a):
    g = json.load(open(a.geom))
    cap, N = open_video(a.video)
    bg_raw = background(cap, N, a.bg_stride)
    bg = invert_polarity(bg_raw) if a.invert else bg_raw
    if a.invert:
        print("polarity INVERTED: tracking a bright animal on a dark surround")
    m = surface_mask(bg, g, a.sat_thr, a.erode)
    eligible = search_region(bg.shape, g)
    eligible_values = bg[eligible > 0]
    coverage = m.sum() / max(eligible.sum(), 1)
    print(f"frame {bg.shape[1]}x{bg.shape[0]}, {N} frames")
    print(f"surface mask: {int(m.sum())} px "
          f"({100*m.sum()/(bg.shape[0]*bg.shape[1]):.1f}% of frame, "
          f"{100*coverage:.1f}% of eligible maze region)")
    if eligible_values.size:
        pct = np.percentile(eligible_values, [10, 25, 50, 75, 90, 95, 99])
        print("eligible-region background percentiles "
              "(p10,p25,p50,p75,p90,p95,p99): "
              + ", ".join(f"{x:.0f}" for x in pct))
    surface_values = bg[m > 0]
    if surface_values.size:
        print(f"background on surface: median {np.median(surface_values):.0f}, "
              f"{100*(surface_values>=250).mean():.0f}% at >=250")
    else:
        print("background on surface: empty")
    if coverage < 0.05:
        print("WARNING: surface mask covers under 5% of the eligible maze region. "
              "Lower --sat-thr and inspect the mask PNG before tracking.")
    vis = cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    vis[m > 0] = (0.55 * vis[m > 0] + np.array([0, 90, 0])).astype(np.uint8)
    for b in g.get("exclude_islands", []) + [g["maze_outer"]]:
        cv2.rectangle(vis, (b["x"], b["y"]), (b["x"]+b["w"], b["y"]+b["h"]), (0, 0, 255), 1)
    cv2.imwrite(a.out, vis)
    # saved in the video's own polarity -- see invert_polarity
    np.save(a.out.replace(".png", "_bg.npy"), bg_raw)
    print(f"wrote {a.out} and {a.out.replace('.png', '_bg.npy')}")


def cmd_track(a):
    g = json.load(open(a.geom))
    cap, N = open_video(a.video)
    n = N if a.n is None else min(a.n, N - a.start)
    bg_raw = (np.load(a.bg) if a.bg else background(cap, N, a.bg_stride))
    bg = invert_polarity(bg_raw) if a.invert else bg_raw
    if a.invert:
        print("polarity INVERTED: tracking a bright animal on a dark surround", flush=True)
    m = surface_mask(bg, g, a.sat_thr, a.erode)
    print(f"tracking frames {a.start}-{a.start+n} of {N}; surface {int(m.sum())} px", flush=True)

    writer = None
    if a.overlay:
        writer = cv2.VideoWriter(a.overlay, cv2.VideoWriter_fourcc(*"mp4v"),
                                 a.fps, (bg.shape[1], bg.shape[0]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    # With --dump-candidates every frame's full candidate list is kept, so a
    # global pass (viterbi_track.py) can choose a path through them instead of
    # extending one greedily. pick()'s own output is still written, so the two
    # are directly comparable on the same candidates.
    dump = [] if a.dump_candidates else None
    rows, prev, gap, trail = [], None, 0, []
    for k in range(n):
        ok, im = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if a.invert:
            grey = invert_polarity(grey)
        cands, dmask, lab = candidates(grey, bg, m, a.dark_thr, a.area[0], a.area[1],
                                       a.min_depth, depth_thr=a.depth_thr,
                                       min_extent=a.min_extent, max_elong=a.max_elong)
        if dump is not None:
            dump.append([{k: cd[k] for k in ("x", "y", "score", "area", "depth")}
                         for cd in cands])
        c = pick(cands, prev, a.max_step, gap, a.jump_penalty)
        if c is None:
            rows.append((a.start + k, np.nan, np.nan, 0, np.nan, np.nan, np.nan, np.nan,
                         len(cands), "miss"))
            gap += 1
        else:
            rows.append((a.start + k, c["x"], c["y"], c["area"], c["depth"], c["extent"],
                         c["elong"], c["score"], len(cands), "ok"))
            prev, gap = (c["x"], c["y"]), 0
            trail.append((int(c["x"]), int(c["y"])))
        if writer is not None:
            vis = im.copy()
            vis[(dmask > 0)] = (0.4 * vis[(dmask > 0)] + np.array([0, 0, 120])).astype(np.uint8)
            if c is not None:
                cv2.circle(vis, (int(c["x"]), int(c["y"])), 6, (0, 255, 255), 2)
                if c["label"]:
                    cnt, _ = cv2.findContours((lab == c["label"]).astype(np.uint8),
                                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, cnt, -1, (0, 255, 0), 1)
            for p, q in zip(trail[-120:-1], trail[-119:]):
                cv2.line(vis, p, q, (255, 200, 0), 1)
            cv2.putText(vis, f"{a.start+k}  cands={len(cands)}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            writer.write(vis)
        if a.report_every and (k + 1) % a.report_every == 0:
            print(f"  {k+1}/{n}", flush=True)
    if writer is not None:
        writer.release()
        print(f"wrote {a.overlay}")

    if dump is not None:
        arr = np.empty(len(dump), dtype=object)
        for i, v in enumerate(dump):
            arr[i] = v
        np.savez_compressed(a.dump_candidates,
                            frame=np.arange(a.start, a.start + len(dump)), cand=arr)
        print(f"candidates for {len(dump)} frames -> {a.dump_candidates}", flush=True)

    T = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "depth", "extent",
                                    "elong", "score", "n_cand", "status"])
    # fill short gaps, flag them, then derive speed from lightly smoothed position
    xs, ys = T.x.to_numpy(copy=True), T.y.to_numpy(copy=True)
    isnan = ~np.isfinite(xs)
    T["interp"] = False
    if a.max_gap > 0 and isnan.any():
        e = np.flatnonzero(np.diff(np.concatenate(([0], isnan.view(np.int8), [0]))))
        for s0, s1 in zip(e[::2], e[1::2]):
            if s1 - s0 <= a.max_gap and s0 > 0 and s1 < len(T):
                for arr in (xs, ys):
                    arr[s0:s1] = np.interp(np.arange(s0, s1), [s0 - 1, s1],
                                           [arr[s0 - 1], arr[s1]])
                T.loc[s0:s1 - 1, "interp"] = True
        T["x"], T["y"] = xs, ys
    sm = T[["x", "y"]].rolling(a.smooth, center=True, min_periods=1).median()
    T["speed_px"] = np.hypot(sm.x.diff(), sm.y.diff())
    T.to_csv(a.out, index=False)

    det = np.isfinite(T.x).mean()
    print(f"\ndetected {100*det:.1f}% of frames "
          f"({int(T.interp.sum())} filled by interpolation)")
    print(f"candidates per frame: median {T.n_cand.median():.0f}, max {T.n_cand.max()}")
    print(f"area median {T.area[T.area>0].median():.0f} px; "
          f"depth median {T.depth.median():.0f} grey levels; "
          f"extent median {T.extent.median():.2f}")
    sp = T.speed_px.to_numpy()
    sp = sp[np.isfinite(sp)]
    if sp.size:
        print(f"speed px/frame: median {np.median(sp):.2f}, 95th {np.percentile(sp,95):.1f}, "
              f"max {sp.max():.1f}; path {np.nansum(sp):.0f} px")
    print(f"wrote {a.out}")

    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        ok = np.isfinite(T.x)
        b = g["maze_outer"]
        if ok.any():
            hb = ax[0].hexbin(
                T.x[ok], T.y[ok], gridsize=60, bins="log", cmap="magma",
                extent=(b["x"], b["x"] + b["w"], b["y"], b["y"] + b["h"]),
            )
            fig.colorbar(hb, ax=ax[0], label="frames")
        else:
            ax[0].set_xlim(b["x"], b["x"] + b["w"])
            ax[0].set_ylim(b["y"], b["y"] + b["h"])
            ax[0].text(0.5, 0.5, "No detections", transform=ax[0].transAxes,
                       ha="center", va="center", color="#b22222", weight="bold")
        for b in g.get("exclude_islands", []):
            ax[0].add_patch(plt.Rectangle((b["x"], b["y"]), b["w"], b["h"], fill=False,
                                          ec="#4dd0e1", lw=1.2))
        ax[0].invert_yaxis(); ax[0].set_aspect("equal")
        ax[0].set_xlabel("x (px)"); ax[0].set_ylabel("y (px)")
        ax[0].set_title("occupancy", loc="left")
        rm = T.speed_px.rolling(int(a.fps), center=True, min_periods=5).median()
        ax[1].plot(T.frame / a.fps / 60.0, rm, lw=0.5, color="#4c72b0")
        ax[1].set_xlabel("time (min)"); ax[1].set_ylabel("speed (px/frame, 1 s median)")
        ax[1].set_title("locomotion over the session", loc="left")
        fig.tight_layout(); fig.savefig(a.fig, dpi=200); plt.close(fig)
        print(f"wrote {a.fig}")


def cmd_post(a):
    """Flag stationary frames and identify recurring dwell sites (furniture)."""
    T = pd.read_csv(a.track)
    ok = np.isfinite(T.x)
    sd = (T[["x", "y"]].rolling(a.win, center=True, min_periods=a.win // 2).std()
          .max(axis=1).to_numpy())
    T["pos_sd"] = sd
    T["stationary"] = ok & (sd < a.sd_thr)
    # contiguous stationary episodes
    s = T.stationary.to_numpy().astype(np.int8)
    e = np.flatnonzero(np.diff(np.concatenate(([0], s, [0]))))
    eps = [(i, j) for i, j in zip(e[::2], e[1::2]) if j - i >= a.min_dwell]
    sites = []
    for i, j in eps:
        sites.append((float(T.x[i:j].median()), float(T.y[i:j].median()), i, j))
    # merge episodes whose medians sit within `link` px of each other
    merged = []
    for x, y, i, j in sites:
        for m in merged:
            if np.hypot(m["x"] - x, m["y"] - y) <= a.link:
                m["frames"] += j - i
                m["episodes"] += 1
                m["x"] = (m["x"] * (m["episodes"] - 1) + x) / m["episodes"]
                m["y"] = (m["y"] * (m["episodes"] - 1) + y) / m["episodes"]
                break
        else:
            merged.append(dict(x=x, y=y, frames=j - i, episodes=1))
    merged.sort(key=lambda m: -m["frames"])
    # A resting animal walked in: there is a continuous detected path from well
    # outside the site into it. A furniture lock is entered after losing the
    # animal, so the track teleports in across a run of missed frames.
    xa, ya = T.x.to_numpy(), T.y.to_numpy()
    miss = (T.status.to_numpy() == "miss")
    for m in merged:
        m["walked_in"] = 0
    for x, y, i, j in sites:
        site = min(merged, key=lambda m: np.hypot(m["x"] - x, m["y"] - y))
        far = np.flatnonzero((np.hypot(xa[:i] - x, ya[:i] - y) > a.approach_px) & ~miss[:i])
        if far.size:
            k = far[-1]
            if miss[k:i].sum() <= a.max_approach_gap:
                site["walked_in"] += 1
    T["furniture"] = False
    print(f"stationary frames: {int(T.stationary.sum())} of {int(ok.sum())} detected "
          f"({100*T.stationary.sum()/max(ok.sum(),1):.1f}%)")
    print(f"dwell episodes >= {a.min_dwell} frames: {len(eps)}; distinct sites: {len(merged)}")
    print("\n     x      y   episodes  walked-in   frames   seconds   verdict")
    for m in merged[:12]:
        furn = m["walked_in"] < a.min_walked_frac * m["episodes"]
        if furn:
            d = np.hypot(T.x - m["x"], T.y - m["y"])
            T.loc[T.stationary & (d <= a.link), "furniture"] = True
        print(f"  {m['x']:5.0f}  {m['y']:5.0f}   {m['episodes']:8d} {m['walked_in']:10d} "
              f"{m['frames']:8d} {m['frames']/a.fps:9.1f}   "
              f"{'furniture' if furn else 'animal at rest'}")
    print(f"\nframes marked furniture: {int(T.furniture.sum())} "
          f"({100*T.furniture.mean():.1f}% of session)")
    T["usable"] = ok & ~T.furniture
    print(f"usable detections: {int(T.usable.sum())} ({100*T.usable.mean():.1f}% of session)")
    T.to_csv(a.out, index=False)
    print(f"wrote {a.out}")


def runs_of(mask):
    """(start, stop) of each maximal True run; stop exclusive."""
    e = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    return list(zip(e[::2], e[1::2]))


def run_locations(T, runs):
    """Where each failure run happened, from the valid positions flanking it."""
    x, y = T.x.to_numpy(float), T.y.to_numpy(float)
    ok = np.isfinite(x)
    out = []
    for s0, s1 in runs:
        before = np.flatnonzero(ok[:s0])
        after = np.flatnonzero(ok[s1:])
        pts = []
        if before.size:
            pts.append((x[before[-1]], y[before[-1]]))
        if after.size:
            pts.append((x[s1 + after[0]], y[s1 + after[0]]))
        out.append((np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts]))
                   if pts else (np.nan, np.nan))
    return np.asarray(out, float).reshape(-1, 2)


def cmd_audit(a):
    """Split the tracker's own failures by cause. No video decode -- seconds.

    The two causes need opposite fixes, and the track CSV already separates
    them: a miss with n_cand == 0 means segmentation found nothing (background,
    threshold, mask or shape gates), while a miss with n_cand > 0 means
    candidates existed and pick()'s motion gate rejected all of them. The second
    is an association failure, and widening a detection threshold will not touch
    it.
    """
    T = pd.read_csv(a.track)
    n = len(T)
    miss = (T.status.to_numpy() == "miss") if "status" in T.columns \
        else ~np.isfinite(T.x.to_numpy(float))
    nc = T.n_cand.to_numpy(float) if "n_cand" in T.columns else np.zeros(n)
    interp = T.interp.to_numpy(bool) if "interp" in T.columns else np.zeros(n, bool)
    classes = {"segmentation (n_cand=0)": miss & (nc == 0),
               "association (n_cand>0)": miss & (nc > 0)}

    print(f"{n} frames, {int(miss.sum())} miss ({100 * miss.mean():.2f}%), "
          f"{int(interp.sum())} of them gap-filled")
    summary = []
    for name, m in classes.items():
        rr = runs_of(m)
        if not rr:
            print(f"  {name}: none")
            continue
        L = np.array([s1 - s0 for s0, s1 in rr])
        loc = run_locations(T, rr)
        print(f"  {name}: {int(m.sum())} frames ({100 * m.mean():.2f}%) in "
              f"{len(rr)} runs, median {int(np.median(L))} fr, longest {L.max()}")
        summary.append((name, L, loc))

    if (miss & (nc > 0)).sum() and "status" in T.columns:
        share = (miss & (nc > 0)).sum() / max(miss.sum(), 1)
        print(f"  -> {100 * share:.0f}% of misses had a candidate available; "
              f"that share is recoverable by better association alone")

    if a.fig and summary:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
        for name, L, loc in summary:
            axs[0].hist(L, bins=np.logspace(0, np.log10(max(L.max(), 2)), 30),
                        histtype="step", lw=1.6, label=name.split(" (")[0])
            axs[1].scatter(loc[:, 0], loc[:, 1], s=8, alpha=0.4,
                           label=name.split(" (")[0])
            order = np.argsort(L)[::-1]
            axs[2].plot(np.arange(1, len(L) + 1), np.cumsum(L[order]), lw=1.6,
                        label=name.split(" (")[0])
        axs[0].set(xscale="log", xlabel="run length (frames)", ylabel="runs",
                   title="failure duration")
        axs[0].legend(fontsize=7, frameon=False)
        axs[1].set(xlabel="x (px)", ylabel="y (px)", title="where failures happen")
        axs[1].invert_yaxis()
        axs[1].legend(fontsize=7, frameon=False)
        axs[2].set(xlabel="runs, longest first", ylabel="cumulative frames lost",
                   title="concentration")
        axs[2].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=150)
        print(f"wrote {a.fig}")

    if a.out:
        rows = []
        for name, m in classes.items():
            rr = runs_of(m)
            loc = run_locations(T, rr)
            for (s0, s1), (gx, gy) in zip(rr, loc):
                rows.append(dict(cause=name.split(" (")[0], start=int(s0),
                                 stop=int(s1), length=int(s1 - s0),
                                 gap_x=gx, gap_y=gy))
        pd.DataFrame(rows).sort_values(["cause", "start"]).to_csv(a.out, index=False)
        print(f"wrote {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--video", required=True)
        q.add_argument("--geom", required=True)
        q.add_argument("--sat-thr", type=float, default=245,
                       help="background >= this is the running surface")
        q.add_argument("--erode", type=int, default=0,
                       help="shrink the surface mask by this many px")
        q.add_argument("--bg-stride", type=int, default=900)
        q.add_argument("--invert", action="store_true",
                       help="the animal is BRIGHTER than the surface (2025 rig); "
                            "flips grey polarity so the dark-blob gates apply")

    m = sub.add_parser("mask", help="build and inspect the surface mask")
    common(m); m.add_argument("--out", default="mask.png"); m.set_defaults(func=cmd_mask)

    t = sub.add_parser("track", help="track the animal")
    common(t)
    t.add_argument("--bg", default=None, help="reuse a saved *_bg.npy")
    t.add_argument("--start", type=int, default=0)
    t.add_argument("--n", type=int, default=None)
    t.add_argument("--dark-thr", type=float, default=200)
    t.add_argument("--area", type=int, nargs=2, default=[200, 3000])
    t.add_argument("--min-depth", type=float, default=40,
                   help="reject blobs less than this many grey levels darker than background")
    t.add_argument("--dump-candidates", default=None,
                   help="write every frame's candidate list to this .npz, for "
                        "a global path search (viterbi_track.py)")
    t.add_argument("--min-extent", type=float, default=None,
                   help="reject a candidate filling less than this fraction of "
                        "its bounding box; a cable fragment is sparse, an "
                        "animal is compact")
    t.add_argument("--max-elong", type=float, default=None,
                   help="reject a candidate more elongated than this")
    t.add_argument("--depth-thr", type=float, default=None,
                   help="find dark pixels RELATIVE to their own background "
                        "(this many grey levels below it) instead of by the "
                        "absolute --dark-thr. Use on a session whose runnable "
                        "surface is not uniformly bright -- e.g. 388, whose "
                        "delay-box floor is 61 against a corridor at 82. "
                        "Pair with a --sat-thr low enough to admit that floor.")
    t.add_argument("--max-step", type=float, default=12.0, help="px per frame gate")
    t.add_argument("--jump-penalty", type=float, default=0.5)
    t.add_argument("--max-gap", type=int, default=15, help="frames of gap to interpolate")
    t.add_argument("--smooth", type=int, default=5)
    t.add_argument("--fps", type=float, default=30.0)
    t.add_argument("--overlay", default=None)
    t.add_argument("--out", required=True)
    t.add_argument("--fig", default=None)
    t.add_argument("--report-every", type=int, default=20000)
    t.set_defaults(func=cmd_track)

    q = sub.add_parser("post", help="flag stationary frames and recurring dwell sites")
    q.add_argument("--track", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--win", type=int, default=151, help="frames for the rolling sd")
    q.add_argument("--sd-thr", type=float, default=4.0, help="px sd below which a frame is stationary")
    q.add_argument("--min-dwell", type=int, default=150, help="frames for an episode to count")
    q.add_argument("--link", type=float, default=15.0, help="px within which episodes are one site")
    q.add_argument("--approach-px", type=float, default=40.0,
                   help="distance the track must come from for an approach to count")
    q.add_argument("--max-approach-gap", type=int, default=5,
                   help="missed frames allowed during the approach")
    q.add_argument("--min-walked-frac", type=float, default=0.5,
                   help="fraction of a site's episodes that must be walked into")
    q.add_argument("--fps", type=float, default=30.0)
    q.set_defaults(func=cmd_post)

    d = sub.add_parser("audit", help="split tracker failures by cause")
    d.add_argument("--track", required=True)
    d.add_argument("--out", default=None, help="per-run table")
    d.add_argument("--fig", default=None)
    d.set_defaults(func=cmd_audit)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
