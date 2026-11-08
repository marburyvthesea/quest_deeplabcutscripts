#!/usr/bin/env python
"""
Reduce DeepLabCut prediction h5 files to (a) a per-video/per-iteration metric
table and (b) a compact body_center track, so the large files stay on the
cluster and only a few MB travel back.

Discovery
---------
Scans a directory tree for DLC h5 files, groups them by (video, scorer), and
assigns each scorer an ITERATION LABEL from the directory it sits in rather
than from the scorer string, because the scorer string encodes snapshot names,
not project iteration. Pass --iter-dir LABEL=PATH once per iteration.

Within one (video, iteration) it prefers a `_corrected` file over the raw one,
because the raw files from this project carry the SuperAnimal double-conversion
bug (leading head channels written in place of the converted project channels).
It records which variant it used so the choice is visible downstream, and warns
if an iteration has no corrected file at all.

Metrics (per bodypart, per video, per iteration)
------------------------------------------------
All are label-free, so they do not favour the model that trained on more
labels:

  coverage        fraction of frames with a detection at all
  frac_above_p    fraction of frames with likelihood >= pcutoff
  median_p        median likelihood over detected frames
  p25_p           25th percentile likelihood over detected frames
  med_step        median inter-frame displacement (px) over consecutive
                  frames where both are above pcutoff
  p999_step       99.9th percentile of that displacement
  frac_jump       fraction of those steps exceeding --jump-px, i.e. physically
                  implausible teleports, which is the signature of the model
                  latching onto a distractor rather than the animal
  longest_gap     longest run of consecutive undetected frames, in frames.
                  This matters more than coverage for the alignment work: a
                  single 30 s hole destroys a delay episode, whereas the same
                  number of scattered dropouts does not.

Agreement between two iterations is reported separately, as the median
Euclidean distance between their predictions on frames where BOTH are above
pcutoff. Large agreement distance with similar coverage means the two models
disagree about where the animal is, which is worth looking at directly.

Outputs
-------
  out/track_metrics.csv     long table, one row per video x iteration x part
  out/track_agreement.csv   one row per video x part
  out/track_inventory.csv   which file was used for each video x iteration
  out/bc_<video>.npz        body_center per iteration, int16 x/y + uint8 p*200
                            (p stored as round(p*200) so 0 means "no detection"
                            and the quantisation step is 0.005)
"""
import argparse
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

PARTS = ["nose", "ear_left", "ear_right", "body_center", "tail_base"]


def load_track(path):
    """Return a DataFrame indexed by frame with (bodypart, coord) columns."""
    df = pd.read_hdf(path)
    if isinstance(df.columns, pd.MultiIndex):
        for name in list(df.columns.names):
            if name not in ("bodyparts", "coords"):
                df.columns = df.columns.droplevel(name)
    return df


def part_arrays(df, part):
    """(x, y, p) float arrays for one bodypart; NaN where absent."""
    try:
        x = df[(part, "x")].to_numpy(dtype=float)
        y = df[(part, "y")].to_numpy(dtype=float)
        p = df[(part, "likelihood")].to_numpy(dtype=float)
    except KeyError:
        return None
    # DLC writes NaN coords for a missed detection; normalise to p = 0 so a
    # single test (p > 0) means "detected".
    miss = ~np.isfinite(x) | ~np.isfinite(y) | ~np.isfinite(p)
    p = np.where(miss, 0.0, p)
    x = np.where(miss, np.nan, x)
    y = np.where(miss, np.nan, y)
    return x, y, p


def longest_false_run(mask):
    """Longest run of False in a boolean array."""
    if mask.all():
        return 0
    idx = np.flatnonzero(np.diff(np.concatenate(([True], mask, [True]))))
    # idx pairs off as (start_of_false_run, end_of_false_run)
    return int(np.max(idx[1::2] - idx[0::2])) if idx.size else 0


def metrics_for(x, y, p, pcut, jump_px):
    det = p > 0
    good = p >= pcut
    n = len(p)
    row = {
        "n_frames": n,
        "coverage": float(det.mean()),
        "frac_above_p": float(good.mean()),
        "median_p": float(np.median(p[det])) if det.any() else np.nan,
        "p25_p": float(np.percentile(p[det], 25)) if det.any() else np.nan,
        "longest_gap": longest_false_run(det),
        "longest_gap_above_p": longest_false_run(good),
    }
    pair = good[:-1] & good[1:]
    if pair.sum() > 10:
        step = np.hypot(np.diff(x), np.diff(y))[pair]
        row["med_step"] = float(np.median(step))
        row["p999_step"] = float(np.percentile(step, 99.9))
        row["frac_jump"] = float((step > jump_px).mean())
        row["n_step"] = int(pair.sum())
    else:
        row.update(med_step=np.nan, p999_step=np.nan, frac_jump=np.nan, n_step=0)
    return row


def discover(iter_dirs, suffix_pref=("_corrected", "")):
    """
    iter_dirs: list of (label, path).
    Returns {(video, label): (chosen_path, variant, n_candidates)}.
    Video name is the h5 basename up to the first 'DLC' token, which is how
    DeepLabCut composes <video><scorer>.h5.
    """
    found = {}
    for label, root in iter_dirs:
        if not os.path.isdir(root):
            print(f"  [warn] iteration '{label}': not a directory: {root}")
            continue
        by_video = defaultdict(list)
        for name in sorted(os.listdir(root)):
            if not name.endswith(".h5"):
                continue
            m = re.match(r"^(.*?)DLC[_A-Za-z0-9]*", name)
            if not m or not m.group(1):
                continue
            by_video[m.group(1)].append(os.path.join(root, name))
        for video, paths in by_video.items():
            chosen = None
            variant = None
            for suf in suffix_pref:
                hits = [q for q in paths
                        if (suf and q.endswith(suf + ".h5"))
                        or (not suf and not q.endswith("_corrected.h5"))]
                if hits:
                    chosen = sorted(hits)[0]
                    variant = suf or "raw"
                    break
            if chosen is None:
                continue
            found[(video, label)] = (chosen, variant, len(paths))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter-dir", action="append", required=True,
                    metavar="LABEL=PATH",
                    help="repeat once per iteration, e.g. iter1=/path/to/dir")
    ap.add_argument("--out", default="out")
    ap.add_argument("--pcutoff", type=float, default=0.6)
    ap.add_argument("--jump-px", type=float, default=25.0,
                    help="inter-frame displacement treated as implausible")
    ap.add_argument("--videos", nargs="*", default=None,
                    help="restrict to these video names")
    a = ap.parse_args()

    iter_dirs = []
    for spec in a.iter_dir:
        if "=" not in spec:
            sys.exit(f"--iter-dir needs LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        iter_dirs.append((label, path))

    os.makedirs(a.out, exist_ok=True)
    print("=== discovery")
    found = discover(iter_dirs, )
    if not found:
        sys.exit("no DLC h5 files found under any --iter-dir")

    videos = sorted({v for v, _ in found})
    if a.videos:
        videos = [v for v in videos if v in a.videos]
    labels = [lab for lab, _ in iter_dirs]

    inv = []
    for v in videos:
        for lab in labels:
            if (v, lab) in found:
                path, variant, ncand = found[(v, lab)]
                inv.append(dict(video=v, iteration=lab, variant=variant,
                                n_candidates=ncand, path=path))
                print(f"  {v:18s} {lab:8s} {variant:10s} {os.path.basename(path)}")
            else:
                print(f"  {v:18s} {lab:8s} MISSING")
    pd.DataFrame(inv).to_csv(os.path.join(a.out, "track_inventory.csv"), index=False)

    raw_only = [r for r in inv if r["variant"] == "raw"]
    if raw_only:
        print(f"\n  [warn] {len(raw_only)} file(s) have no _corrected variant and "
              f"will carry the SuperAnimal channel bug:")
        for r in raw_only:
            print(f"         {r['video']} / {r['iteration']}")

    rows, agree = [], []
    for v in videos:
        cache = {}
        for lab in labels:
            if (v, lab) not in found:
                continue
            path, variant, _ = found[(v, lab)]
            df = load_track(path)
            have = [p for p in PARTS if (p, "x") in df.columns]
            if not have:
                print(f"  [warn] {v}/{lab}: none of the expected bodyparts present; "
                      f"columns are {sorted({c[0] for c in df.columns})}")
                continue
            cache[lab] = {}
            for part in have:
                arr = part_arrays(df, part)
                if arr is None:
                    continue
                cache[lab][part] = arr
                rows.append(dict(video=v, iteration=lab, variant=variant,
                                 bodypart=part,
                                 **metrics_for(*arr, a.pcutoff, a.jump_px)))
            del df

        # agreement between the first two labels that both loaded
        loaded = [lab for lab in labels if lab in cache]
        if len(loaded) >= 2:
            la, lb = loaded[0], loaded[1]
            for part in PARTS:
                if part not in cache[la] or part not in cache[lb]:
                    continue
                xa, ya, pa = cache[la][part]
                xb, yb, pb = cache[lb][part]
                n = min(len(pa), len(pb))
                if n == 0:
                    continue
                both = (pa[:n] >= a.pcutoff) & (pb[:n] >= a.pcutoff)
                d = np.hypot(xa[:n] - xb[:n], ya[:n] - yb[:n])[both]
                agree.append(dict(
                    video=v, part=part, iter_a=la, iter_b=lb,
                    n_frames_a=len(pa), n_frames_b=len(pb),
                    n_both=int(both.sum()),
                    frac_both=float(both.mean()),
                    med_dist=float(np.median(d)) if d.size else np.nan,
                    p90_dist=float(np.percentile(d, 90)) if d.size else np.nan,
                    frac_dist_gt10=float((d > 10).mean()) if d.size else np.nan,
                ))

        # compact body_center export
        if any("body_center" in cache.get(lab, {}) for lab in loaded):
            payload = {}
            for lab in loaded:
                if "body_center" not in cache[lab]:
                    continue
                x, y, p = cache[lab]["body_center"]
                payload[f"{lab}_x"] = np.nan_to_num(x, nan=-1).astype(np.int16)
                payload[f"{lab}_y"] = np.nan_to_num(y, nan=-1).astype(np.int16)
                payload[f"{lab}_p"] = np.round(p * 200).astype(np.uint8)
            np.savez_compressed(os.path.join(a.out, f"bc_{v}.npz"), **payload)
        del cache

    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(a.out, "track_metrics.csv"), index=False)
    ag = pd.DataFrame(agree)
    ag.to_csv(os.path.join(a.out, "track_agreement.csv"), index=False)

    print(f"\n=== wrote {len(met)} metric rows, {len(ag)} agreement rows to {a.out}/")
    if not met.empty:
        piv = met.pivot_table(index="video", columns="iteration",
                              values="frac_above_p", aggfunc="mean")
        print("\nmean frac_above_p (all bodyparts):")
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
