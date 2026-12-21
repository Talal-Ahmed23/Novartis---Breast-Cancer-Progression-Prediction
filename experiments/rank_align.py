"""Does within-stratum rank alignment survive the registry->trial shift better?"""
import sys, time as _t
import numpy as np, pandas as pd
from scipy.stats import rankdata

from nbc import features as F
from nbc.data import load
from nbc.cv import make_folds
from nbc.metric import cindex
from nbc.models import RidgeCox, XGBCox, RankBlend
from nbc.shift import make_transform
from nbc.pipeline import registry_blend


def rank_align(frame: pd.DataFrame) -> pd.DataFrame:
    """Each column -> its percentile within THIS frame. NaN stays NaN."""
    out = {}
    n = len(frame)
    for c in frame.columns:
        v = frame[c].to_numpy(dtype=float)
        ok = np.isfinite(v)
        r = np.full(n, np.nan)
        m = int(ok.sum())
        if m > 1:
            r[ok] = (rankdata(v[ok]) - 1.0) / (m - 1.0)
        elif m == 1:
            r[ok] = 0.5
        out[c] = r
    return pd.DataFrame(out, index=frame.index, columns=frame.columns)


def main():
    train = load("train")
    built = F.build(train, F.DEFAULT_GROUPS)
    keep = F.screen_columns(built)
    X = built[keep]
    time = train.base["PROGRESSDAY"].to_numpy(float)
    event = train.base["PROGRESS"].to_numpy(int)
    print(f"{X.shape[0]} patients, {X.shape[1]} features", flush=True)

    makers = {
        "ridge": lambda: RidgeCox(alpha=0.3),
        "blend": registry_blend,
    }
    shifts = ["plain", "trial_like", "hard"]

    folds = list(make_folds(time, event, n_splits=5, n_repeats=3, seed=42))
    rows = []
    per_fold = {}

    for mname, maker in makers.items():
        for sname in shifts:
            tf = make_transform(sname) if sname != "plain" else None
            for mode in ("raw", "rank"):
                scores = []
                t0 = _t.time()
                for rep, fold, tr, va in folds:
                    Xtr, Xva = X.iloc[tr], X.iloc[va]
                    if tf is not None:
                        Xva = tf(Xva, va)
                    if mode == "rank":
                        Xtr, Xva = rank_align(Xtr), rank_align(Xva)
                    model = maker().fit(Xtr, time[tr], event[tr])
                    scores.append(cindex(time[va], event[va], model.predict(Xva)))
                scores = np.array(scores)
                per_fold[(mname, sname, mode)] = scores
                rows.append(dict(model=mname, shift=sname, mode=mode,
                                 c=scores.mean(), se=scores.std(ddof=1)/np.sqrt(len(scores)),
                                 secs=round(_t.time()-t0, 1)))
                print(rows[-1], flush=True)

    tab = pd.DataFrame(rows)
    print("\n=== paired rank - raw (same folds) ===")
    for mname in makers:
        for sname in shifts:
            d = per_fold[(mname, sname, "rank")] - per_fold[(mname, sname, "raw")]
            print(f"{mname:6s} {sname:11s} delta {d.mean():+.4f}  "
                  f"se {d.std(ddof=1)/np.sqrt(len(d)):.4f}  "
                  f"t {d.mean()/(d.std(ddof=1)/np.sqrt(len(d))):+.2f}  "
                  f"won {int((d>0).sum())}/{len(d)}")
    tab.to_csv("/tmp/claude-0/s/903962161884/scratchpad/nbc/rank_align.csv", index=False)


if __name__ == "__main__":
    main()
