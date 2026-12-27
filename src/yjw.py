"""Youth Jobs Warning: which European countries face a jump in youth unemployment?

    python src/yjw.py fetch     download the current Eurostat tables
    python src/yjw.py build     compute the forecasts, the back-test and the website data
"""
import csv, datetime as dt, gzip, json, sys, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, SITE = ROOT / "data", ROOT / "docs"
API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
QUERIES = {"youth": "une_rt_m?s_adj=NSA&sex=T&unit=PC_ACT&age=Y_LT25&lang=en",
           "adult": "une_rt_m?s_adj=NSA&sex=T&unit=PC_ACT&age=Y25-74&lang=en",
           "fear": "ei_bsco_m?s_adj=NSA&indic=BS-UE-NY&lang=en",
           "business": "ei_bssi_m_r2?s_adj=NSA&indic=BS-ICI-BAL&lang=en"}
SKIP = {"EA", "EA19", "EA20", "EA21", "EU", "EU27_2020", "EU28", "UK"}
START = 1983 * 12 + 1                                     # month number = year*12 + month
TEST0 = 2006 * 12 + 1
NAMES = ["youth_rate", "youth_change", "adult_change", "fear_level", "fear_change", "business_level", "business_change", "share_rising"]
SIMPLE, FULL = [0, 1], list(range(8))


def mnum(y, m): return y * 12 + m
def label(n): return f"{(n - 1) // 12}-{(n - 1) % 12 + 1:02d}"
def parse(s): return int(s[:4]) * 12 + int(s[5:7])


def fetch():
    rows, names, updated = [], {}, {}
    for key, q in QUERIES.items():
        with urllib.request.urlopen(API + q, timeout=180) as r: d = json.load(r)
        ids, size = d["id"], d["size"]
        if any(n != 1 for i, n in zip(ids, size) if i not in ("geo", "time")) or len(d["value"]) < 3000:
            raise SystemExit(f"Unexpected answer from Eurostat for {key}")
        geo, tim = (list(d["dimension"][k]["category"]["index"]) for k in ("geo", "time"))
        names.update(d["dimension"]["geo"]["category"]["label"]); updated[key] = d["updated"][:10]
        for k, v in d["value"].items():
            g, t = divmod(int(k), len(tim)); rows.append([geo[g], tim[t], key, v])
    keep = {r[0] for r in rows if r[2] == "youth"} & {r[0] for r in rows if r[2] == "fear"} - SKIP
    rows = sorted(r for r in rows if r[0] in keep)
    with gzip.open(DATA / "eurostat.csv.gz", "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["geo", "month", "series", "value"]); w.writerows(rows)
    (DATA / "source.json").write_text(json.dumps({"read": str(dt.datetime.now(dt.timezone.utc).date()), "updated": updated,
                                                  "names": {g: names[g] for g in sorted(keep)}}, indent=1, ensure_ascii=False), encoding="utf-8")


def load():
    src = json.loads((DATA / "source.json").read_text(encoding="utf-8")); geo = list(src["names"])
    with gzip.open(DATA / "eurostat.csv.gz", "rt") as f: rows = list(csv.DictReader(f))
    end = max(parse(r["month"]) for r in rows)
    S = {k: np.full((len(geo), end - START + 1), np.nan) for k in QUERIES}; pos = {g: i for i, g in enumerate(geo)}
    for r in rows:
        if parse(r["month"]) >= START: S[r["series"]][pos[r["geo"]], parse(r["month"]) - START] = float(r["value"])
    return src, geo, S


def mean_last(x, n):
    """Average of the last n months, only where all n are present."""
    out = np.full_like(x, np.nan)
    out[:, n - 1:] = np.lib.stride_tricks.sliding_window_view(x, n, axis=1).mean(-1)
    return out


def ahead(x, k):                                            # value k months earlier
    out = np.full_like(x, np.nan); out[:, k:] = x[:, :-k]; return out


def zpast(raw, avg):
    out = np.full_like(raw, np.nan)
    for t in range(raw.shape[1]):
        h = raw[:, :t + 1]; n = (~np.isnan(h)).sum(1); ok = n >= 36
        if ok.any(): out[ok, t] = (avg[ok, t] - np.nanmean(h[ok], 1)) / np.nanstd(h[ok], 1)
    return out


def features(S):
    y6, a3, f3, s3 = mean_last(S["youth"], 6), mean_last(S["adult"], 3), mean_last(S["fear"], 3), mean_last(S["business"], 3)
    dy = y6 - ahead(y6, 12); k = (~np.isnan(dy)).sum(0)
    rising = np.where(k > 0, np.nansum(dy >= 1, 0) / np.maximum(k, 1), np.nan)
    return np.stack([y6, dy, a3 - ahead(a3, 12), zpast(S["fear"], f3), f3 - ahead(f3, 12), zpast(S["business"], s3),
                     s3 - ahead(s3, 12), np.broadcast_to(rising, y6.shape)], -1)


def change_ahead(S):
    y6 = mean_last(S["youth"], 6); out = np.full_like(y6, np.nan); out[:, :-12] = y6[:, 12:] - y6[:, :-12]
    return out, y6


def jump(S, points=2.0, relative=None):
    d, y6 = change_ahead(S); hit = d / y6 >= relative if relative else np.round(d, 9) >= points
    return np.where(np.isnan(d), np.nan, hit)


def fit(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]; b = np.zeros(Z.shape[1]); P = lam * np.eye(len(b)); P[0, 0] = 0
    for _ in range(100):
        p = 1 / (1 + np.exp(-Z @ b))
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + P, Z.T @ (y - p) - P @ b); b += step
        if np.abs(step).max() < 1e-9: break
    return mu, sd, b


def predict(m, X): return 1 / (1 + np.exp(-np.c_[np.ones(len(X)), (X - m[0]) / m[1]] @ m[2]))


def auc(y, p):
    o = np.argsort(p, kind="mergesort"); _, inv, cnt = np.unique(p[o], return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; n1 = y.sum()
    return float((r[y[o] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def avg_precision(y, p):
    o = np.argsort(-p, kind="mergesort"); yy, pp = y[o], p[o]; last = np.r_[np.diff(pp) != 0, True]
    tp = np.cumsum(yy)[last]; n = np.arange(1, len(yy) + 1)[last]
    return float((np.diff(np.r_[0, tp]) * tp / n).sum() / yy.sum())


def scores(y, p): return [auc(y, p), avg_precision(y, p), float(((p - y) ** 2).mean())]


def backtest(X, y, draws=1000, drop=None, keep=None):
    """Rows of the result: country, month, outcome, p(full), p(simple), p(base rate)."""
    ok = ~np.isnan(X).any(-1) & ~np.isnan(y)
    if keep is not None: ok &= keep[:, None]
    T = y.shape[1]; month = np.arange(T) + START; rows = []
    for t0 in range(TEST0, START + T, 12):
        tr, te = ok & (month <= t0 - 13), ok & (month >= t0) & (month < t0 + 12)
        if not te.any(): continue
        ci, ti = np.where(te); yt = y[tr]
        ps = [predict(fit(X[tr][:, F], yt), X[te][:, F]) for F in (FULL, SIMPLE)]
        rows.append(np.c_[ci, ti + START, y[te], ps[0], ps[1], np.full(len(ci), yt.mean())])
    R = np.concatenate(rows)
    if drop: R = R[~((R[:, 1] >= drop[0]) & (R[:, 1] <= drop[1]))]
    m = ("auc", "avg_precision", "brier"); Y = R[:, 2]
    out = {"n": len(R), "events": int(Y.sum()), "countries": len(set(R[:, 0])), "from": label(int(R[:, 1].min())), "to": label(int(R[:, 1].max()))}
    for k, name in ((3, "full"), (4, "simple"), (5, "base_rate")): out[name] = dict(zip(m, scores(Y, R[:, k])))
    rng = np.random.default_rng(20261226)
    for unit, key in (("years", (R[:, 1] - 1) // 12), ("countries", R[:, 0])):
        groups = [np.where(key == g)[0] for g in np.unique(key)]; dif = []
        while len(dif) < draws:
            s = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            if 0 < Y[s].sum() < len(s): dif.append(np.subtract(scores(Y[s], R[s, 3]), scores(Y[s], R[s, 4])))
        if draws:
            q = np.percentile(dif, [2.5, 97.5], axis=0); out[f"gain_95ci_{unit}"] = {k: [float(q[0, i]), float(q[1, i])] for i, k in enumerate(m)}
    return out, R


def level(p): return "High" if p >= .5 else "Elevated" if p >= .25 else "Low"


SMALL = {"CY", "EE", "LU", "MT"}                            # youth samples are tiny
SHORT = {"youth_rate": "level of youth unemployment", "youth_change": "recent trend in youth unemployment", "adult_change": "recent trend in adult unemployment",
         "fear_level": "how worried households are about jobs", "fear_change": "change in households' worry about jobs",
         "business_level": "industry's confidence", "business_change": "change in industry's confidence", "share_rising": "youth unemployment in other countries"}


def build():
    src, geo, S = load(); X, y = features(S), jump(S); d, y6 = change_ahead(S); T = y.shape[1]
    known = ~np.isnan(X).any(-1); now = int(max(t for t in range(T) if known[:, t].sum() >= 20))
    test, R = backtest(X, y)
    rich = jump(S, relative=.15); sel = np.array([g not in ("CY", "EE", "LU", "MT") for g in geo])
    robust = {"jump_of_3_points": backtest(X, jump(S, 3.0))[0], "rise_of_15_percent": backtest(X, rich)[0],
              "without_pandemic_months": backtest(X, y, drop=(mnum(2019, 3), mnum(2020, 2)))[0],
              "unemployment_known_two_months_later": backtest(features({**S, "youth": ahead(S["youth"], 2), "adult": ahead(S["adult"], 2)}), y)[0],
              "without_small_countries": backtest(X, y, keep=sel)[0]}
    g = test["gain_95ci_years"]["auc"]; use_full = g[0] > 0; col, F = (3, FULL) if use_full else (4, SIMPLE)
    test["published"] = "full" if use_full else "simple"
    if test[test["published"]]["brier"] >= test["base_rate"]["brier"]: raise SystemExit("The forecast does not beat the base rate; not released.")
    lev = {}
    for name in ("High", "Elevated", "Low"):
        q = np.array([level(p) == name for p in R[:, col]])
        lev[name] = {"forecasts": int(q.sum()), "jumped": int(R[q, 2].sum()), "rate": float(R[q, 2].mean()), "mean_probability": float(R[q, col].mean())}
    yr = (R[:, 1] - 1) // 12
    test["levels"] = lev
    test["by_year"] = [{"year": int(v), "forecast": float(R[yr == v, col].mean()), "happened": float(R[yr == v, 2].mean())} for v in np.unique(yr)]
    month = np.arange(T) + START; tr = known & ~np.isnan(y) & (month <= now + START - 12)
    m = fit(X[tr][:, F], y[tr]); out = []
    for i, c in enumerate(geo):
        t = max((k for k in range(now + 1) if known[i, k]), default=None)
        if t is None or now - t > 2: continue
        p = float(predict(m, X[i, t][F][None])[0]); part = (X[i, t][F] - m[0]) / m[1] * m[2][1:]
        o = np.argsort(-part)
        out.append({"geo": c, "name": src["names"][c], "month": label(t + START), "probability": round(p, 3), "status": level(p),
                    "youth_rate": round(float(y6[i, t]), 1), "change": round(float(X[i, t, 1]), 1), "small": c in SMALL,
                    "up": [SHORT[NAMES[F[k]]] for k in o[:2] if part[k] > .1], "down": [SHORT[NAMES[F[k]]] for k in o[::-1][:2] if part[k] < -.1],
                    "history": [None if np.isnan(v) else round(float(v), 1) for v in y6[i, mnum(2005, 1) - START:now + 1]]})
    out.sort(key=lambda c: -c["probability"])
    done = {o["geo"] for o in out}; left = [src["names"][c] for c in geo if c not in done]
    for i, c in enumerate(geo):                              # no forecast, but the recorded rate is still shown
        t = max((k for k in range(now + 1) if not np.isnan(X[i, k, 1])), default=None)
        if c in done or t is None or now - t > 2: continue
        out.append({"geo": c, "name": src["names"][c], "month": label(t + START), "probability": None, "status": "No forecast",
                    "youth_rate": round(float(y6[i, t]), 1), "change": round(float(X[i, t, 1]), 1), "small": c in SMALL, "up": [], "down": [],
                    "history": [None if np.isnan(v) else round(float(v), 1) for v in y6[i, mnum(2005, 1) - START:now + 1]]})
    result = {"month": label(now + START), "source": {k: src[k] for k in ("read", "updated")}, "history_from": "2005-01", "left_out": left,
              "test": test, "countries": out}
    (DATA / "test_results.json").write_text(json.dumps({"main": test, "robustness": robust,
        "coefficients_on_standardised_predictors": dict(zip([NAMES[k] for k in F], m[2][1:].round(3).tolist()))}, indent=1))
    fields = ["geo", "name", "month", "status", "probability", "youth_rate", "change"]
    for path in (DATA / "latest.csv", SITE / "latest.csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields, extrasaction="ignore"); w.writeheader(); w.writerows(out)
    with open(DATA / "past_forecasts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["geo", "month", "probability", "jumped"])
        w.writerows([geo[int(r[0])], label(int(r[1])), round(r[col], 4), int(r[2])] for r in R)
    log = DATA / "forecast_log.csv"                         # past rows are never changed
    old = log.read_text().splitlines() if log.exists() else ["issue_month,read,geo,data_month,status,probability"]
    if not any(l.startswith(label(now + START) + ",") for l in old[1:]):
        old += [f"{label(now + START)},{src['read']},{c['geo']},{c['month']},{c['status']},{'' if c['probability'] is None else c['probability']}" for c in out]
        log.write_text("\n".join(old) + "\n")
    html = (ROOT / "src" / "page.html").read_text(encoding="utf-8")
    (SITE / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(result, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
    return result


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch": fetch()
    elif cmd == "build":
        r = build(); print(r["month"], [(c["name"], c["probability"]) for c in r["countries"][:5]])
    else: raise SystemExit(__doc__)
