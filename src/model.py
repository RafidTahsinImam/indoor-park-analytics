"""Illustrative amusement-park dataset, analysis and forecast.
All figures are SYNTHETIC. They are not data from any real park.
Run from the repository root:  python src/model.py"""
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data"
import json, copy
import numpy as np, pandas as pd

D = pd.Timestamp
CAL = dict(
    ramadan=[("2025-03-02", "2025-03-30"), ("2026-02-19", "2026-03-20"), ("2027-02-09", "2027-03-09")],
    fitr=["2025-03-31", "2026-03-21", "2027-03-10"],
    adha=["2025-06-07", "2026-05-28", "2027-05-17"],
    holidays=["2024-12-16", "2024-12-25", "2025-02-21", "2025-03-26", "2025-04-14", "2025-05-01",
              "2025-10-01", "2025-10-02", "2025-12-16", "2025-12-25", "2026-02-21", "2026-03-26",
              "2026-04-14", "2026-05-01", "2026-10-20", "2026-10-21", "2026-12-16", "2026-12-25",
              "2027-02-21", "2027-03-26", "2027-04-14", "2027-05-01", "2027-10-08", "2027-10-09"],
)
RIDES = {  # plays wanted per visitor, plays available per day, net Tk per play
    "Kids play zone":        (0.62, 1150, 230),
    "VR and simulators":     (0.48, 780, 230),
    "Racing and bumper cars": (0.42, 760, 190),
    "Arcade games":          (1.15, 4200, 70),
    "Trampoline and climbing": (0.35, 800, 180),
    "Bowling":               (0.16, 330, 320),
}
P = dict(
    base=880,
    dow={0: .80, 1: 0.0, 2: .82, 3: 1.02, 4: 1.90, 5: 1.68, 6: .85},   # Mon..Sun, Tuesday closed
    ramadan=.42, holiday=1.75, winter=1.22, exams=.86, monsoon=.93,
    fitr=[2.3, 3.2, 3.1, 2.8, 2.4, 2.0, 1.6], adha=[1.0, 2.1, 2.3, 2.1, 1.9, 1.6, 1.4],
    growth=.07, price_drop=.03, noise=.08,
    entry_old=100, entry_new=150, entry_net=.92, fnb=75, group=35, crowd_cap=1.0, seed=2026)
START, END, PRICE_DATE = D("2024-12-01"), D("2026-11-30"), D("2026-01-01")

def calendar(start, end):
    d = pd.DataFrame({"date": pd.date_range(start, end)})
    d["dow"] = d.date.dt.dayofweek
    d["ramadan"] = 0
    for a, b in CAL["ramadan"]:
        d.loc[d.date.between(D(a), D(b)), "ramadan"] = 1
    for k in ("fitr", "adha"):
        d[k] = -1
        for e in CAL[k]:
            off = (d.date - D(e)).dt.days
            d.loc[off.between(0, 6), k] = off[off.between(0, 6)]
    d["eid"] = ((d.fitr >= 0) | (d.adha >= 0)).astype(int)
    d["holiday"] = (d.date.isin(pd.to_datetime(CAL["holidays"])) & (d.eid == 0)).astype(int)
    m, dd = d.date.dt.month, d.date.dt.day
    d["winter"] = (((m == 12) & (dd >= 12)) | ((m == 1) & (dd <= 7))).astype(int)
    d["exams"] = ((m == 11) | ((m == 12) & (dd < 12))).astype(int)
    d["monsoon"] = m.between(6, 9).astype(int)
    d["picnic"] = m.isin([12, 1, 2]).astype(int)
    d["open"] = ((d.dow != 1) | (d.eid == 1) | (d.holiday == 1)).astype(int)
    d["t"] = (d.date - START).dt.days / 365.25
    d["new_price"] = (d.date >= PRICE_DATE).astype(int)
    d["month"] = d.date.dt.to_period("M")
    d["day_type"] = np.select(
        [d.open == 0, d.eid == 1, d.ramadan == 1, d.holiday == 1, d.dow.isin([4, 5])],
        ["Closed", "Eid week", "Ramadan", "Public holiday", "Fri-Sat"], "Regular weekday")
    return d

def simulate(p, start=START, end=END):
    rng = np.random.default_rng(p["seed"])
    d = calendar(start, end)
    n = p["base"] * (1 + p["growth"]) ** d.t
    f = d.dow.map(p["dow"]).astype(float)
    # Eid week and holidays override the weekday pattern
    f = np.where(d.holiday == 1, p["holiday"], f)
    f = np.where(d.fitr >= 0, np.array(p["fitr"] + [0])[d.fitr], f)
    f = np.where(d.adha >= 0, np.array(p["adha"] + [0])[d.adha], f)
    f = f * np.where(d.ramadan == 1, p["ramadan"], 1)
    for k in ("winter", "exams", "monsoon"):
        f = f * np.where(d[k] == 1, p[k], 1)
    f = f * np.where(d.new_price == 1, 1 - p["price_drop"], 1)
    d["visitors"] = np.round(n * f * np.exp(rng.normal(0, p["noise"], len(d))) * d.open).astype(int)
    entry = np.where(d.new_price == 1, p["entry_new"], p["entry_old"]) * p["entry_net"]
    d["rev_entry"] = d.visitors * entry
    d["rev_rides"] = 0.0
    for r, (want, cap, price) in RIDES.items():
        w = d.visitors * want * np.exp(rng.normal(0, .05, len(d)))
        got = np.minimum(w, cap * p["crowd_cap"])
        d["want_" + r], d["plays_" + r] = w.round(), got.round()
        d["rev_rides"] += got.round() * price
    d["rev_food"] = d.visitors * p["fnb"] * np.where(d.ramadan == 1, 1.15, 1)
    d["rev_groups"] = d.visitors * p["group"] * np.where(d.picnic == 1, 1.5, 1)
    cols = ["rev_entry", "rev_rides", "rev_food", "rev_groups"]
    d[cols] = d[cols].round()
    d["revenue"] = d[cols].sum(axis=1)
    return d

def monthly(d):
    g = d.groupby("month").agg(open_days=("open", "sum"), visitors=("visitors", "sum"), rev_entry=("rev_entry", "sum"),
        rev_rides=("rev_rides", "sum"), rev_food=("rev_food", "sum"), rev_groups=("rev_groups", "sum"), revenue=("revenue", "sum"))
    g["rpv"] = g.revenue / g.visitors
    return g

# ---------- forecast: log-linear regression on calendar features known in advance ----------
def X(d):
    c = {"const": np.ones(len(d)), "t": d.t, "new_price": d.new_price}
    normal = (d.eid == 0) & (d.holiday == 0)
    for k in (2, 3, 4, 5, 6): c[f"dow{k}"] = ((d.dow == k) & normal).astype(float)
    c["holiday"] = d.holiday
    for nme in ("fitr", "adha"):
        c[nme] = (d[nme] >= 0).astype(float)
        c[nme + "_day1"] = (d[nme] == 0).astype(float)
        c[nme + "_fade"] = np.where(d[nme] >= 0, d[nme] / 6, 0)
    for k in ("ramadan", "winter", "exams", "monsoon"): c[k] = d[k]
    return pd.DataFrame(c).astype(float)

def fit(d, ridge=.05, drop=()):
    o = d[d.open == 1]; x = X(o).drop(columns=list(drop)); y = np.log(o.visitors)
    R = np.eye(x.shape[1]) * ridge; R[0, 0] = 0
    b = np.linalg.solve(x.T @ x + R, x.T @ y)
    res = y - x.values @ b
    return pd.Series(b, x.columns), res.std(ddof=x.shape[1]), res

def predict(b, s, d):
    return np.where(d.open == 1, np.exp(X(d)[b.index].values @ b.values + s * s / 2), 0)

# Festival windows in the latest 12 months: 7 days for each Eid, 5 for Durga Puja, 9 for Christmas to New Year
FESTIVALS = {"Eid-ul-Fitr": ("2026-03-21", "2026-03-27"), "Eid-ul-Azha": ("2026-05-28", "2026-06-03"),
             "Durga Puja": ("2026-10-17", "2026-10-21"), "Christmas and New Year": ("2025-12-24", "2026-01-01")}
FESTIVAL_LIFT = .20                                  # more visits in each window
REFERRAL = dict(uptake=.03, new_share=.5, off=.05)   # referred visits / all visits, share truly new, discount for each side

CINEMA = dict(per_day=100, new_share=.3)               # free-entry vouchers used per regular weekday, share truly new

def recs(d, p):
    """Annual value (Tk) of each recommendation on the latest 12 months, before running costs."""
    y = d[d.date >= D("2025-12-01")]
    rpv = y.revenue.sum() / y.visitors.sum()
    out = {}
    wk = y[y.day_type == "Regular weekday"]
    out["weekday"] = .20 * wk.visitors.sum() * 450                       # +20% weekday visits at a Tk 450 group rate
    spend, entry = wk.revenue.sum() / wk.visitors.sum(), wk.rev_entry.sum() / wk.visitors.sum()
    n = CINEMA["per_day"] * len(wk); new = CINEMA["new_share"]
    out["cinema"] = n * (new * (spend - entry) - (1 - new) * entry)       # new spend without entry, less entry given away
    out["festivals"], parts = 0, {}
    for name, (a, b) in FESTIVALS.items():
        w = y[y.date.between(D(a), D(b)) & (y.open == 1)]
        v = FESTIVAL_LIFT * (w.rev_entry + w.rev_food + w.rev_groups).sum()
        for r, (_, cap, price) in RIDES.items():                         # extra riders only count while there is space
            v += ((w["want_" + r] * (1 + FESTIVAL_LIFT)).clip(upper=cap * p["crowd_cap"]) - w["plays_" + r]).clip(lower=0).sum() * price
        parts[name] = float(v); out["festivals"] += v
    n = REFERRAL["uptake"] * y.visitors.sum(); new = REFERRAL["new_share"]; off = REFERRAL["off"]
    out["referral"] = n * rpv * (new * (1 - off) - (1 - new) * off - off)  # new spend, less discounts to both friends
    pk = y[y.day_type.isin(["Fri-Sat", "Eid week", "Public holiday"])]
    lost = sum(((pk["want_" + r] - pk["plays_" + r]).clip(lower=0) * RIDES[r][2]).sum() for r in RIDES)
    out["slots"] = .40 * lost                                             # online timed slots recover 40% of unmet plays
    return out, lost, parts

if __name__ == "__main__":
    d = simulate(P); m = monthly(d); R = {}
    y1, y2 = d[d.date < D("2025-12-01")], d[d.date >= D("2025-12-01")]
    for n, y in (("y1", y1), ("y2", y2)):
        R[n] = dict(visitors=int(y.visitors.sum()), revenue=float(y.revenue.sum()), rpv=y.revenue.sum() / y.visitors.sum(),
                    open_days=int(y.open.sum()), avg_day=y.visitors.sum() / y.open.sum())
    dv = (R["y2"]["visitors"] - R["y1"]["visitors"]) * R["y1"]["rpv"]
    dp = (R["y2"]["rpv"] - R["y1"]["rpv"]) * R["y2"]["visitors"]
    R["bridge"] = dict(volume=dv, rpv=dp, total=R["y2"]["revenue"] - R["y1"]["revenue"])
    R["rpv_parts"] = {n: {c: y[c].sum() / y.visitors.sum() for c in ("rev_entry", "rev_rides", "rev_food", "rev_groups")} for n, y in (("y1", y1), ("y2", y2))}
    def dt(y):
        g = y[y.open == 1].groupby("day_type").agg(days=("open", "sum"), visitors=("visitors", "sum"), revenue=("revenue", "sum"), rides=("rev_rides", "sum"))
        g["avg_day"] = g.visitors / g.days; g["rpv"] = g.revenue / g.visitors; g["ride_rpv"] = g.rides / g.visitors
        g["share_rev"] = g.revenue / g.revenue.sum(); g["share_days"] = g.days / g.days.sum(); return g
    R["day_types"] = dt(y2).to_dict("index")
    R["ride_util"] = {}
    for r, (w, c, pr) in RIDES.items():
        R["ride_util"][r] = {k: float(g["plays_" + r].mean() / c) for k, g in y2[y2.open == 1].groupby("day_type")}
        R["ride_util"][r].update(full_days=int((y2["plays_" + r] >= c).sum()), unmet=float((y2["want_" + r] - y2["plays_" + r]).clip(lower=0).sum()),
                                 lost=float(((y2["want_" + r] - y2["plays_" + r]).clip(lower=0) * pr).sum()), plays=float(y2["plays_" + r].sum()))
    rc, lost, parts = recs(d, P); R["recs"], R["lost"], R["festival_parts"] = rc, float(lost), parts
    # backtest: train to Feb 2026, test Mar-Nov 2026 (contains both Eids)
    cut = D("2026-03-01"); tr, te = d[d.date < cut], d[d.date >= cut].copy()
    b, s, _ = fit(tr); te["f"] = predict(b, s, te)
    tm = te.groupby("month")[["visitors", "f"]].sum()
    tm["naive"] = [m.visitors[k - 12] for k in tm.index]
    gr = (d[d.date.between("2025-12-01", "2026-02-28")].visitors.sum() / d[d.date.between("2024-12-01", "2025-02-28")].visitors.sum())
    R["naive_growth"] = gr
    mape = lambda f: float((abs(f - tm.visitors) / tm.visitors).mean())
    R["mape_model"], R["mape_naive"] = mape(tm.f), mape(tm.naive)
    R["backtest"] = [dict(month=str(k), actual=int(r.visitors), model=float(r.f), naive=float(r.naive)) for k, r in tm.iterrows()]
    o = te[te.open == 1]; R["mape_daily"] = float((abs(o.f - o.visitors) / o.visitors).mean())
    b, s, res = fit(d); R["coef"] = {k: float(v) for k, v in b.items()}; R["resid"] = float(s)
    fd = calendar(D("2026-12-01"), D("2027-11-30")); fd["f"] = predict(b, s, fd)
    rng = np.random.default_rng(1); sims = []
    for _ in range(400):  # residual bootstrap: parameter and daily noise together
        o = d[d.open == 1].copy(); o["visitors"] = np.exp(X(o)[b.index].values @ b.values + rng.choice(res, len(o)))
        bb, _, _ = fit(o); sims.append(pd.Series(predict(bb, 0, fd) * np.exp(rng.choice(res, len(fd)))).groupby(fd.month.values).sum())
    S = pd.DataFrame(sims); fm = fd.groupby("month").f.sum()
    R["forecast"] = [dict(month=str(k), f=float(v), lo=float(S[k].quantile(.1)), hi=float(S[k].quantile(.9)), last=int(m.visitors[k - 12])) for k, v in fm.items()]
    # stress test: 1,000 versions of the park with different assumptions
    rng = np.random.default_rng(7); T = []
    for i in range(1000):
        q = copy.deepcopy(P); u = lambda a, z: float(rng.uniform(a, z))
        q["seed"] = i; q["base"] *= u(.7, 1.3); q["ramadan"] = u(.30, .75); q["price_drop"] = u(0, .10); q["growth"] = u(-.03, .15)
        q["winter"] = u(1.0, 1.4); q["exams"] = u(.75, 1); q["monsoon"] = u(.8, 1.1); q["crowd_cap"] = u(.8, 1.3)
        z = u(.6, 1.3)
        for k in ("fitr", "adha"): q[k] = [1 + (v - 1) * z if v > 1 else v for v in q[k]]
        w = u(.6, 1.3)
        for k in (4, 5): q["dow"][k] = 1 + (q["dow"][k] - 1) * w
        q["fnb"] *= u(.6, 1.6)
        dd = simulate(q); mm = monthly(dd); yy = dd[dd.date >= D("2025-12-01")]; oo = yy[yy.open == 1]
        g = oo.groupby("day_type").agg(v=("visitors", "mean"), rv=("revenue", "sum"), n=("visitors", "sum")); g["rpv"] = g.rv / g.n
        md = mm.visitors / mm.open_days
        kp = lambda t: float((oo[oo.day_type == t][[c for c in oo if c.startswith("plays_")]].mean() / [RIDES[r][1] * q["crowd_cap"] for r in RIDES]).mean())
        rr, _, _ = recs(dd, q); tot = yy.revenue.sum()
        T.append(dict(ram_low=str(md[md.index >= pd.Period("2025-12")].idxmin()) in ("2026-02", "2026-03"), low1=str(md[:12].idxmin()) == "2025-03", wk_half=kp("Regular weekday") < .5,
            eid_rpv=g.rpv["Eid week"] < g.rpv["Regular weekday"], **{"v_" + k: v / tot for k, v in rr.items()}, first=max(rr, key=rr.get), positive=min(rr.values()) >= 0))
    T = pd.DataFrame(T)
    R["stress"] = dict(low1=T.low1.mean(), ram_low=T.ram_low.mean(), wk_half=T.wk_half.mean(), eid_rpv=T.eid_rpv.mean(), first=T["first"].value_counts(normalize=True).to_dict(),
        **{k: [float(T["v_" + k].quantile(z)) for z in (.1, .5, .9)] for k in rc})
    R["monthly"] = [dict(month=str(k), **{c: float(v) for c, v in r.items()}) for k, r in m.iterrows()]
    json.dump(R, open(DATA / "results.json", "w"), indent=1, default=float)
    plays = [c for c in d if c.startswith("plays_")]
    base = ["date", "day_type", "open", "visitors", "rev_entry", "rev_rides", "rev_food", "rev_groups", "revenue"]
    d[base].to_csv(DATA / "daily.csv", index=False)
    m.round(2).to_csv(DATA / "monthly.csv")
    d.groupby("month")[plays].sum().astype(int).rename(columns=lambda c: c[6:]).to_csv(DATA / "ride_plays_monthly.csv")
    pd.DataFrame(R["forecast"]).rename(columns=dict(f="forecast_visitors", lo="low_80", hi="high_80", last="same_month_last_year")).round(0).to_csv(DATA / "forecast.csv", index=False)
    pd.set_option("display.width", 220)
    print(m.assign(pd_=m.visitors / m.open_days).round(0).to_string())
    print(json.dumps({k: v for k, v in R.items() if k not in ("monthly", "coef")}, indent=1, default=float))
