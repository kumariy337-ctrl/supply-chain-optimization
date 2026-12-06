"""
Week 4 Task - Supply Chain Network Optimization Using Python (SciPy MILP)
Scenario: Multi-echelon network  Plants -> Distribution Centres (DCs) -> Customers
Decision: which DCs to open (binary) and how many tonnes to ship on every lane.
Objective: minimise weekly fixed + transport + handling + delivery-time cost.
"""
import json, math, itertools
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ 1. DATA
# name: (lat, lon)
plants = {"Pune": (18.52, 73.86, 900), "Chennai": (13.08, 80.27, 700), "Gurugram": (28.46, 77.03, 800)}  # capacity (t/week)
dcs = {  # lat, lon, capacity (t/week), fixed cost (Rs '000 / week)
    "Bhopal": (23.26, 77.41, 800, 300), "Nagpur": (21.15, 79.09, 900, 275),
    "Hyderabad": (17.38, 78.48, 1000, 350), "Jaipur": (26.91, 75.79, 700, 250),
    "Kolkata": (22.57, 88.36, 900, 325), "Bengaluru": (12.97, 77.59, 1000, 375)}
customers = {"Mumbai": (19.08, 72.88, 260), "Bengaluru": (12.97, 77.59, 240), "Hyderabad": (17.38, 78.48, 200),
             "Kolkata": (22.57, 88.36, 220), "Ahmedabad": (23.02, 72.57, 150), "Jaipur": (26.91, 75.79, 130),
             "Lucknow": (26.85, 80.95, 140), "Bhopal": (23.26, 77.41, 100)}  # demand t/week

P, D, C = list(plants), list(dcs), list(customers)
ROAD_FACTOR, SPEED_KMH = 1.3, 45.0

def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2-la1)/2)**2 + math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return 2*6371*math.asin(math.sqrt(h))*ROAD_FACTOR

dist_pd = np.array([[km(plants[p], dcs[d]) for d in D] for p in P])
dist_dc = np.array([[km(dcs[d], customers[c]) for c in C]  for d in D])
time_dc = dist_dc / SPEED_KMH   # hours

BASE = dict(rate_in=4.0, rate_out=6.0, handling=150.0, demand_mult=1.0, max_dcs=6,
            max_hours=30.0, time_weight=0.0, cap_mult={})   # Rs per tonne-km, Rs/tonne, Rs per tonne-hour

# ------------------------------------------------------------------ 2. MODEL
def solve(**kw):
    s = {**BASE, **kw}
    nP, nD, nC = len(P), len(D), len(C)
    nx, ny = nP*nD, nD*nC
    n = nx + ny + nD
    xi = lambda p, d: p*nD + d
    yi = lambda d, c: nx + d*nC + c
    zi = lambda d: nx + ny + d
    # objective (Rs '000 / week)
    cost = np.zeros(n)
    for p in range(nP):
        for d in range(nD):
            cost[xi(p, d)] = dist_pd[p, d]*s["rate_in"]/1000
    for d in range(nD):
        for c in range(nC):
            cost[yi(d, c)] = (dist_dc[d, c]*s["rate_out"] + s["handling"] + s["time_weight"]*time_dc[d, c])/1000
        cost[zi(d)] = dcs[D[d]][3]
    dem = np.array([customers[c][2]*s["demand_mult"] for c in C])
    capP = np.array([plants[p][2]*s["cap_mult"].get(p, 1.0) for p in P])
    capD = np.array([dcs[d][2] for d in D])
    A, lo, hi = [], [], []
    def add(row, l, u): A.append(row); lo.append(l); hi.append(u)
    for p in range(nP):                                  # plant capacity
        r = np.zeros(n); r[[xi(p, d) for d in range(nD)]] = 1; add(r, 0, capP[p])
    for d in range(nD):                                  # flow balance at DC
        r = np.zeros(n)
        for p in range(nP): r[xi(p, d)] = 1
        for c in range(nC): r[yi(d, c)] = -1
        add(r, 0, 0)
    for c in range(nC):                                  # demand satisfaction
        r = np.zeros(n); r[[yi(d, c) for d in range(nD)]] = 1; add(r, dem[c], dem[c])
    for d in range(nD):                                  # DC capacity linked to open decision
        r = np.zeros(n); r[[yi(d, c) for c in range(nC)]] = 1; r[zi(d)] = -capD[d]; add(r, -np.inf, 0)
    r = np.zeros(n); r[[zi(d) for d in range(nD)]] = 1; add(r, 0, s["max_dcs"])   # max number of DCs
    ub = np.full(n, np.inf)
    for d in range(nD):
        for c in range(nC):
            if time_dc[d, c] > s["max_hours"]: ub[yi(d, c)] = 0                      # service-time limit
    ub[nx+ny:] = 1
    integ = np.zeros(n); integ[nx+ny:] = 1
    res = milp(cost, constraints=LinearConstraint(np.array(A), lo, hi), integrality=integ, bounds=Bounds(0, ub))
    if not res.success:
        return dict(feasible=False)
    v = res.x
    X = v[:nx].reshape(nP, nD); Y = v[nx:nx+ny].reshape(nD, nC); Z = np.round(v[nx+ny:]).astype(int)
    fixed = float(sum(Z[d]*dcs[D[d]][3] for d in range(nD)))
    t_in = float((X*dist_pd).sum()*s["rate_in"]/1000)
    t_out = float((Y*dist_dc).sum()*s["rate_out"]/1000)
    hand = float(Y.sum()*s["handling"]/1000)
    tpen = float((Y*time_dc).sum()*s["time_weight"]/1000)
    avg_h = float((Y*time_dc).sum()/Y.sum())
    return dict(feasible=True, total=float(res.fun), fixed=fixed, inbound=t_in, outbound=t_out, handling=hand,
                time_pen=tpen, avg_hours=avg_h, open=[D[d] for d in range(nD) if Z[d]],
                util={D[d]: float(Y[d].sum()/capD[d]) for d in range(nD) if Z[d]},
                X=X.tolist(), Y=Y.tolist(), demand=float(dem.sum()))

# ------------------------------------------------------------------ 3. VALIDATION (brute force over DC subsets)
def brute_force(max_hours=30.0):
    best = (1e18, None)
    for k in range(1, len(D)+1):
        for subset in itertools.combinations(range(len(D)), k):
            r = solve_fixed(subset, max_hours)
            if r is not None and r < best[0]: best = (r, [D[i] for i in subset])
    return best

def solve_fixed(subset, max_hours):
    """LP with the DC set fixed (independent check of the MILP)."""
    nP, nC = len(P), len(C); ds = list(subset); m = len(ds)
    n = nP*m + m*nC
    cost = np.zeros(n)
    for p in range(nP):
        for j, d in enumerate(ds): cost[p*m+j] = dist_pd[p, d]*BASE["rate_in"]/1000
    for j, d in enumerate(ds):
        for c in range(nC): cost[nP*m + j*nC + c] = (dist_dc[d, c]*BASE["rate_out"] + BASE["handling"])/1000
    Aub, bub, Aeq, beq = [], [], [], []
    for p in range(nP):
        r = np.zeros(n); r[p*m:(p+1)*m] = 1; Aub.append(r); bub.append(plants[P[p]][2])
    for j, d in enumerate(ds):
        r = np.zeros(n); r[nP*m + j*nC: nP*m + (j+1)*nC] = 1; Aub.append(r); bub.append(dcs[D[d]][2])
        r = np.zeros(n)
        for p in range(nP): r[p*m+j] = 1
        r[nP*m + j*nC: nP*m + (j+1)*nC] = -1; Aeq.append(r); beq.append(0)
    for c in range(nC):
        r = np.zeros(n)
        for j in range(m): r[nP*m + j*nC + c] = 1
        Aeq.append(r); beq.append(customers[C[c]][2])
    bounds = [(0, None)]*n
    for j, d in enumerate(ds):
        for c in range(nC):
            if time_dc[d, c] > max_hours: bounds[nP*m + j*nC + c] = (0, 0)
    r = linprog(cost, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    return None if not r.success else r.fun + sum(dcs[D[d]][3] for d in ds)

# ------------------------------------------------------------------ 4. SCENARIOS
scenarios = {
    "S0 Baseline": {},
    "S1 Demand +20%": dict(demand_mult=1.2),
    "S2 Fuel cost +30%": dict(rate_in=4.0*1.3, rate_out=6.0*1.3),
    "S3 Gurugram plant outage": dict(cap_mult={"Gurugram": 0.0}),
    "S4 Max 2 DCs": dict(max_dcs=2),
    "S5 Service <= 20 h": dict(max_hours=20.0),
    "S6 Time cost Rs 20/t-h": dict(time_weight=20.0),
}
if __name__ == "__main__":
    results = {k: solve(**v) for k, v in scenarios.items()}
    bf_cost, bf_set = brute_force()
    results["_validation"] = dict(milp=results["S0 Baseline"]["total"], brute=bf_cost, brute_set=bf_set)
    # sensitivity: number of DCs allowed
    sweep = {k: solve(max_dcs=k) for k in range(1, 7)}
    results["_sweep"] = {k: (v if v["feasible"] else {"feasible": False}) for k, v in sweep.items()}
    # sensitivity: time weight
    results["_tw"] = {w: solve(time_weight=w) for w in (0, 10, 20, 40, 80)}
    json.dump(results, open("results.json", "w"), indent=1, default=float)

    # ---------------- charts
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    base = results["S0 Baseline"]
    # 1 network map
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    for p in P: ax.scatter(plants[p][1], plants[p][0], marker="s", s=140, c="#1f4e79", zorder=3); ax.annotate(p+" (plant)", (plants[p][1], plants[p][0]), xytext=(5, 6), textcoords="offset points", fontsize=8)
    for d in D:
        op = d in base["open"]
        ax.scatter(dcs[d][1], dcs[d][0], marker="^", s=170, c="#e07b00" if op else "white", edgecolors="#e07b00", zorder=3)
        ax.annotate(d+(" (DC open)" if op else " (closed)"), (dcs[d][1], dcs[d][0]), xytext=(5, -12), textcoords="offset points", fontsize=8)
    for c in C: ax.scatter(customers[c][1], customers[c][0], marker="o", s=45, c="#2e8b57", zorder=3)
    X, Y = np.array(base["X"]), np.array(base["Y"])
    for p in range(len(P)):
        for d in range(len(D)):
            if X[p, d] > 1: ax.plot([plants[P[p]][1], dcs[D[d]][1]], [plants[P[p]][0], dcs[D[d]][0]], c="#1f4e79", lw=0.6+X[p, d]/250, alpha=.6)
    for d in range(len(D)):
        for c in range(len(C)):
            if Y[d, c] > 1: ax.plot([dcs[D[d]][1], customers[C[c]][1]], [dcs[D[d]][0], customers[C[c]][0]], c="#e07b00", lw=0.5+Y[d, c]/120, alpha=.55, ls="--")
    ax.set_title("Optimised baseline network (blue: plant->DC, orange: DC->customer)"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    plt.tight_layout(); plt.savefig("fig_network.png", dpi=160); plt.close()
    # 2 cost breakdown by scenario
    names = [k for k in scenarios if results[k]["feasible"]]
    comps = [("fixed", "DC fixed"), ("inbound", "Inbound transport"), ("outbound", "Outbound transport"), ("handling", "Handling"), ("time_pen", "Time penalty")]
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); bottom = np.zeros(len(names))
    for (key, lab), col in zip(comps, ["#7f7f7f", "#1f4e79", "#e07b00", "#2e8b57", "#c0392b"]):
        vals = np.array([results[n][key] for n in names]); ax.bar(range(len(names)), vals, bottom=bottom, label=lab, color=col); bottom += vals
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.split(" ", 1)[0] for n in names]); ax.set_ylabel("Weekly cost (Rs '000)")
    ax.set_title("Cost composition by scenario"); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.1)); plt.tight_layout(); plt.savefig("fig_costs.png", dpi=160); plt.close()
    # 3 K sweep
    ks = [k for k in sweep if sweep[k]["feasible"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax.plot(ks, [sweep[k]["total"] for k in ks], "o-", c="#1f4e79"); ax.set_xlabel("Maximum number of DCs allowed"); ax.set_ylabel("Total weekly cost (Rs '000)", color="#1f4e79")
    ax2 = ax.twinx(); ax2.plot(ks, [sweep[k]["avg_hours"] for k in ks], "s--", c="#e07b00"); ax2.set_ylabel("Avg. last-mile time (h)", color="#e07b00"); ax2.spines["right"].set_visible(True)
    ax.set_title("Cost vs. service trade-off as DC limit changes"); plt.tight_layout(); plt.savefig("fig_sweep.png", dpi=160); plt.close()
    # 4 utilisation baseline
    fig, ax = plt.subplots(figsize=(6.5, 3.8)); u = base["util"]; ax.bar(list(u), [v*100 for v in u.values()], color="#2e8b57"); ax.axhline(100, c="r", ls=":"); ax.set_ylabel("Capacity utilisation (%)"); ax.set_title("DC utilisation - baseline"); plt.tight_layout(); plt.savefig("fig_util.png", dpi=160); plt.close()
    print(json.dumps({k: (round(v["total"], 1), v["open"], round(v["avg_hours"], 1)) if v.get("feasible") else "INFEASIBLE" for k, v in results.items() if not k.startswith("_")}, indent=1))
    print("validation", results["_validation"])
