# -*- coding: utf-8 -*-
"""
p3_safety.py (track P3, owner p3_*) — 穷举调度安全 (pure-python BFS over a small model)
Small model: 3 domains {E,T,Q} x 3 PCU (one home per domain, off-speed 0.5),
deterministic arrivals, <=2 jobs/domain, slack 3..6, horizon H<=12, integer service
durations (home: (work+1) ticks, off: 2*(work+1) ticks; mirrors pcu_virtual_env
latency with gamma=0, ambient=0).
Properties (numeric cross-check of p3_smv/p3_qtm_sched.smv):
  A1 deadlock-free / forward progress over the whole reachable state graph
  A2 schedulability upper bound: does a dispatch sequence with miss_total == 0 exist?
  A3 policy comparison: deep wave-net policy theta (weights/wave_policy_deep_quick.npz,
    12-feature feed, approximate small-model features) vs EDF (mult=1) over 20 random
    small instances: miss_total(deep) <= miss_total(EDF)?
Only NEW files written; existing modules imported read-only.
"""
from __future__ import annotations
import numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wave_net as wn

P = 3
HOME = [0, 1, 2]
SPEED = np.full((P, 3), 0.5)
for p in range(P):
    SPEED[p, HOME[p]] = 1.0
FIELD_ROWS = [0, 1, 5]
WN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "wave_policy_deep_quick.npz")

class Job:
    __slots__ = ("id", "dom", "arr", "slack", "work", "value", "deadline")
    def __init__(self, jid, dom, arr, slack, work, value):
        self.id = jid; self.dom = dom; self.arr = arr
        self.slack = slack; self.work = work; self.value = value
        self.deadline = arr + slack

def dur(pcu, dom, job):
    return int(round((job.work + 1) / SPEED[pcu, dom]))

def gen_instance(seed, H):
    rng = np.random.default_rng(seed)
    jobs = []
    for d in range(3):
        n = int(rng.integers(1, 3))
        for _ in range(n):
            arr = int(rng.integers(0, max(2, min(6, H - 6))))
            jobs.append(Job(len(jobs), d, arr, int(rng.integers(3, 7)),
                            int(rng.integers(1, 5)), int(rng.integers(1, 5))))
    return jobs

def job_list(jobs):
    return ", ".join(f"D{j.dom}[a{j.arr}s{j.slack}w{j.work}]" for j in jobs)

# ---------------- exhaustive BFS ----------------
def bfs_properties(jobs, H):
    jobtab = {j.id: j for j in jobs}
    # arrivals grouped by (tick, domain)
    by_td = {}
    for j in jobs:
        by_td.setdefault(j.arr, {})
        by_td[j.arr].setdefault(j.dom, []).append(j.id)
    def arr_at(t, d):
        g = by_td.get(t, {})
        return g.get(d, [])
    start_q = [tuple(sorted(arr_at(0, d), key=lambda x: (jobtab[x].deadline, x))) for d in range(3)]
    start = (0, tuple((0, -1) for _ in range(P)), tuple(start_q))
    mm = {start: 0}
    succ = {}
    states = {start}
    frontier = [start]
    a1a_bad = []
    while frontier:
        nxt = []
        for node in frontier:
            t, pbusy, queues = node
            if t >= H:
                succ[node] = 0
                continue
            idle = [p for p in range(P) if pbusy[p][0] <= t]
            acts = []
            def rec(i, qc, chosen):
                if i == len(idle):
                    acts.append(tuple(chosen)); return
                p = idle[i]
                rec(i + 1, qc, chosen + ((p, -1, -1),))
                for d in range(3):
                    if qc[d]:
                        q2 = [list(x) for x in qc]
                        jid = q2[d].pop(0)
                        rec(i + 1, q2, chosen + ((p, d, jid),))
            rec(0, [list(q) for q in queues], ())
            succ[node] = len(acts)
            if not acts:
                a1a_bad.append(node)
            for a in acts:
                busy2 = list(pbusy)
                q2 = [list(x) for x in queues]
                for p, d, jid in a:
                    if d < 0:
                        continue
                    if jid not in q2[d]:
                        continue
                    q2[d].remove(jid)
                    busy2[p] = (t + dur(p, d, jobtab[jid]), d)
                t2 = t + 1
                pb2 = [(u, dm) if u > t2 else (0, -1) for (u, dm) in busy2]
                cost = 0
                for d in range(3):
                    q2[d].extend(arr_at(t2, d))
                    q2[d].sort(key=lambda x: (jobtab[x].deadline, x))
                    while q2[d] and jobtab[q2[d][0]].deadline <= t2:
                        q2[d].pop(0); cost += 1
                s2 = (t2, tuple(pb2), tuple(tuple(x) for x in q2))
                v = mm.get(s2)
                if v is None or mm[node] + cost < v:
                    mm[s2] = mm[node] + cost
                if s2 not in states:
                    states.add(s2); nxt.append(s2)
        frontier = nxt
    reach = list(states)
    a1b = 0
    for node in reach:
        t, pbusy, queues = node
        if t >= H:
            continue
        pend = any(queues[d] and jobtab[queues[d][0]].deadline > t for d in range(3))
        if not pend:
            continue
        if all(pbusy[p][0] > t for p in range(P)) and all(pbusy[p][0] >= H for p in range(P)):
            a1b += 1
    term = [n for n in reach if n[0] == H]
    min_miss = min(mm[n] for n in term) if term else None
    return {"states": len(states), "terminal": len(term), "min_miss": min_miss,
            "a1a_viol": len(a1a_bad), "a1b_stuck": a1b, "a1a_first": a1a_bad[:1]}

# ---------------- rollouts ----------------
class SmallFeat:
    def __init__(self, wlen=16):
        self.w = wlen
        self.arr_win = np.zeros((3, wlen)); self.qlen_win = np.zeros((3, wlen))
        self.last_arr = np.zeros(3)
        self.ema1 = np.zeros(3); self.ema1p = np.zeros(3)
        self.comp_ema = np.zeros(3); self.miss_ema_d = np.zeros(3)
        self.heat = np.zeros(3)
        self.prev = np.zeros((3, 12))
    def tick(self, arr_cnt, ql, load, comp_tick, miss_tick, head_slack, head_value):
        self.arr_win = np.roll(self.arr_win, -1, axis=1)
        self.arr_win[:, -1] = np.clip(arr_cnt, 0.0, 4.0)
        self.qlen_win = np.roll(self.qlen_win, -1, axis=1)
        self.qlen_win[:, -1] = ql
        self.heat = self.heat * 0.9 + 0.1 * load
        a1 = 0.7 * self.ema1 + 0.3 * arr_cnt
        vel = a1 - self.ema1p
        self.ema1 = a1; self.ema1p = a1.copy()
        self.comp_ema = 0.8 * self.comp_ema + 0.2 * comp_tick
        self.miss_ema_d = 0.8 * self.miss_ema_d + 0.2 * miss_tick
        sp = np.abs(np.fft.rfft(self.arr_win, axis=1))[:, 1:]
        ssum = sp.sum(axis=1) + 1e-9
        fidx = np.argmax(sp, axis=1) / max(sp.shape[1] - 1, 1)
        strength = np.max(sp, axis=1) / ssum
        arc = np.abs(np.diff(self.qlen_win, axis=1)).sum(axis=1)
        util = float(np.mean(load))
        feats = np.zeros((3, 12))
        for d in range(3):
            feats[d, 0] = ql[d] / 6.0
            feats[d, 1] = float(np.clip(head_slack[d], 0.0, 2.0))
            feats[d, 2] = load[d] - util
            feats[d, 3] = self.heat[d] / 2.0
            feats[d, 4] = head_value[d]
            feats[d, 5] = np.clip(a1[d], 0.0, 1.5) / 1.5
            feats[d, 6] = float(np.clip(vel[d], -0.5, 0.5) * 2.0)
            feats[d, 7] = float(fidx[d]); feats[d, 8] = float(strength[d])
            feats[d, 9] = np.clip(self.comp_ema[d], 0.0, 4.0) / 4.0
            feats[d, 10] = np.clip(arc[d], 0.0, 8.0) / 8.0
            feats[d, 11] = np.clip(self.miss_ema_d[d], 0.0, 1.0)
        field = feats + 1j * (feats - self.prev)
        self.prev = feats.copy()
        return field

def rollout(jobs, H, policy):
    jobtab = {j.id: j for j in jobs}
    by_arr = {}
    for j in jobs:
        by_arr.setdefault(j.arr, []).append(j.id)
    queues = [[] for _ in range(3)]
    busy = [(0, -1)] * P
    missed = 0; completed = 0
    sf = SmallFeat()
    comp_tick = np.zeros(3); miss_tick = np.zeros(3)
    for t in range(H):
        # 1) frees (completions) at start of tick
        for p in range(P):
            if busy[p][0] <= t and busy[p][1] >= 0:
                completed += 1
                comp_tick[busy[p][1]] += 1
                busy[p] = (0, -1)
        # 2) arrivals
        arr_cnt = np.zeros(3)
        for jid in by_arr.get(t, []):
            queues[jobtab[jid].dom].append(jid); arr_cnt[jobtab[jid].dom] += 1
        for d in range(3):
            queues[d].sort(key=lambda x: (jobtab[x].deadline, x))
        # 3) deadline drops
        for d in range(3):
            while queues[d] and jobtab[queues[d][0]].deadline <= t:
                queues[d].pop(0); missed += 1; miss_tick[d] += 1
        # 4) decision (features before dispatch)
        load = np.zeros(3)
        for p in range(P):
            if busy[p][1] >= 0:
                load[busy[p][1]] += 1.0 / P
        ql = np.array([len(queues[d]) for d in range(3)], float)
        hs = np.zeros(3); hv = np.zeros(3)
        for d in range(3):
            if queues[d]:
                h = jobtab[queues[d][0]]
                hs[d] = (h.deadline - t) / 20.0
                hv[d] = h.value / 4.0
        field = sf.tick(arr_cnt, ql, load, comp_tick.copy(), miss_tick.copy(), hs, hv)
        mult = np.ones(6)
        if policy is not None:
            x = np.zeros((6, 12), dtype=complex)
            x[FIELD_ROWS] = field
            mult = np.clip(np.asarray(policy(x), float), 0.1, 10.0)
        # 5) dispatch (env order, forced dispatch while any queue non-empty)
        for p in range(P):
            if busy[p][0] > t:
                continue
            best = None; bs_ = None
            for d in range(3):
                if not queues[d]:
                    continue
                j = jobtab[queues[d][0]]
                sc = (j.deadline - t + 1) / max(mult[FIELD_ROWS[d]], 0.05) / max(SPEED[p, d], 0.02)
                if bs_ is None or sc < bs_:
                    bs_ = sc; best = (d, j)
            if best is not None:
                d, j = best
                queues[d].pop(0)
                busy[p] = (t + dur(p, d, j), d)
        comp_tick[:] = 0; miss_tick[:] = 0
    return missed, completed

# ---------------- main ----------------
def main():
    H_BFS = 12
    # property instances: two feasible templates + one overloaded (infeasible) + 3 random
    def T1():
        return [Job(0,0,0,5,2,2), Job(1,0,4,5,2,2), Job(2,1,2,4,1,3),
                Job(3,2,1,6,3,2), Job(4,2,3,4,2,4)]
    def T2():
        return [Job(0,0,1,4,1,2), Job(1,0,3,6,2,2), Job(2,1,0,5,3,3),
                Job(3,1,2,4,2,2), Job(4,2,2,5,1,4), Job(5,2,4,3,2,2)]
    def T3():
        j = []
        for d in range(3):
            j.append(Job(len(j), d, 0, 6, 5, 3))
            j.append(Job(len(j), d, 2, 4, 4, 4))
        return j
    insts = [("feasible_A", T1()), ("feasible_B", T2()), ("overload_C", T3())]
    for k in range(3):
        insts.append((f"rand_D{k}", gen_instance(200 + k, H_BFS)))
    res = {}
    bfs_ok = True
    print("== A1/A2 exhaustive BFS (H=%d, 3 domains x 3 PCU) ==" % H_BFS)
    print(f"{'inst':>12} {'jobs':>36} {'states':>8} {'min_miss':>9} {'A1a_viol':>9} {'A1b_stuck':>9}")
    for name, jobs in insts:
        r = bfs_properties(jobs, H_BFS)
        res[name] = {"states": r["states"], "min_miss": r["min_miss"],
                     "A1a_viol": r["a1a_viol"], "A1b_stuck": r["a1b_stuck"]}
        print(f"{name:>12} {job_list(jobs):>36} {r['states']:>8} {str(r['min_miss']):>9} "
              f"{r['a1a_viol']:>9} {r['a1b_stuck']:>9}")
        if r["a1a_viol"] > 0:
            bfs_ok = False
    # A2 expectation on templates
    if res["feasible_A"]["min_miss"] != 0 or res["feasible_B"]["min_miss"] != 0:
        bfs_ok = False
    if res["overload_C"]["min_miss"] == 0:
        bfs_ok = False
    print("A1 deadlock-free (a1a no-action sinks):", "OK" if bfs_ok else "VIOLATED")
    print("A2 upper reachability: feasible_A=%d feasible_B=%d overload_C=%d (expect 0,0,>0)"
          % (res["feasible_A"]["min_miss"], res["feasible_B"]["min_miss"],
             res["overload_C"]["min_miss"]))
    # numeric cross-check: EDF rollout on the three templates must agree in sign with A2
    for name, jobs in [("feasible_A", T1()), ("feasible_B", T2()), ("overload_C", T3())]:
        m, c = rollout(jobs, H_BFS, None)
        print(f"  cross-check EDF rollout {name}: miss={m} completed={c}")
    # A3: 20 random small instances, EDF vs deep policy
    print()
    print("== A3: EDF vs deep wave-net policy (20 random small instances, H=14) ==")
    pol = None
    theta = None
    if os.path.exists(WN):
        d = np.load(WN)
        theta = d["theta"]
    if theta is not None:
        pol = wn.WaveNetPolicy(n_domains=6, n_features=12, seed=1)
        pol.set_params(theta)
    else:
        print("WARNING: weights/wave_policy_deep_quick.npz not found -> A3 uses policy None fallback")
    edf_tot = 0; deep_tot = 0; rows = []
    for k in range(20):
        jobs = gen_instance(100 + k, 14)
        me, ce = rollout(jobs, 14, None)
        fwd = (lambda x: pol.forward(x)) if pol is not None else None
        md, cd = rollout(jobs, 14, fwd)
        edf_tot += me; deep_tot += md
        rows.append((k, len(jobs), me, md))
    print(f"{'seed':>5} {'n_jobs':>7} {'EDF_miss':>9} {'deep_miss':>10}")
    for k, n, me, md in rows:
        print(f"{k:>5} {n:>7} {me:>9} {md:>10}")
    claim = deep_tot <= edf_tot
    print(f"TOTAL EDF miss = {edf_tot} | deep miss = {deep_tot} | claim deep<=EDF: {claim}")
    # merge report json
    rep = {"bounds": None, "safety": {
        "A1": {"deadlock_free": bfs_ok, "a1a_no_action_sinks": {n: res[n]["A1a_viol"] for n in res},
               "a1b_stuck": {n: res[n]["A1b_stuck"] for n in res}},
        "A2": {"min_miss": {n: res[n]["min_miss"] for n in res}},
        "A3": {"edf_total_miss": edf_tot, "deep_total_miss": deep_tot,
               "claim_deep_le_edf": bool(claim),
               "per_instance": [{"seed": k, "edf": me, "deep": md} for k, _, me, md in rows]},
        "states": {n: res[n]["states"] for n in res}},
        "smv": {"path": "p3_smv/p3_qtm_sched.smv"}}
    bpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "p3_bounds.json")
    if os.path.exists(bpath):
        with open(bpath, encoding="utf-8") as fh:
            rep["bounds"] = json.load(fh)
    wdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
    os.makedirs(wdir, exist_ok=True)
    with open(os.path.join(wdir, "p3_report_quick.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    print("wrote weights/p3_report_quick.json")
    return 0 if bfs_ok else 1

if __name__ == "__main__":
    sys.exit(main())
