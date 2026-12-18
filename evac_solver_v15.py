#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evac_solver_v15.py — two-stage multimodal lexicographic solver for the
La Punta (Callao, Peru) evacuation case study.

Level 1 : Intuitionistic Fuzzy TOPSIS prioritization of hazard zones
          (calibrated against Tables S3-S7, the full Level-1 chain S12-S19, and
          the network of Tables 2-3 of the manuscript).
Level 2 : two-stage lexicographic maximum dynamic flow on the
          time-expanded network:
            Stage 1 (pedestrian segments): for each zone, in priority
              order, maximize the number of residents reaching a TEB
              shelter or a district exit before the wave (arrival <= 10).
            Stage 2 (transport corridors): with residual capacities and
              vehicle capacity multiplier kappa on the exit legs,
              maximize the total outflow through E1/E2 up to T = 15.
Water mode (v10): one pre-wave shuttle departure from the marina quay M
  to the safe landing W1 (departure t = 4, crossing 6 min, arrival t = 10),
  slot capacity B x lambda x mu (fleet B = 400 pax default, 20 boats x 20).
  mu = 0 (or B = 0) switches the mode off and reproduces the v9 results
  exactly (regression check).

Corridor activation (v11): in Model A at TW = 10 the stage-2 corridor
  multiplier kappa is structurally inert: only the leg x2->E1 is reachable
  from the zone supplies after the wave (the 5-min post-wave window is
  shorter than the >= 6-min ingress to any other corridor entry), and x2 is
  always fully evacuated in stage 1. Two activation scenarios:
    Scenario H (MODEL_B = False): rescue-horizon extension T in {15..25};
      corridors become reachable for T >= 17 and kappa is active for
      kappa below a scenario-specific saturation level.
    Model B (MODEL_B = True): pre-positioned shuttle buses on the four
      corridor legs, stage 2 only: travel time tau_b = max(1, tau - 2),
      one dispatch every BUS_STEP minutes from t = TW, per-slot capacity
      BUS_V0 x lambda x kappa seats (kappa = buses dispatched per slot).
      MODEL_B = False reproduces Model A exactly.
        Corridor activation (v11) continues; v14: baseline regression is
  the water-free network (WATER_B = 0 by default): Table 3 / S1 / S2 reproduce
  manuscript v25 byte-for-byte.
  v15 (current): adds benchmark_truelex() - the LP benchmark of committed
  routing against fully adaptive rerouting (classical lexicographic dynamic
  flow), outputs Table_S20.csv for Supplementary Table S20. All v14
  regressions are untouched. Water (Scenario W), Scenario H and Model B are
  isolated sweeps - global state is saved/restored around each block, so no
  sweep parameter leaks into later tables (fix of the v11 run order).
  The mu x kappa matrix is computed with WATER_B = 400 explicitly restored.

Run:  python evac_solver_v15.py
Outputs:
  calibration_report.txt    Level-1 checks + Level-2 control summary
  Table4_recomputed.csv     Table 4 (per order, per zone)
  Table_S1_recomputed.csv   lambda-sensitivity series (0.6 .. 1.4)
  Table_S2_new.csv          path decomposition (Fuzzy-TOPSIS order)
  Table_Water_B.csv         water-mode fleet sweep B = 0..800 (mu = 1)
  Table_water_mu_kappa.csv  mu x kappa matrix (pre-wave / T = 15 totals)
  Fig_8.png                 Fig. 8 (main text): water-free baseline network
  Fig_S1_water.png          Fig. S1 (Supplementary): water shuttle shown in blue
  Table_S20.csv             committed routing vs adaptive rerouting benchmark
                            (sequential LP lexicographic optimization with
                            full adaptive rerouting; checks that the true-lex
                            aggregate equals simultaneous evacuation at every
                            order x capacity combination)
  Fig_kappa_activation.png  corridor activation (Scenario H / Model B)
  Table_S12..S19_*.csv      Level-1 processing chain (Supplementary Tables v20)
"""
import math, csv
from collections import deque, defaultdict

INF = float('inf'); BIG = 1e7

# ============================= Level 1: IF-TOPSIS =============================
DM_SCALE = {'VL':(0.20,0.70),'L':(0.30,0.65),'ML':(0.40,0.55),'M':(0.45,0.45),
            'MI':(0.60,0.30),'I':(0.75,0.20),'VI':(0.85,0.10)}
CR_SCALE = {'VP':(0.15,0.80),'P':(0.25,0.65),'MF':(0.40,0.50),'F':(0.50,0.40),
            'MI':(0.65,0.25),'I':(0.80,0.15),'VI':(0.90,0.05)}
AL_SCALE = {'VL':(0.05,0.90),'L':(0.25,0.70),'ML':(0.40,0.60),'M':(0.50,0.50),
            'MG':(0.65,0.25),'G':(0.90,0.05),'VG':(1.00,0.00)}
DM_LING  = ['I','VI','MI','M']
CRIT_LING = [['MF','F','MI','I','I'],['VI','I','MI','MI','VI'],
             ['P','P','VP','MF','MF'],['F','P','MF','VP','P']]
DM_MAT = [
 ['M','ML','L','VG','L'],['VL','L','VG','MG','G'],['G','G','ML','VL','L'],['M','MG','L','L','G'],
 ['MG','L','L','G','G'],['ML','ML','G','MG','M'],['M','M','MG','VL','ML'],['M','G','VL','ML','VG'],
 ['G','L','M','MG','M'],['L','L','VG','G','G'],['MG','VG','M','ML','M'],['MG','VG','M','M','MG'],
 ['M','M','MG','G','ML'],['M','G','M','M','ML'],['G','G','ML','VL','L'],['VG','L','M','MG','ML']]
ALTS = ['A1','A2','A3','A4']; CRIT = ['C1','C2','C3','C4','C5']; COST = frozenset(['C2','C4'])

def ifn(mu, nu): return (mu, nu, 1.0-mu-nu)
def ifwa(pairs):
    m = n = 1.0
    for a, w in pairs: m *= (1.0-a[0])**w; n *= a[1]**w
    mu = 1.0-m; return (mu, n, 1.0-mu-n)
def ifwg(a, w):
    mu, nu, _ = a; wm, wn, _ = w
    m2, n2 = mu*wm, nu+wn-nu*wn; return (m2, n2, 1.0-m2-n2)

def level1():
    raw = [mu/(mu+nu) for mu, nu in (DM_SCALE[t] for t in DM_LING)]
    wexp = [r/sum(raw) for r in raw]
    W = [ifwa([(ifn(*CR_SCALE[CRIT_LING[k][j]]), wexp[k]) for k in range(4)]) for j in range(5)]
    R = [[ifwa([(ifn(*AL_SCALE[DM_MAT[4*k+i][j]]), wexp[k]) for k in range(4)])
          for j in range(5)] for i in range(4)]
    X = [[ifwg(R[i][j], W[j]) for j in range(5)] for i in range(4)]
    fpis, fnis = [], []
    for j in range(5):
        mus = [X[i][j][0] for i in range(4)]; nus = [X[i][j][1] for i in range(4)]
        if CRIT[j] not in COST:
            fpis.append((max(mus), min(nus), max(0.0, 1-max(mus)-min(nus))))
            fnis.append((min(mus), max(nus), max(0.0, 1-min(mus)-max(nus))))
        else:
            fpis.append((min(mus), max(nus), max(0.0, 1-min(mus)-max(nus))))
            fnis.append((max(mus), min(nus), max(0.0, 1-max(mus)-min(nus))))
    def rms(a_list, b_list):
        return math.sqrt(sum(((a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2)/2.0
                             for a, b in zip(a_list, b_list))/len(a_list))
    dplus  = [rms(X[i], fpis) for i in range(4)]
    dminus = [rms(X[i], fnis) for i in range(4)]
    Dp = [dplus[i]**2 + (1.0-dminus[i])**2 for i in range(4)]   # formulas (7)-(8)
    Dm = [(1.0-dplus[i])**2 + dminus[i]**2 for i in range(4)]
    Splus  = [min(Dp)/v for v in Dp]
    Sminus = [v/max(Dm) for v in Dm]
    def order(vals, asc=False):
        idx = sorted(range(4), key=lambda k: (vals[k] if asc else -vals[k]))
        return '>'.join(ALTS[i] for i in idx)
    topsis = [dminus[i]/(dplus[i]+dminus[i]) for i in range(4)]
    s4 = {}
    for case in range(11):
        wp, wm = 1.0-case*0.1, case*0.1
        s4[case] = order([wp*Sminus[i]+wm*Splus[i] for i in range(4)])
    s6 = {lam: [dminus[i]-lam*dplus[i] for i in range(4)] for lam in (0.5,1,2,3)}
    c1 = lambda om: [om*dminus[i]+(1-om)*dplus[i] for i in range(4)]
    c2 = lambda om: [om*dminus[i]-(1-om)*dplus[i] for i in range(4)]
    c3 = lambda om: [om*dminus[i]/((1-om)*dplus[i]+om*dminus[i]) for i in range(4)]
    c4 = lambda om: [om*(1.0/Dp[i])+(1-om)*(1.0/Dm[i]) for i in range(4)]
    s7 = {}
    for case in range(11):
        om = 1.0-case*0.1
        s7[case] = dict(C1=order(c1(om)), C2=order(c2(om)),
                        C3=order(c3(om)), C4=order(c4(om)))
    return dict(wexp=wexp, W=W, R=R, X=X, dplus=dplus, dminus=dminus, Dp=Dp, Dm=Dm,
                Splus=Splus, Sminus=Sminus, topsis=topsis, s4=s4, s6=s6, s7=s7,
                fpis=fpis, fnis=fnis, order=order)


def calibration_report():
    L = level1()
    reps = [
        ('expert weights',      [round(w,3) for w in L['wexp']],  [0.277,0.314,0.234,0.175]),
        ('criteria mu',         [round(w[0],3) for w in L['W']],  [0.651,0.557,0.527,0.603,0.738]),
        ('R[A1][C1]',           [round(x,3) for x in L['R'][0][0]], [0.693,0.235,0.072]),
        ('d+ (S3)',             [round(v,3) for v in L['dplus']], [0.314,0.292,0.308,0.261]),
        ('d- (S3)',             [round(v,3) for v in L['dminus']], [0.248,0.271,0.295,0.343]),
        ('D+ (S3)',             [round(v,3) for v in L['Dp']],    [0.665,0.617,0.592,0.500]),
        ('D- (S3)',             [round(v,3) for v in L['Dm']],    [0.532,0.575,0.566,0.664]),
        ('closeness (S5)',      [round(v,3) for v in L['topsis']], [0.441,0.481,0.489,0.568]),
    ]
    out = ['=== Level 1 calibration (IF-TOPSIS) ===']
    for name, comp, ref in reps:
        ok = all(abs(c-r) <= 0.006 for c, r in zip(comp, ref)) and len(comp)==len(ref)
        out.append(f'{name:18s} computed={comp}  ref={ref}  {"OK" if ok else "MISMATCH"}')
    out.append('')
    out.append('S4 ranking pattern (cases 0-2 pessimistic / 3-10):')
    for c in range(11): out.append(f'  case {c}: {L["s4"][c]}')
    out.append('')
    out.append('S7 ranking patterns (C1..C4), cases 0..10:')
    for c in range(11): out.append(f'  case {c}: {L["s7"][c]}')
    out.append('')
    out.append('=== Level 2 sanity ceilings ===')
    out.append('x4 pre-wave ceiling (x4->i1 5x100 + x4->i2 6x110) = 1160')
    out.append('TEB intake ceiling by t<=10: d1<=1200, d2<=900, d3<=990 (sum 3090)')
    return '\n'.join(out)


# ==================== Level 2: two-stage multimodal lexicographic flow ====================
ARCS = [('x1','i1',120,3),('x1','x4',100,4),('x2','i2',90,5),('x2','i3',90,2),
        ('x2','d2',120,3),('x2','E1',90,4),('x3','x2',130,4),('x3','i2',80,5),
        ('x4','i1',100,4),('x4','i2',110,3),('i1','d1',100,2),('i2','d1',90,2),
        ('i2','d2',80,2),('i2','i4',90,2),('i2','E2',120,3),('i3','d2',120,3),
        ('i3','d3',100,3),('i3','E1',100,4),('i4','d3',110,2),('i4','E2',120,3),
        ('x1','M',100,4),('x2','M',90,4)]
POP  = {'x1':900,'x2':1100,'x3':800,'x4':1300}
SHEL = {'d1':(1200,140),'d2':(900,100),'d3':(1000,110)}
EXITC= {'E1':300,'E2':300}
T, TW = 15, 10
CORRIDOR = {('x2','E1'),('i3','E1'),('i2','E2'),('i4','E2')}
# ---- Model B: pre-positioned shuttle buses on corridor legs (stage 2) ----
MODEL_B = False      # False -> Model A exactly (v9/v10 regression)
BUS_V0  = 60         # seats per departure slot (= one bus), scaled by kappa
BUS_STEP = 2         # dispatch every 2 minutes from t = TW

# ---- water mode (v10): pre-wave shuttle across the bay ----
WATER_DEP_T = 4      # single useful departure slot (approach tau = 4 min)
WATER_TAU   = 6      # crossing time M -> W1, arrival t = 10 <= TW
WATER_B     = 0      # total fleet capacity, persons (0 = water mode OFF;
                          # Scenario W runs restore it explicitly, baseline stays water-free)
ZONES = list(POP); INTS = ['i1','i2','i3','i4']

class Dinic:
    def __init__(self): self.g = defaultdict(list)
    def add(self, u, v, cap):
        self.g[u].append([v, cap, len(self.g[v])])
        self.g[v].append([u, 0.0, len(self.g[u])-1])
        return len(self.g[u])-1
    def maxflow(self, s, t):
        total = 0.0
        while True:
            lvl = {s:0}; q = deque([s])
            while q:
                u = q.popleft()
                for e in self.g[u]:
                    if e[1] > 1e-9 and e[0] not in lvl:
                        lvl[e[0]] = lvl[u]+1; q.append(e[0])
            if t not in lvl: return total
            it = defaultdict(int)
            def dfs(u, f):
                if u == t: return f
                while it[u] < len(self.g[u]):
                    e = self.g[u][it[u]]
                    if e[1] > 1e-9 and lvl.get(e[0], -2) == lvl[u]+1:
                        d = dfs(e[0], min(f, e[1]))
                        if d > 1e-9:
                            e[1] -= d; self.g[e[0]][e[2]][1] += d; return d
                    it[u] += 1
                return 0.0
            while True:
                f = dfs(s, INF)
                if f <= 1e-9: break
                total += f

def build(lam=1.0, mu=1.0):
    """Single time-expanded supernetwork (t = 0..15). Stage masks applied later:
    stage 1 admits arrivals at TEB/exits only by t <= TW; stage 2 opens the
    whole horizon (Model A: TEB intake stays open after the wave).
    Water mode: shuttle slot M(t=4) -> W1(t=10), capacity B*lam*mu; the W1
    gate drains into D10 (pre-wave only). Post-wave water operations are
    impossible (debris / wave impact), so stage 2 never uses the water mode."""
    nid, nodes, edges = {}, [], []
    def node(k):
        if k not in nid: nid[k] = len(nodes); nodes.append(k)
        return nid[k]
    for v in ZONES+INTS+['M']+list(SHEL)+list(EXITC)+['W1']:
        for t in range(T+1): node((v,t))
    for d in SHEL:
        for t in range(T+1): node((d+'_hold',t))
    D10, D15 = node(('D10',)), node(('D15',))
    def add(u, v, cap, tag): edges.append([u, v, cap, tag])
    for (u,v,c,tt) in ARCS:
        for t in range(T+1-tt):
            add(node((u,t)), node((v,t+tt)), c*lam, ('trav',u,v,tt))
    for v in ZONES+INTS+['M']+list(SHEL)+list(EXITC)+['W1']:
        for t in range(T): add(node((v,t)), node((v,t+1)), BIG, ('wait',v))
    for d,(cap,rate) in SHEL.items():
        for t in range(T+1): add(node((d,t)), node((d+'_hold',t)), rate*lam, ('intake',d,t))
        for t in range(T): add(node((d+'_hold',t)), node((d+'_hold',t+1)), cap, ('hold',d))
        add(node((d+'_hold',T)), D10, BIG, ('drain',d))
    for e,c in EXITC.items():
        for t in range(T+1):
            add(node((e,t)), D10 if t <= TW else D15, c*lam, ('gate',e,t))
    # water shuttle: single pre-wave departure slot; W1 landing gate
    if WATER_B > 0 and mu > 0:
        add(node(('M',WATER_DEP_T)), node(('W1',WATER_DEP_T+WATER_TAU)),
            WATER_B*lam*mu, ('wslot',WATER_DEP_T))
    if MODEL_B:
        for (u,v,c,tt) in ARCS:
            if (u,v) in CORRIDOR:
                tb = max(1, tt-2)          # vehicle speed on the corridor leg
                for dep in range(TW, T-tb+1, BUS_STEP):
                    if dep+tb <= T:
                        add(node((u,dep)), node((v,dep+tb)), BUS_V0*lam, ('bus',u,v))
    for tt in range(T+1):
        add(node(('W1',tt)), D10 if tt <= TW else D15, BIG, ('gate','W1',tt))
    node(('S',))
    return nid, nodes, edges, D10, D15

def stage1_mask(tag):
    if tag[0] == 'bus': return False       # buses: stage 2 only
    if tag[0] == 'intake': return tag[2] <= TW
    if tag[0] == 'gate':   return tag[2] <= TW
    return True

def corridor_cap(edge, kappa):
    u, v, cap, tag = edge
    if tag[0] == 'wslot': return 0.0   # water mode: pre-wave only
    if tag[0] == 'bus':   return cap*kappa
    if tag[0] == 'trav' and (tag[1],tag[2]) in CORRIDOR: return cap*kappa
    return cap

def run_maxflow(nid, edges, D, caps, supplies, extra=()):
    """Fresh Dinic with forward residual only: earlier-stage flows are frozen
    (cannot be cancelled backward). supplies: {node_key: quantity};
    extra: (u, v, cap) arcs added inside the Dinic (e.g. D10 -> D15)."""
    gr = Dinic(); h = []
    for i,(u,v,cap,tag) in enumerate(edges):
        c = caps[i]
        h.append((gr.add(u, v, c) if c > 1e-9 else None, i))
    S = nid[('S',)]
    for u, v, c in extra:
        if c > 1e-9: gr.add(u, v, c)
    for key, q in supplies.items():
        if q > 1e-9: gr.add(S, nid[key], q)
    val = gr.maxflow(S, D)
    fk = {}
    for (eid,i) in h:
        if eid is None: continue
        u, v, cap, tag = edges[i]
        fk[i] = caps[i] - gr.g[u][eid][1]
    return val, fk

def _saved_of(runs, src, edges, horizon):
    tot = 0.0
    for (s, fk) in runs:
        if s != src: continue
        for i, f in fk.items():
            if f <= 1e-9: continue
            tag = edges[i][3]
            if tag[0] == 'intake' and tag[2] <= horizon: tot += f
            elif tag[0] == 'gate' and tag[2] <= horizon: tot += f
    return tot

def saved_curve(runs, edges, tmax):
    c = [0.0]*(tmax+1)
    for (s, fk) in runs:
        for i, f in fk.items():
            if f <= 1e-9: continue
            tag = edges[i][3]
            if tag[0] in ('intake','gate') and tag[2] <= tmax: c[tag[2]] += f
    out, acc = [], 0.0
    for v in c: acc += v; out.append(acc)
    return out

def stage2_run(nid, nodes, edges, D10, D15, used, saved10, kappa):
    c2 = []
    for i in range(len(edges)):
        if edges[i][3][0] == 'supply':          # zone turn is over by t = TW
            c2.append(0.0)
        else:
            c2.append(corridor_cap(edges[i], kappa))
    caps2 = [max(c2[i]-used[i], 0.0) for i in range(len(edges))]
    remaining = {z: POP[z]-saved10.get(z, 0.0) for z in ZONES}
    supplies = {(z, TW): q for z, q in remaining.items()}
    val2, fk2 = run_maxflow(nid, edges, D15, caps2, supplies,
                            extra=[(D10, D15, BIG)])
    return val2, fk2, remaining

def lex_solve(order, lam=1.0, kappa=1.0, mu=1.0):
    nid, nodes, edges, D10, D15 = build(lam, mu)
    c1 = [e[2] if stage1_mask(e[3]) else 0.0 for e in edges]
    used = [0.0]*len(edges); runs = []; vals = []
    for src in order:
        caps = [max(c1[i]-used[i], 0.0) for i in range(len(edges))]
        val, fk = run_maxflow(nid, edges, D10, caps, {(src,0): POP[src]})
        vals.append(val); runs.append((src, fk))
        used = [used[i]+fk.get(i,0.0) for i in range(len(edges))]
    saved10 = {z: _saved_of(runs, z, edges, TW) for z in ZONES}
    val2, fk2, remaining = stage2_run(nid, nodes, edges, D10, D15, used, saved10, kappa)
    return dict(nid=nid, nodes=nodes, edges=edges, D10=D10, D15=D15,
                runs=runs, vals=vals, val2=val2, runs2=fk2, saved10=saved10,
                remaining=remaining,
                used=[used[i]+fk2.get(i,0.0) for i in range(len(edges))],
                order=order, lam=lam, kappa=kappa, mu=mu)

def simultaneous_solve(lam=1.0, kappa=1.0, mu=1.0):
    nid, nodes, edges, D10, D15 = build(lam, mu)
    c1 = [e[2] if stage1_mask(e[3]) else 0.0 for e in edges]
    # supply arcs become part of the edge list so path decomposition can
    # attribute flow to zones (fixes the former 'ALL' attribution bug)
    S0 = nid[('S',)]
    edges = edges + [[S0, nid[(z,0)], POP[z], ('supply', z)] for z in ZONES]
    c1 = c1 + [POP[z] for z in ZONES]
    val, fk = run_maxflow(nid, edges, D10, c1, {})
    vals = [val]
    per_zone = defaultdict(lambda: defaultdict(float))
    for (flow, chain) in decompose(nid, nodes, edges, fk, ('S',), D10):
        z = nodes[edges[chain[0]][1]][0]
        for i in chain: per_zone[z][i] += flow
    runs = [(z, dict(per_zone[z])) for z in ZONES]
    saved10 = {z: _saved_of(runs, z, edges, TW) for z in ZONES}
    used = [fk.get(i,0.0) for i in range(len(edges))]
    val2, fk2, remaining = stage2_run(nid, nodes, edges, D10, D15, used, saved10, kappa)
    return dict(nid=nid, nodes=nodes, edges=edges, D10=D10, D15=D15,
                runs=runs, vals=vals, val2=val2, runs2=fk2, saved10=saved10,
                remaining=remaining,
                used=[used[i]+fk2.get(i,0.0) for i in range(len(edges))],
                order=tuple(ZONES), lam=lam, kappa=kappa, mu=mu)

# ---------------- path decomposition (per-zone attribution) ----------------
def decompose(nid, nodes, edges, fk, start_key, D):
    f = {i: v for i, v in fk.items() if v > 1e-9}
    paths = []
    while True:
        start = nid[start_key]
        par = {start: None}; q = deque([start]); hit = None
        while q and hit is None:
            u = q.popleft()
            for i, (uu, vv, cap, tag) in enumerate(edges):
                if uu == u and f.get(i, 0.0) > 1e-9 and vv not in par:
                    par[vv] = i; q.append(vv)
                    if vv == D: hit = i; break
        if hit is None: break
        chain, v, mn = [], D, INF
        while par[v] is not None:
            i = par[v]; chain.append(i); mn = min(mn, f[i]); v = edges[i][0]
        for i in chain: f[i] -= mn
        paths.append((mn, list(reversed(chain))))
    return paths

def table_s2(res, order_name='Fuzzy-TOPSIS'):
    """Stage-1 path decomposition for one priority order."""
    TT  = {(u,v): tt for (u,v,c,tt) in ARCS}
    CAP = {(u,v): c  for (u,v,c,tt) in ARCS}
    agg = defaultdict(float)
    for (src, fk) in res['runs']:
        for (flow, chain) in decompose(res['nid'], res['nodes'], res['edges'],
                                       fk, (src,0), res['D10']):
            static, dep, arr, mech = [], None, None, None
            for i in chain:
                u, v, cap, tag = res['edges'][i]
                if tag[0] == 'trav':
                    static.append((tag[1],tag[2]))
                    if dep is None: dep = res['nodes'][u][1]
                elif tag[0] == 'intake':
                    if arr is None: arr, mech = tag[2], tag[1]
                elif tag[0] == 'gate':
                    if arr is None: arr, mech = res['nodes'][u][1], tag[1]
            if not static: continue
            agg[(src, tuple(static), dep, arr, mech)] += flow
    rows, pid = [], 1
    for (src, static, dep, arr, mech), flow in sorted(agg.items(),
            key=lambda kv: (ZONES.index(kv[0][0]), kv[0][2] or 0, kv[0][3] or 0)):
        rows.append((f'P{pid}', src, ' > '.join(f'{u}>{v}' for u,v in static),
                     min(CAP[a] for a in static), dep, arr, mech, round(flow,1)))
        pid += 1
    return rows

def water_flow(res):
    """Total persons carried by the water shuttle slot (pre-wave)."""
    tot = 0.0
    for i,(u,v,cap,tag) in enumerate(res['edges']):
        if tag[0] == 'wslot': tot += res['used'][i]
    return tot

# ==================== outputs ====================
def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh); w.writerow(header)
        for r in rows: w.writerow(r)

def dump_level1(outdir='.'):
    """Dump the complete Level-1 (IF-TOPSIS) numerical processing chain as
    Tables S12-S19 of Supplementary Tables v20: linguistic scales, expert
    weights, aggregated criteria weights W, raw expert matrices, the group
    decision matrix R, the weighted matrix X, FPIS/FNIS, and the relative
    separation weights S+/S-. Full precision, no intermediate rounding."""
    L = level1()
    f3 = lambda v: round(v, 3)
    ifs = lambda t: '(%0.3f, %0.3f, %0.3f)' % (t[0], t[1], max(0.0, t[2]))

    # --- Table S12: linguistic scales -> intuitionistic fuzzy numbers ---
    sc = [('DM importance', s, '%0.2f, %0.2f' % DM_SCALE[s]) for s in DM_SCALE]
    sc += [('Criteria importance', s, '%0.2f, %0.2f' % CR_SCALE[s]) for s in CR_SCALE]
    sc += [('Alternative rating', s, '%0.2f, %0.2f' % AL_SCALE[s]) for s in AL_SCALE]
    write_csv(outdir + '/Table_S12_linguistic_scales.csv',
              ['Scale', 'Label', 'Meaning', 'IFN (mu, nu)'], sc)

    # --- Table S13: expert importance ratings and weights ---
    tot = sum(mu/(mu+nu) for mu, nu in (DM_SCALE[s] for s in DM_LING))
    rows13 = []
    for k, s in enumerate(DM_LING):
        mu, nu = DM_SCALE[s]; sc0 = mu/(mu+nu); w = sc0/tot
        rows13.append(['DM%d' % (k+1), s, ifs(ifn(mu, nu)), round(sc0, 3), round(w, 4)])
    rows13.append(['sum/normalization', '', '', round(tot, 3), 1.0])
    write_csv(outdir + '/Table_S13_expert_weights.csv',
              ['Expert', 'Linguistic importance', 'IFN (mu, nu, pi)',
               'Score mu/(mu+nu)', 'Weight w'], rows13)

    # --- Table S14: aggregated criteria weights W (IFWA over experts) ---
    rows14 = []
    for j, c in enumerate(CRIT):
        rows14.append([c, 'benefit' if c not in COST else 'cost',
                       ifs(L['W'][j]), f3(L['W'][j][0]), f3(L['W'][j][1]),
                       f3(max(0.0, L['W'][j][2]))])
    write_csv(outdir + '/Table_S14_criteria_weights.csv',
              ['Criterion', 'Type', 'Aggregated IFN (mu, nu, pi)', 'mu', 'nu', 'pi'], rows14)

    # --- Table S15: raw linguistic expert matrices (4 experts x 4 zones x 5 criteria) ---
    rows15 = []
    for k in range(4):
        for i, a in enumerate(ALTS):
            for j, c in enumerate(CRIT):
                s = DM_MAT[4*k+i][j]; mu, nu = AL_SCALE[s]
                rows15.append(['DM%d' % (k+1), DM_LING[k], a, c, s,
                               '%0.2f, %0.2f' % (mu, nu)])
    write_csv(outdir + '/Table_S15_expert_matrices.csv',
              ['Expert', 'DM importance', 'Alternative', 'Criterion',
               'Linguistic rating', 'IFN (mu, nu)'], rows15)

    # --- Table S16: group decision matrix R (IFWA over experts) ---
    rows16 = []
    for i, a in enumerate(ALTS):
        rows16.append([a] + [ifs(L['R'][i][j]) for j in range(5)])
    write_csv(outdir + '/Table_S16_group_matrix_R.csv',
              ['Alternative'] + CRIT, rows16)

    # --- Table S17: weighted matrix X = R (x) W (IFWG elementwise) ---
    rows17 = []
    for i, a in enumerate(ALTS):
        rows17.append([a] + [ifs(L['X'][i][j]) for j in range(5)])
    write_csv(outdir + '/Table_S17_weighted_matrix_X.csv',
              ['Alternative'] + CRIT, rows17)

    # --- Table S18: FPIS / FNIS ---
    rows18 = []
    for j, c in enumerate(CRIT):
        rows18.append([c, 'benefit' if c not in COST else 'cost',
                       ifs(L['fpis'][j]), ifs(L['fnis'][j])])
    write_csv(outdir + '/Table_S18_fpis_fnis.csv',
              ['Criterion', 'Type', 'FPIS (mu, nu, pi)', 'FNIS (mu, nu, pi)'], rows18)

    # --- Table S19: relative separation weights S+ / S- ---
    rows19 = []
    for i, a in enumerate(ALTS):
        rows19.append([a, f3(L['Dp'][i]), f3(L['Dm'][i]),
                       f3(L['Splus'][i]), f3(L['Sminus'][i])])
    write_csv(outdir + '/Table_S19_separation_weights.csv',
              ['Alternative', 'D+ (to best point)', 'D- (to worst point)',
               'S+ = min(D+)/D+', 'S- = D-/max(D-)'], rows19)

    print('Level-1 chain dumped: Tables S12-S19 (8 CSV files)')
    return L


def table3_csv(mu=1.0):
    orders = {'Fuzzy-TOPSIS': ('x4','x2','x3','x1'),
              'Naive':        ('x2','x3','x1','x4'),
              'Reverse':      ('x1','x2','x3','x4')}
    rows = []
    for name, od in orders.items():
        res = lex_solve(od, mu=mu)
        s10 = {z: round(res['saved10'][z]) for z in ZONES}
        tot10 = sum(s10.values()); tot15 = tot10 + round(res['val2'])
        rows.append([name, ' > '.join(od), tot10, round(100*tot10/4100, 1),
                     *[s10[z] for z in ZONES],
                     *[round(100*s10[z]/POP[z], 1) for z in ZONES], tot15])
    res = simultaneous_solve(mu=mu)
    s10 = {z: round(res['saved10'][z]) for z in ZONES}
    tot10 = sum(s10.values()); tot15 = tot10 + round(res['val2'])
    rows.append(['Simultaneous', 'none', tot10, round(100*tot10/4100, 1),
                 *[s10[z] for z in ZONES],
                 *[round(100*s10[z]/POP[z], 1) for z in ZONES], tot15])
    return rows

def table_s1_csv(mu=1.0):
    rows = []
    for k in range(9):
        lam = round(0.6 + 0.1*k, 1)
        res = lex_solve(('x4','x2','x3','x1'), lam=lam, mu=mu)
        s10 = sum(round(res['saved10'][z]) for z in ZONES)
        tot15 = s10 + round(res['val2'])
        rows.append([lam, s10, tot15, round(100*s10/4100, 1)])
    return rows

def fig8(path='Fig_8.png', mu=1.0):
    water = (WATER_B > 0 and mu > 0)   # True -> Fig. S1 (water shuttle in blue);
                                       # False -> water-free Fig. 8: no M, no W1
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(19, 6))
    POS = {'x1':(0.0,0.8),'x2':(0.2,0.2),'x3':(0.55,0.0),'x4':(0.75,0.75),
           'i1':(0.35,0.65),'i2':(0.5,0.45),'i3':(0.65,0.25),'i4':(0.8,0.4),
           'd1':(0.5,0.9),'d2':(0.75,0.6),'d3':(0.95,0.3),'E1':(0.84,0.09),'E2':(1.0,0.55),
           'M':(0.06,0.47),'W1':(-0.09,0.36)}
    # ---- Panel A ----
    ax = axs[0]
    res = lex_solve(('x4','x2','x3','x1'), mu=mu)
    per_src = defaultdict(float); tot = defaultdict(float)
    for i, f in res['runs2'].items(): tot[i] += f
    for (s, fk) in res['runs']:
        for i, f in fk.items():
            per_src[i] += f; tot[i] += f
    chan_color = {'x4':'tab:red','x2':'tab:orange','x3':'tab:green','x1':'tab:gray'}
    seen = set()
    for i,(u,v,cap,tag) in enumerate(res['edges']):
        if tag[0] != 'trav': continue
        key = (tag[1],tag[2])
        if key in seen: continue
        seen.add(key)
        best, dom = 0.0, None
        for (s, fk) in res['runs']:
            if fk.get(i,0.0) > best: best, dom = fk.get(i,0.0), s
        if key in CORRIDOR:
            col = 'purple'      # stage-2 transport corridor — always purple
        else:
            col = chan_color.get(dom, 'lightgray')
        lw = 1 + min(tot[i]/300.0, 6)
        uu, vv = res['nodes'][u][0], res['nodes'][v][0]
        if not water and (uu in ('M', 'W1') or vv in ('M', 'W1')):
            continue   # marina/landing nodes are absent from the water-free Fig. 8
        pu, pv = POS[uu], POS[vv]
        ax.annotate('', xy=pv, xytext=pu, arrowprops=dict(arrowstyle='-|>', color=col, lw=lw))
        mx, my = (pu[0]+pv[0])/2, (pu[1]+pv[1])/2
        ddx, ddy = pv[0]-pu[0], pv[1]-pu[1]
        L = max(math.hypot(ddx, ddy), 1e-9)
        nx, ny = -ddy/L, ddx/L
        if ny < 0: nx, ny = -nx, -ny   # label always above the line
        ax.text(mx + 0.032*nx, my + 0.032*ny, f'{cap} | {round(tot[i])}',
                fontsize=8.5, ha='center', va='center', color='#222222',
                bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.75))
    # water shuttle slot (M -> W1), drawn in blue
    for i,(u,v,cap,tag) in enumerate(res['edges']):
        if tag[0] != 'wslot': continue
        pu, pv = POS[res['nodes'][u][0]], POS[res['nodes'][v][0]]
        ax.annotate('', xy=pv, xytext=pu,
                    arrowprops=dict(arrowstyle='-|>', color='tab:blue',
                                    lw=1 + min(tot[i]/300.0, 6)))
        mx, my = (pu[0]+pv[0])/2, (pu[1]+pv[1])/2
        ax.text(mx, my + 0.036, f'{round(cap)} | {round(tot[i])}',
                fontsize=8.5, ha='center', va='center', color='#1f4e79',
                bbox=dict(boxstyle='round,pad=0.10', fc='white', ec='none', alpha=0.75))
    for v, p in POS.items():
        if v in ('M', 'W1') and not water:
            continue   # water-mode-only nodes are absent from the water-free Fig. 8
        if v in ZONES:
            ax.plot(*p, 's', ms=15, color='tab:blue')
            ax.text(p[0], p[1]+0.058, f'{v}\n{POP[v]}', ha='center', fontsize=12, fontweight='bold')
        elif v in SHEL:
            ax.plot(*p, 's', ms=15, color='seagreen')
            ax.text(p[0], p[1]+0.058, v, ha='center', fontsize=12, fontweight='bold')
        elif v in EXITC:
            ax.plot(*p, '^', ms=15, color='navy')
            if v == 'E1':
                ax.text(p[0], p[1]-0.062, v, ha='center', va='top', fontsize=12, fontweight='bold')
            else:
                ax.text(p[0], p[1]+0.058, v, ha='center', fontsize=12, fontweight='bold')
        elif v == 'W1':
            ax.plot(*p, '^', ms=15, color='tab:blue')
            ax.text(p[0], p[1]+0.058, 'W1', ha='center', fontsize=12, fontweight='bold')
        else:
            ax.plot(*p, 'o', ms=10, color='dimgray')
            ax.text(p[0], p[1]+0.048, v, ha='center', fontsize=11)
    ttl = ('A. Evacuation network: capacity | actual flow\n'
           '(channels: x4 red, x2 orange, x3 green, x1 gray;\n'
           'stage-2 transport corridors purple')
    if water:
        ttl += '; water shuttle blue'
    ttl += ')'
    ax.set_title(ttl, fontsize=14)
    ax.set_xlim(-0.18, 1.1); ax.set_ylim(-0.1, 1.05); ax.axis('off')
    # ---- Panel B ----
    ax = axs[1]
    scen = [('Fuzzy-TOPSIS', ('x4','x2','x3','x1')), ('Naive', ('x2','x3','x1','x4')),
            ('Reverse', ('x1','x2','x3','x4'))]
    for name, od in scen:
        r = lex_solve(od, mu=mu)
        ax.plot(range(TW+1), saved_curve(r['runs'], r['edges'], TW),
                marker='o', ms=5, lw=1.8, label=name)
    r = simultaneous_solve(mu=mu)
    ax.plot(range(TW+1), saved_curve(r['runs'], r['edges'], TW),
            marker='s', ms=5, lw=1.8, ls='--', label='Simultaneous')
    ax.axvline(TW, ls=':', color='crimson')
    ax.text(TW+0.15, 200, ' wave arrival', color='crimson', fontsize=12)
    ax.set_xlabel('time (min)', fontsize=13); ax.set_ylabel('cumulative saved', fontsize=13)
    ax.set_title('B. Cumulative saved before wave', fontsize=14)
    ax.legend(fontsize=11); ax.tick_params(labelsize=11)
    # ---- Panel C ----
    ax = axs[2]
    lams = [round(0.6+0.1*k,1) for k in range(9)]
    for name, od in scen:
        vals = []
        for lam in lams:
            r = lex_solve(od, lam=lam, mu=mu)
            vals.append(sum(round(r['saved10'][z]) for z in ZONES))
        ax.plot(lams, vals, marker='o', ms=6, lw=1.8, label=name)
    vals = []
    for lam in lams:
        r = simultaneous_solve(lam=lam, mu=mu)
        vals.append(sum(round(r['saved10'][z]) for z in ZONES))
    ax.plot(lams, vals, marker='s', ms=6, lw=1.8, ls='--', label='Simultaneous')
    ax.axvline(1.0, ls='--', color='gray', lw=1)
    ax.set_xlabel('capacity multiplier lambda', fontsize=13)
    ax.set_ylabel('saved before wave', fontsize=13)
    ax.set_title('C. Priority advantage across lambda', fontsize=14)
    ax.legend(fontsize=11); ax.tick_params(labelsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=300)
    print('fig ->', path)

def fig_kappa_activation(path='Fig_kappa_activation.png'):
    """Fig. 12 (300 dpi): corridor activation.
    Panel A - Scenario H (Model A): stage-2 outflow through E1/E2 vs kappa
              for horizons T = 15 (inert), 17, 18, 20 (Reverse order).
    Panel B - Model B: reach-safety-by-T totals vs kappa (buses/slot),
              T = 15, all three orders."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    KAP = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # Panel A: Scenario H, Reverse order, corridor outflow via E1+E2
    ax = axes[0]
    saved_T = T
    for T_ext, col in ((15, '#888888'), (17, '#4477aa'), (18, '#228833'), (20, '#cc3311')):
        globals()['T'] = T_ext
        ys = []
        for kap in KAP:
            rw = lex_solve(('x1', 'x2', 'x3', 'x4'), kappa=kap, mu=1.0)
            e = sum(f for i, f in rw['runs2'].items() if f > 1e-9
                    and rw['edges'][i][3][:2] == ('gate', 'E1'))
            e += sum(f for i, f in rw['runs2'].items() if f > 1e-9
                     and rw['edges'][i][3][:2] == ('gate', 'E2'))
            ys.append(e)
        ax.plot(KAP, ys, '-o', ms=4, color=col, label='T = %d' % T_ext)
    globals()['T'] = saved_T
    ax.set_xlabel('corridor capacity multiplier kappa')
    ax.set_ylabel('stage-2 outflow via E1/E2, persons')
    ax.set_title('(A) Model A: corridor activation vs horizon T\n(priority order: Reverse)', fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    # Panel B: Model B, totals by T=15
    ax = axes[1]
    globals()['T'] = 15; globals()['MODEL_B'] = True
    for name, od, col in (('Fuzzy-TOPSIS', ('x4','x2','x3','x1'), '#cc3311'),
                          ('Naive', ('x2','x3','x1','x4'), '#4477aa'),
                          ('Reverse', ('x1','x2','x3','x4'), '#228833')):
        ys = []
        for kap in KAP:
            rw = lex_solve(od, kappa=kap, mu=1.0)
            tot10 = sum(round(rw['saved10'][z]) for z in ZONES)
            ys.append(tot10 + round(rw['val2']))
        ax.plot(KAP, ys, '-o', ms=4, color=col, label=name)
    globals()['MODEL_B'] = False
    ax.set_xlabel('kappa (pre-positioned buses per departure slot)')
    ax.set_ylabel('evacuees reaching safety by T = 15, persons')
    ax.set_title('(B) Model B: pre-positioned shuttles, T = 15', fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    print('fig ->', path)

def main():
    rep = calibration_report()
    with open('calibration_report.txt', 'w', encoding='utf-8') as fh: fh.write(rep + '\n')
    # ---------- baseline regression (WATER_B = 0): reproduces manuscript v25 ----------
    t3 = table3_csv()
    write_csv('Table4_recomputed.csv',
              ['Order','Priority','Saved by t=10','% of 4100','x1','x2','x3','x4',
               'x1 %','x2 %','x3 %','x4 %','Reach safety by T=15'], t3)
    s1 = table_s1_csv()
    write_csv('Table_S1_recomputed.csv',
              ['lambda','Saved before wave','Reach safety by T=15','Saved %'], s1)
    res = lex_solve(('x4','x2','x3','x1'))
    s2rows = table_s2(res)
    write_csv('Table_S2_new.csv',
              ['Path','Source','Static path','Min cap','Departure','Arrival (saved)','Mechanism','Flow'], s2rows)
    print('baseline (water-free) Table 3:', t3)
    print('baseline Table S1:', s1)
    print('baseline Table S2 paths:', len(s2rows))
    dump_level1()   # Tables S12-S19: Level-1 processing chain (Supplementary v20)
    # ---------- Scenario W: water shuttle fleet sweep (isolated) ----------
    fuzzy = ('x4','x2','x3','x1')
    wb_rows = []
    for B in (0, 50, 100, 200, 400, 800):
        globals()['WATER_B'] = B
        rw = lex_solve(fuzzy)
        w = water_flow(rw)
        s10 = {z: round(rw['saved10'][z]) for z in ZONES}
        tot10 = sum(s10.values())
        wb_rows.append([B, round(w), s10['x1'], s10['x2'], s10['x3'], s10['x4'],
                        tot10, tot10 + round(rw['val2'])])
    globals()['WATER_B'] = 0
    write_csv('Table_Water_B.csv',
              ['Fleet capacity B','Water flow','x1 saved','x2 saved','x3 saved','x4 saved',
               'Saved before wave','Reach safety by T=15'], wb_rows)
    print('Scenario W fleet sweep (mu = 1, lambda = 1, kappa = 1):')
    for r in wb_rows: print(' ', r)
    # ---------- Scenario H: Model A horizon extension (water off) ----------
    ka_rows = []
    for T_ext in (15, 17, 18, 20, 25):
        saved_T = T; globals()['T'] = T_ext
        for name, od in (('Fuzzy-TOPSIS',('x4','x2','x3','x1')),
                         ('Naive',('x2','x3','x1','x4')),
                         ('Reverse',('x1','x2','x3','x4'))):
            for kap in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                rw = lex_solve(od, kappa=kap, mu=1.0)
                e1 = sum(f for i, f in rw['runs2'].items()
                         if f > 1e-9 and rw['edges'][i][3][:2] == ('gate','E1'))
                e2 = sum(f for i, f in rw['runs2'].items()
                         if f > 1e-9 and rw['edges'][i][3][:2] == ('gate','E2'))
                tot10 = sum(round(rw['saved10'][z]) for z in ZONES)
                ka_rows.append([T_ext, name, kap, round(rw['val2']),
                                round(e1), round(e2),
                                round(rw['val2']-e1-e2), tot10 + round(rw['val2'])])
        globals()['T'] = saved_T
    write_csv('Table_kappa_activity.csv',
              ['Horizon T','Order','kappa','Stage-2 total','via E1','via E2',
               'via shelter intake','Reach safety by T'], ka_rows)
    print('Scenario H rows:', len(ka_rows))
    # ---------- Model B: pre-positioned shuttles (water off) ----------
    mb_rows = []
    for T_ext in (15, 20):
        globals()['T'] = T_ext; globals()['MODEL_B'] = True
        for name, od in (('Fuzzy-TOPSIS',('x4','x2','x3','x1')),
                         ('Naive',('x2','x3','x1','x4')),
                         ('Reverse',('x1','x2','x3','x4'))):
            for kap in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
                rw = lex_solve(od, kappa=kap, mu=1.0)
                e1 = sum(f for i, f in rw['runs2'].items()
                         if f > 1e-9 and rw['edges'][i][3][:2] == ('gate','E1'))
                e2 = sum(f for i, f in rw['runs2'].items()
                         if f > 1e-9 and rw['edges'][i][3][:2] == ('gate','E2'))
                tot10 = sum(round(rw['saved10'][z]) for z in ZONES)
                mb_rows.append([T_ext, name, kap, round(rw['val2']),
                                round(e1), round(e2),
                                round(rw['val2']-e1-e2), tot10 + round(rw['val2'])])
        globals()['T'] = 15; globals()['MODEL_B'] = False
    write_csv('Table_ModelB_kappa.csv',
              ['Horizon T','Order','kappa (buses/slot)','Stage-2 total','via E1',
               'via E2','via shelter intake','Reach safety by T'], mb_rows)
    print('Model B rows:', len(mb_rows))
    # ---------- mu x kappa matrix (Model B, WATER_B = 400 explicit) ----------
    globals()['MODEL_B'] = True; globals()['WATER_B'] = 400
    mk_rows = []
    for mu in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        for kap in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            rw = lex_solve(fuzzy, kappa=kap, mu=mu)
            tot10 = sum(round(rw['saved10'][z]) for z in ZONES)
            e2 = sum(f for i, f in rw['runs2'].items()
                     if f > 1e-9 and rw['edges'][i][3][:2] == ('gate','E2'))
            mk_rows.append([mu, kap, tot10, round(rw['val2']), round(e2),
                            tot10 + round(rw['val2'])])
    globals()['MODEL_B'] = False; globals()['WATER_B'] = 0
    write_csv('Table_water_mu_kappa_B.csv',
              ['mu (water)','kappa (buses/slot)','Saved before wave',
               'Stage-2 total','via E2','Reach safety by T=15'], mk_rows)
    print('mu x kappa matrix (Model B, B = 400):')
    for r in mk_rows: print(' ', r)
    # ---------- figures at 300 dpi ----------
    globals()['WATER_B'] = 400
    fig8('Fig_S1_water.png')      # Fig. S1 (Supplementary): water shuttle in blue
    globals()['WATER_B'] = 0
    fig8('Fig_8.png')             # Fig. 8 (main text): water-free, no M / W1
    fig_kappa_activation('Fig_kappa_activation.png')
    print(open('calibration_report.txt', encoding='utf-8').read())


def benchmark_truelex(lams=(0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)):
    """v15: committed routing vs fully adaptive rerouting (Table S20).

    Multicommodity LP on the time-expanded network: one copy of the flow per
    zone (commodity), shared per-slot arc capacities (adaptive rerouting),
    conservation per commodity, supply <= POP. Sequential lexicographic
    optimization per priority order: at each stage the aggregate pre-wave
    total of the higher-priority commodity is fixed, its routing stays free.
    Writes Table_S20.csv; returns the rows."""
    import numpy as np
    import scipy.sparse as sp
    from scipy.optimize import linprog

    ZONES = ['x1', 'x2', 'x3', 'x4']
    TWt = TW
    nd, nodes, arcs, TWi, Ti = build(lam=1.0)
    N, A = len(nodes), len(arcs)
    OUT = [[] for _ in range(N)]; IN = [[] for _ in range(N)]
    for ai, a in enumerate(arcs):
        OUT[a[0]].append(ai); IN[a[1]].append(ai)
    ARR = [ai for ai, a in enumerate(arcs)
           if len(a) > 3 and a[3][0] in ('intake', 'gate') and a[3][2] <= TWt]
    SRC = {z: nd[(z, 0)] for z in ZONES}
    TERM = {TWi, Ti}
    C = len(ZONES)

    def base(lam):
        _, _, arcs2, TWi2, Ti2 = build(lam=lam)
        caps = [a[2] for a in arcs2]
        NV = C * A
        rows = []; cols = []; vals = []; b_ub = []; ru = 0
        for ai in range(A):
            for c in range(C):
                rows.append(ru); cols.append(c * A + ai); vals.append(1.0)
            b_ub.append(caps[ai]); ru += 1
        erows = []; ecols = []; evals = []; b_eq = []; re = 0
        for c, z in enumerate(ZONES):
            for i in range(N):
                if i == SRC[z] or i in TERM:
                    continue
                for ai in OUT[i]:
                    erows.append(re); ecols.append(c * A + ai); evals.append(1.0)
                for ai in IN[i]:
                    erows.append(re); ecols.append(c * A + ai); evals.append(-1.0)
                b_eq.append(0.0); re += 1
            i = SRC[z]
            for ai in OUT[i]:
                rows.append(ru); cols.append(c * A + ai); vals.append(1.0)
            for ai in IN[i]:
                rows.append(ru); cols.append(c * A + ai); vals.append(-1.0)
            b_ub.append(float(POP[z])); ru += 1
        A_ub = sp.coo_matrix((vals, (rows, cols)), shape=(ru, NV)).tocsr()
        A_eq = sp.coo_matrix((evals, (erows, ecols)), shape=(re, NV)).tocsr()
        am = np.zeros((C, NV))
        for c in range(C):
            for ai in ARR:
                am[c, c * A + ai] = 1.0
        return A_eq, np.array(b_eq), A_ub, np.array(b_ub), NV, am

    def lex_total(lam, order):
        A_eq, b_eq, A_ub, b_ub, NV, am = base(lam)
        vals = {}
        for z in order:
            c = ZONES.index(z)
            res = linprog(-am[c], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                          bounds=(0, None), method='highs')
            if res.status != 0:
                raise RuntimeError('LP infeasible: %s %s %s' % (lam, order, z))
            v = -res.fun; vals[z] = round(v, 6)
            A_ub = sp.vstack([A_ub, sp.csr_matrix(-am[c])])
            b_ub = np.append(b_ub, -v)
        return vals, round(sum(vals.values()), 6)

    def sim_total(lam):
        A_eq, b_eq, A_ub, b_ub, NV, am = base(lam)
        res = linprog(-am.sum(axis=0), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq,
                      b_eq=b_eq, bounds=(0, None), method='highs')
        if res.status != 0:
            raise RuntimeError('LP infeasible: sim %s' % lam)
        return round(-res.fun, 6)

    ORDERS = {'fuzzy': ('x4', 'x2', 'x3', 'x1'),
              'naive': ('x2', 'x3', 'x1', 'x4'),
              'reverse': ('x1', 'x2', 'x3', 'x4')}
    rows = []; n_ok = 0; n_tot = 0
    for lam in lams:
        s = sim_total(lam)
        rec = {'lambda': lam, 'simultaneous_adaptive_lex': s}
        for nm, o in ORDERS.items():
            r = lex_solve(o, lam, 1.0, 1.0)
            s10 = r['saved10'] if isinstance(r, dict) else r[1]
            s10 = sum(s10.values()) if isinstance(s10, dict) else s10
            rec['committed_' + nm] = round(s10, 4)
            _, lt = lex_total(lam, o)
            n_tot += 1
            if abs(lt - s) < 0.5:
                n_ok += 1
            else:
                print('MISMATCH true-lex vs simultaneous: order=%s lambda=%s: %s vs %s'
                      % (nm, lam, lt, s))
            if abs(lam - 1.0) < 1e-9:
                d, _ = lex_total(lam, o)
                rec['lex_decomp_' + nm] = {z: int(round(v)) for z, v in d.items()}
        rec['cost_fuzzy'] = round(s - rec['committed_fuzzy'], 4)
        rows.append(rec)
    with open('Table_S20.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['lambda', 'committed_fuzzy', 'committed_naive',
                    'committed_reverse', 'simultaneous_adaptive_lex', 'cost_fuzzy'])
        for rec in rows:
            w.writerow([rec['lambda'], rec['committed_fuzzy'],
                        rec['committed_naive'], rec['committed_reverse'],
                        rec['simultaneous_adaptive_lex'], rec['cost_fuzzy']])
    print('Table_S20.csv written; true-lex == simultaneous in %d/%d order-capacity combinations'
          % (n_ok, n_tot))
    return rows


if __name__ == '__main__':
    benchmark_truelex()
    main()






