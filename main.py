from json import load, dump
from math import log, sqrt
from os import listdir, makedirs
# Classifier + log future-visits regression blend, fitted on practice
# snapshots; established drift sets pick count (0/2/6/10 by week kind).
WL = [-9.55,.54,-1.98,.92,.13,.85,.78,.55,.65,2.19,-1.79,1.27,.48,.25,.54,-.31,-.28,.04,.08,1.59,.03,-1.43,.32,.13,1.36,-.24,.52,.38,-.51,-.39,-2.16,-.64,-.53,-.4,.42,.59,-1.11,-1.49,-.08,-.22,.85,.19,.64,2.53]
WF = [1.07,1.12,.22,.67,.07,0,-.01,.17,.87,.7,.03,.24,.4,.16,.25,.03,-.22,.11,-.12,.11,-.12,-.17,-.01,.01,-.22,-.61,-.11,-.07,-.27,-.02,-.96,-.4,-.48,0,.58,.13,-.3,-1.48,.35,-.01,-.1,-.02,.05,.21]
def med(v):
    v = sorted(v); n = len(v)
    return v[n//2] if n % 2 else (v[n//2-1]+v[n//2])/2
def line(p):
    mx = sum(x for x, y in p)/len(p); my = sum(y for x, y in p)/len(p)
    b = sum((x-mx)*(y-my) for x, y in p)/max(1e-9, sum((x-mx)**2 for x, y in p))
    return b, my-b*mx
def fit(dv):
    p = [(i, log(max(1, x))) for i, x in enumerate(dv) if x > 0]
    for _ in range(3):
        if len(p) < 3: break
        b, a = line(p); r = [abs(y-a-b*x) for x, y in p]
        if max(r) < .45: break
        p.pop(r.index(max(r)))
    if len(p) < 2: return 0, log(max(1, dv[-1])), 0
    b, a = line(p)
    return b, a, sqrt(sum((y-a-b*x)**2 for x, y in p)/len(p)) if len(p) > 2 else 0
def features(g, plat):
    dv = g['daily_visits']; slope, a, resid = fit(dv)
    lvl = a+slope*(len(dv)-1); rs = min(slope-plat, .25)
    p = [(i, log(max(1, x))) for i, x in enumerate(dv) if x > 0]
    m = med([y for x, y in p]) if p else 0
    half = [t for t in p if t[1]-m < 1.2 and t[0] >= len(dv)//2]
    rs2 = min((line(half)[0] if len(half) >= 3 else slope)-plat, .25)
    spike = max(dv)/max(1, med([x for x in dv if x > 0] or [1]))
    age = g['days_since_release']; la = log(age)
    new = age <= 5; old = age > 60
    favz = log(g['favorites']/max(1, g['visits'])+.002); sessz = log(g['avg_session_min'])
    q = (favz+3.119)/.574+(sessz-2.46)/.612
    need = log(max(100, 100000-g['visits'])/30)
    f = [1, lvl, rs*10, max(0, rs-.05)*10, max(0, rs-.1)*10, min(0, rs+.03)*10,
         q, la, new, age == 1, old, plat*40, resid*2, rs*q*5, rs*la*3, lvl*q/3,
         need, new*q, new*lvl, max(0, .02-abs(rs))*10*q, rs2*5, log(spike), favz,
         sessz, max(0, rs-.05)*la*2, old*rs*10, lvl*lvl/10, max(0, lvl-6.5)*q,
         max(0, la-3.7), max(0, lvl-6.5), max(0, lvl-7.2), max(0, rs-.02)*10,
         max(0, rs-.13)*10, q*q/4, plat*rs*100, plat*q*10, rs*new*10,
         max(0, resid-.25)*4, log(max(1, dv[-1]))-lvl, log(sum(dv)/len(dv))-lvl,
         log(g['visits']+1)/3, favz-sessz, max(0, .05-rs)*10*q if age < 60 else 0,
         lvl*rs*2]
    return f, need
def solve(games):
    slopes = [(g['visits'], fit(g['daily_visits'])[0]) for g in games]
    plat = med([s for v, s in slopes if v >= 25000] or [s for v, s in slopes] or [0])
    rows = []
    for g in games:
        if g['visits'] < 25000:
            f, need = features(g, plat)
            rows.append([g['id'], sum(w*x for w, x in zip(WL, f)),
                         sum(w*x for w, x in zip(WF, f))-need, 0])
    for col in (1, 2):
        for rank, row in enumerate(sorted(rows, key=lambda r: (-r[col], r[0]))):
            row[3] += rank
    rows.sort(key=lambda r: (r[3], r[0]))
    k = 0 if plat < -.017 else 2 if plat < -.0045 else 6 if plat < .013 else 10
    return [r[0] for r in rows[:k]]
makedirs('/output', exist_ok=True)
for name in sorted(listdir('/input')):
    if name.endswith('.in'):
        with open('/input/'+name) as fh: data = load(fh)
        with open('/output/'+name[:-3]+'.out', 'w') as fh:
            dump({'ranked': solve(data['games'])}, fh)
