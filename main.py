import json, math, os, sys
# Blend of a log-future-visits ridge regression (R) and a breakout
# classifier (C), fitted on the 12 public practice snapshots.
# Platform drift p (trimmed mean slope of established games) identifies
# the week kind: it sets both the blend weight and the pick count.
R = [0.4862,-0.3973,0.1417,1.1729,0.3319,2.3908,4.852,-0.0748,0.3928,-0.0268,0.1072,0.0565,0.1779,-0.2984,0.3215,-0.2038,-2.0803,3.2207,-0.1215,0.0076,-0.3766,-0.0656,0.6998,0.2285,0.4043,5.3263,-0.4129,0.0376,0.0489,-0.7248,-0.083,0.4254,-0.0376,0.3768,0.0245,0.038,-0.1847,0.8987,0.1679,-0.061,-2.0898,0.0237]
C = [0.124,-0.0366,0.0779,0.3785,1.7918,-1.2682,4.0553,-0.8679,-0.0078,0.2837,1.0242,0.2304,-0.0572,-0.5978,0.0276,-0.6983,-4.9251,0.4323,0.4731,-0.1474,-0.0893,-0.0861,2.2614,6.0885,4.2827,10.4161,0.0282,0.3493,0.2156,0.0611,-0.0144,1.0506,-0.3493,-0.6308,0.1487,0.1048,0.0955,-4.2062,0.8969,-0.1058,-4.8627,-0.6819]
RI, CI = 3.1205, -3.3811

def slope(y):
    n = len(y)
    if n < 2:
        return 0.0
    m = (n - 1) / 2
    my = sum(y) / n
    return sum((i - m) * (v - my) for i, v in enumerate(y)) / sum((i - m) ** 2 for i in range(n))

def clip(v, a, b):
    return a if v < a else b if v > b else v

def platform(games):
    ss = []
    for x in games:
        dv = x["daily_visits"]
        if x["visits"] >= 25000 and x["days_since_release"] >= 14 and sum(dv) / len(dv) > 50:
            ss.append(slope([math.log(v + 5) for v in dv]))
    if len(ss) < 5:
        return 0.0
    ss.sort()
    k = len(ss) // 10
    return sum(ss[k:len(ss) - k]) / (len(ss) - 2 * k)

def feats(x, p):
    dv = x["daily_visits"]
    n = len(dv)
    a = x["days_since_release"]
    act = dv[-min(a, n):]
    lg = [math.log(v + 8) for v in dv]
    la = [math.log(v + 8) for v in act]
    l3 = sum(dv[-3:]) / 3
    l7 = sum(dv[-7:]) / min(7, n)
    s = slope(la)
    s7 = slope(lg[-7:]) if a >= 7 else s
    if len(la) >= 3:
        m = (len(la) - 1) / 2
        my = sum(la) / len(la)
        res = math.sqrt(sum((la[i] - (my + s * (i - m))) ** 2 for i in range(len(la))) / len(la))
        fit = my + s * (len(la) - 1 - m)
        t2 = [(i - m) ** 2 for i in range(len(la))]
        quad = (len(la) * sum(t2[i] * la[i] for i in range(len(la))) - sum(t2) * sum(la)) / \
               (len(la) * sum(v * v for v in t2) - sum(t2) ** 2)
    else:
        res, fit, quad = 0.3, la[-1], 0.0
    fav = x["favorites"] / max(1, x["visits"])
    sess = math.log(max(0.1, x["avg_session_min"]))
    q = (sess - 2.45) + 2.0 * (fav - 0.05)
    peak = max(range(n), key=lambda i: dv[i])
    srt = sorted(dv)
    med = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2
    cs = clip(s, -0.3, 0.6)
    def proj(tau):
        se = clip(s - p, 0, 0.4)
        return math.log(l3 + 8) + math.log(sum(math.exp(se * tau * (1 - math.exp(-t / tau))) for t in range(1, 31)))
    young = 1.0 if a < 14 else 0.0
    return [
        math.log(l3 + 8), math.log(l7 + 8), math.log(dv[-1] + 8), fit,
        cs, clip(s7, -0.3, 0.8), clip(s - s7, -0.5, 0.5), clip(quad, -0.05, 0.05) * 10,
        math.log(x["visits"] + 10), fav * 10, math.log(fav + 0.003), sess, math.log(max(1, a)),
        clip(math.log(max(1, a) / 45), 0, 2), young, 1.0 if a < 4 else 0.0,
        res, max(dv) / (sum(dv) + 1), math.log((dv[-1] + 8) / (sum(dv[-4:-1]) / 3 + 8)),
        math.log((l3 + 8) / (sum(dv[-7:-3]) / 4 + 8)) if a >= 7 and n >= 7 else 0.0,
        math.log((l7 + 8) / (sum(dv[:7]) / 7 + 8)) if a >= 14 and n >= 14 else 0.0,
        (math.log(l3 + 8) - 6) ** 2, cs * q, cs * (math.log(l3 + 8) - 5),
        p * 10, cs * p * 10, math.log((x["visits"] + 10) / (sum(dv) + 10)),
        peak / max(1, n - 1), q, math.log(sum(act) / len(act) + 8),
        math.log((max(dv[-3:]) + 8) / (med + 8)), math.log((dv[-1] + 8) / (max(dv) + 8)),
        (n - 1 - peak) / max(1, n - 1),
        sum(1 for i in range(1, len(act)) if act[i] > act[i - 1]) / max(1, len(act) - 1),
        math.log(l3 * 30 / (100000 - x["visits"]) + 0.01), proj(8), proj(15),
        cs * fav * 10, cs * sess, young * math.log(l3 + 8), young * cs,
        clip((lg[-1] - lg[-4]) / 3, -0.5, 0.8) if a >= 4 and n >= 4 else 0.0,
    ]

def solve(games):
    p = platform(games)
    elig = [x for x in games if x["visits"] < 25000]
    if not elig:
        return []
    if len(games) < 50:
        k = 1
    elif p < -0.016:
        return []
    elif p >= 0.014:
        k = 10
    else:
        k = max(2, min(6, 2 + round((p + 0.010) / 0.0028)))
    alpha = 0.6 / (1 + math.exp(-(p + 0.004) / 0.0015)) - 0.15 / (1 + math.exp(-(p - 0.014) / 0.003))
    rs, cs_ = [], []
    for x in elig:
        f = feats(x, p)
        rs.append(RI + sum(w * v for w, v in zip(R, f)))
        cs_.append(CI + sum(w * v for w, v in zip(C, f)))
    def z(v):
        mu = sum(v) / len(v)
        sd = math.sqrt(sum((t - mu) ** 2 for t in v) / len(v)) or 1.0
        return [(t - mu) / sd for t in v]
    zr, zc = z(rs), z(cs_)
    order = sorted(range(len(elig)), key=lambda i: (-((1 - alpha) * zr[i] + alpha * zc[i]), elig[i]["id"]))
    return [elig[i]["id"] for i in order[:k]]

def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "/input"
    out = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if name.endswith(".in"):
            with open(os.path.join(inp, name), encoding="utf-8") as fh:
                games = json.load(fh)["games"]
            with open(os.path.join(out, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": solve(games)}, separators=(",", ":")) + "\n")

if __name__ == "__main__":
    main()
