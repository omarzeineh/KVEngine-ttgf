"""Bit-accurate Python model of KVE.v plus test-vector generator.

Usage: python3 kve_model.py <config> <out.hex>
Writes, per decode step: dim key bytes, dim value bytes, dim query bytes,
dim expected output bytes, 1 expected saturation flag (all hex, one per line).
Prints the step count and the attention-output error against a float reference.
"""
import math, random, sys

LUT = [255, 244, 234, 224, 214, 205, 197, 188, 180, 173, 165, 158, 152, 145, 139, 133]
KAPPA = {1: 369, 2: 261, 4: 185, 8: 131, 16: 92}

CONFIGS = {
    # name: dim, N, query, new key, old key, new value, old value, score length, score frac
    "default":  dict(dim=4, N=4, qp=8, nkp=8, okp=4, nvp=8, ovp=4, sl=12, sf=6),
    "asym8x8":  dict(dim=8, N=8, qp=8, nkp=8, okp=4, nvp=4, ovp=2, sl=16, sf=6),
    "int4base": dict(dim=4, N=4, qp=8, nkp=4, okp=4, nvp=4, ovp=4, sl=12, sf=6),
    "satur":    dict(dim=4, N=4, qp=8, nkp=8, okp=4, nvp=8, ovp=4, sl=8,  sf=6),
}


def requant(a, p):
    sh = 8 - p
    r = a if sh == 0 else (a + (1 << (sh - 1))) >> sh
    return max(-(1 << (p - 1)), min((1 << (p - 1)) - 1, r))


def align(c, p):
    return c << (8 - p)


class KVE:
    def __init__(s, c):
        s.c = c
        s.H = c["N"] // 2
        s.new = []   # newest first: (key codes, value codes)
        s.old = []

    def step(s, kb, vb, qb):
        c, H, N = s.c, s.H, s.c["N"]
        tok = ([requant(x, c["nkp"]) for x in kb], [requant(x, c["nvp"]) for x in vb])
        s.new.insert(0, tok)
        if len(s.new) > H:
            k, v = s.new.pop()
            aged = ([requant(align(x, c["nkp"]), c["okp"]) for x in k],
                    [requant(align(x, c["nvp"]), c["ovp"]) for x in v])
            s.old.insert(0, aged)
            if len(s.old) > N - H:
                s.old.pop()
        toks = [(k, v, c["nkp"], c["nvp"]) for k, v in s.new] + \
               [(k, v, c["okp"], c["ovp"]) for k, v in s.old]
        q = [align(requant(x, c["qp"]), c["qp"]) for x in qb]
        smax, smin = (1 << (c["sl"] - 1)) - 1, -(1 << (c["sl"] - 1))
        scores, sat = [], 0
        for k, v, kp, vp in toks:
            acc = sum(qi * align(ki, kp) for qi, ki in zip(q, k))
            sh = acc >> (14 - c["sf"])
            if sh > smax or sh < smin:
                sat = 1
            scores.append(max(smin, min(smax, sh)))
        m = max(scores)
        w = []
        for sc in scores:
            dc = min((m - sc) >> (c["sf"] - 4), 255)
            y = dc * KAPPA[c["dim"]]
            yi, yf = y >> 12, (y >> 8) & 15
            w.append(0 if yi >= 8 else LUT[yf] >> yi)
        tot = sum(w)
        out = []
        for e in range(c["dim"]):
            acc = sum(wi * align(t[1][e], t[3]) for wi, t in zip(w, toks))
            qv = (abs(acc) + (tot >> 1)) // tot
            r = -qv if acc < 0 else qv
            out.append(max(-128, min(127, r)))
        return out, sat


def float_attention(hist, qb, dim):
    ks = [k for k, v in hist]
    vs = [v for k, v in hist]
    s = [sum(a * b for a, b in zip(qb, k)) / 128 / 128 / math.sqrt(dim) for k in ks]
    m = max(s)
    e = [math.exp(x - m) for x in s]
    z = sum(e)
    return [sum(e[i] / z * vs[i][j] for i in range(len(ks))) for j in range(dim)]


def gen(cfg_name):
    c = CONFIGS[cfg_name]
    d, N = c["dim"], c["N"]
    rnd = random.Random(1)
    r8 = lambda: [rnd.randint(-127, 127) for _ in range(d)]
    steps = []
    if cfg_name == "satur":
        big = [127] * d
        steps += [(big, r8(), big), (big, r8(), [-127] * d), (r8(), r8(), r8())]
    else:
        # fill from empty, then wrap several times (age wrap, token replacement)
        for _ in range(2 * N + 2):
            steps.append((r8(), r8(), r8()))
        # uniform scores: identical keys everywhere
        k = r8()
        for _ in range(N):
            steps.append((k, r8(), r8()))
        # zero query
        steps.append((r8(), r8(), [0] * d))
        # skewed: newest key strongly aligned with the query
        kq = [100 if j % 2 == 0 else -100 for j in range(d)]
        steps.append((kq, r8(), kq))
    return c, steps


if __name__ == "__main__":
    name, path = sys.argv[1], sys.argv[2]
    c, steps = gen(name)
    m = KVE(c)
    hist, errs, lines = [], [], []
    for kb, vb, qb in steps:
        out, sat = m.step(kb, vb, qb)
        hist = ([(kb, vb)] + hist)[:c["N"]]
        ref = float_attention(hist, qb, c["dim"])
        errs += [abs(o - r) / 128 for o, r in zip(out, ref)]
        lines += [f"{x & 255:02x}" for x in kb + vb + qb + out] + [f"{sat:02x}"]
    open(path, "w").write("\n".join(lines) + "\n")
    print(f"{len(steps)} steps; output MAE vs float attention = {sum(errs)/len(errs):.4f} (values in [-1,1])")
