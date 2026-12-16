#!/usr/bin/env python3
"""Replay a routing trace (expert_trace) through cache policies; report what a 9070 cache would serve.

usage: simulate.py trace.bin [--cache-layers 18-23] [--gib 1,2,3,4] [--no-alias] [--n-phys 24 --loop 6,18]

Inkling's logical layers 24-47 are loop passes over physical layers 6-17 (same weights). With aliasing (default) the
cache keys experts by physical layer, so one copy serves all passes; --no-alias keys by logical layer (upstream today).
Expert sizes: NVFP4 layers 0-19 0.534 GiB / n_expert, Q8_0 layers 20-23 1.009 GiB / n_expert.
Reported per policy and size: hits (share of selected experts found in the cache), byte-hits (share of expert bytes
read on the cache GPU; what the 6600 is spared), all-hit (share of token-layers whose whole selection was cached).
"""
import argparse, collections, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("trace"); ap.add_argument("--cache-layers", default="18-23"); ap.add_argument("--gib", default="0.5,1,2,3,4")
ap.add_argument("--no-alias", action="store_true"); ap.add_argument("--n-phys", type=int, default=24); ap.add_argument("--loop", default="6,18")
ap.add_argument("--warm-files", type=int, default=0, help="files used only to warm the cache (not scored)")
a = ap.parse_args()
lo, hi = map(int, a.loop.split(","))

def phys(il): return il if il < a.n_phys else lo + (il - a.n_phys) % (hi - lo)
def layer_gib(p): return 1.009 if p >= 20 else 0.534

with open(a.trace, "rb") as f:
    n_layer, k, n_files = np.fromfile(f, np.int32, 3)
    files = []
    for _ in range(n_files):
        n = int(np.fromfile(f, np.int32, 1)[0]); files.append(np.fromfile(f, np.int32, n * n_layer * k).reshape(n, n_layer, k))
used = [il for il in range(n_layer) if any((x[:, il, :] >= 0).any() for x in files)]
n_expert = int(max(x.max() for x in files)) + 1
a_lo, a_hi = map(int, a.cache_layers.split("-")); cached_phys = set(range(a_lo, a_hi + 1))
layers = [il for il in used if phys(il) in cached_phys]
size = {p: layer_gib(p) / n_expert for p in range(a.n_phys)}            # GiB per expert
print(f"trace: {sum(len(x) for x in files)} tokens, {len(used)} logical layers, k={k}, n_expert={n_expert}; "
      f"cache layers {sorted(cached_phys)} -> {len(layers)} logical layers, alias={'no' if a.no_alias else 'yes'}")
key = (lambda il, e: (il, e)) if a.no_alias else (lambda il, e: (phys(il), e))

# demand stream in execution order: token by token, layer by layer
def stream(fs):
    for x in fs:
        for t in range(len(x)):
            for il in layers:
                sel = x[t, il]
                if sel[0] >= 0:
                    yield il, sel
warm, score = files[:a.warm_files], files[a.warm_files:]

class LRU:
    def __init__(s, cap): s.cap, s.used, s.d = cap, 0.0, collections.OrderedDict()
    def access(s, kk, sz):
        if kk in s.d: s.d.move_to_end(kk); return True
        while s.used + sz > s.cap and s.d: _, v = s.d.popitem(last=False); s.used -= v
        if sz <= s.cap: s.d[kk] = sz; s.used += sz
        return False

class LFUAdmit:   # Avalon-style: LRU order, admission gated by aged demand counts
    def __init__(s, cap, admit=3, window=5, cap_count=15):
        s.cap, s.used, s.d, s.cnt, s.admit, s.window, s.cc, s.dem = cap, 0.0, collections.OrderedDict(), collections.Counter(), admit, window, cap_count, 0
    def access(s, kk, sz):
        s.cnt[kk] = min(s.cc, s.cnt[kk] + 1); s.dem += 1
        if s.dem >= s.window * max(1, len(s.d)):
            s.dem = 0
            for x in list(s.cnt): s.cnt[x] //= 2
        if kk in s.d: s.d.move_to_end(kk); return True
        if s.used + sz <= s.cap:
            if s.cnt[kk] >= s.admit: s.d[kk] = sz; s.used += sz
            return False
        victim = next(iter(s.d))
        if s.cnt[kk] > s.cnt[victim]:
            while s.used + sz > s.cap and s.d: v, vs = s.d.popitem(last=False); s.used -= vs
            s.d[kk] = sz; s.used += sz
        return False

class Static:     # best fixed set: the most-demanded experts per byte over the scored text itself (an upper bound for a profile)
    def __init__(s, cap, freq):
        s.d = set(); used = 0.0
        for kk, c in sorted(freq.items(), key=lambda kv: -kv[1] / kv[0][2]):
            if used + kk[2] <= cap: s.d.add(kk[:2]); used += kk[2]
    def access(s, kk, sz): return kk in s.d

freq = collections.Counter()
for il, sel in stream(score):
    for e in sel: kk = key(il, int(e)); freq[(kk[0], kk[1], size[phys(il)])] += 1

def run(make):
    c = make(); h = n = 0; hb = nb = 0.0; allh = tl = 0
    for il, sel in stream(warm):
        for e in sel: c.access(key(il, int(e)), size[phys(il)])
    for il, sel in stream(score):
        sz = size[phys(il)]; hits = sum(c.access(key(il, int(e)), sz) for e in sel)
        h += hits; n += len(sel); hb += hits * sz; nb += len(sel) * sz; allh += hits == len(sel); tl += 1
    return h / n, hb / nb, allh / tl

total = sum(size[p] for p in cached_phys) * n_expert
print(f"experts of the cache layers: {total:.2f} GiB")
print(f"{'GiB':>5} {'policy':10} {'hits':>7} {'byte-hits':>9} {'all-hit':>8}")
for g in [float(x) for x in a.gib.split(",")]:
    for name, mk in [("LRU", lambda: LRU(g)), ("LFU-admit", lambda: LFUAdmit(g)), ("static*", lambda: Static(g, freq))]:
        hr, bh, ah = run(mk); print(f"{g:5.2f} {name:10} {hr:7.1%} {bh:9.1%} {ah:8.1%}")
