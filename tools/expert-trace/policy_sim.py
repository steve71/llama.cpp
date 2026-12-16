#!/usr/bin/env python3
"""Replays a MoE cache trace (LLAMA_MOE_CACHE_TRACE, recorded with LLAMA_MOE_CACHE_ALIAS=0) through the cache logic of
scripts/moe-cache-tune.py, with this branch's changes as options, and prints uploads, misses on the expert holder and hits.

  policy_sim.py trace.bin [more traces] --mib 4096,8192 --share 0.5,0.9 [--loop 24:6:18] [--skip 256]

Variants per size and share: upstream; +alias (loop passes share entries); +gate (LFU admission instead of the share);
+alias+gate. --loop first:start:end says logical layers from `first` on repeat physical layers [start, end) in order.
--admit-min gives the gate's minimum CRF."""
import argparse, importlib.util, math, os, sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mct", os.path.join(here, "../../scripts/moe-cache-tune.py"))
mct = importlib.util.module_from_spec(spec); spec.loader.exec_module(mct)
f32 = mct.f32


class GateLRU(mct.ClassLRU):
    """ClassLRU + this branch's plan(): admission gate and clock tick"""
    def crf_now(self, key):
        if key not in self.last_use:
            return 0.0
        return self.decayed_crf(key // self.n_expert, key)

    def plan_gate(self, il, ids, n_used, n_zero, n_cpu, gate, admit_min, tick):
        if not (gate and n_zero > 0 and self.n_filled == self.n_slots):
            clock = self.clock[il]
            r = self.plan(il, ids, n_used, n_zero, n_cpu)
            if not tick:
                self.clock[il] = clock
            return r
        self.seen_gen += 1
        seen, gen = self.seen, self.seen_gen
        uniq = []
        for e in ids:
            if seen[e] != gen:
                seen[e] = gen; uniq.append(e)
        slots, n_slots, n_tokens = self.slot_map[il], self.n_slots, len(ids) // n_used
        misses = []
        for e in uniq:
            key = il * self.n_expert + e
            self.use(il, key)
            if slots[e] < n_slots:
                self.move(slots[e], self.class_of(key))
            else:
                misses.append(e)
        misses.sort(key=lambda e: (-self.crf[il * self.n_expert + e], e))
        token_zero = [0] * n_tokens
        n_fill = n_c = 0
        for e in misses:
            key = il * self.n_expert + e
            s = self.victim(il)
            vk = self.key_of[s]
            admit = self.crf[key] >= admit_min and (vk < 0 or self.crf[key] > self.crf_now(vk))
            if not admit:
                toks = [it for it in range(n_tokens) if e in ids[it * n_used:(it + 1) * n_used]]
                used = 0
                for it in toks:
                    used |= token_zero[it]
                z = ((~used) & (used + 1)).bit_length() - 1
                if z < n_zero:
                    for it in toks:
                        token_zero[it] |= 1 << z
                    slots[e] = n_slots + z; n_c += 1
                    continue
            if vk >= 0:
                self.slot_map[vk // self.n_expert][vk % self.n_expert] = n_slots
            else:
                self.n_filled += 1
            self.key_of[s] = key; slots[e] = s; self.move(s, self.class_of(key)); n_fill += 1
        if tick:
            self.clock[il] += n_tokens
        return n_fill, n_c


def replay(trace, size_mib, share, skip, alias_of, gate, admit_min):
    n_layer, n_expert_used, groups, records = trace
    share = f32(share)
    share_q = int(math.floor(f32(share * 65536.0) + 0.5))
    n_zero = min(n_expert_used, 64) if share > 0.0 else 0
    phys = lambda il: alias_of.get(il, il)
    # with aliasing a group keeps its physical layers and their bytes only
    gs = []
    for g in groups:
        h = mct.Group(); h.__dict__.update(g.__dict__)
        if alias_of:
            keep = [il for il in g.layers if il not in alias_of]
            h.host_bytes = g.host_bytes * len(keep) // len(g.layers); h.layers = keep
        gs.append(h)
    if alias_of:
        dev = sum(h.host_bytes for h in gs)
        for h in gs:
            h.dev_host_bytes = dev
    caches, group_of = [], {}
    for ig, g in enumerate(gs):
        n = mct.n_slots_of(g, size_mib, n_zero, n_expert_used)
        caches.append(GateLRU(g.layers, g.n_expert, n) if n > 0 else None)
        group_of.update((il, ig) for il in g.layers)
    first = min(il for il, _, _ in records)
    acc = [0] * n_layer
    tokens = seen = up = cpu = hit = lookups = 0
    for il, n_used, ids in records:
        n_tokens = len(ids) // n_used
        if il == first:
            seen += n_tokens
            if seen > skip:
                tokens += n_tokens
        count = seen > skip
        p = phys(il)
        g, c = gs[group_of[p]], caches[group_of[p]]
        if c is None or n_tokens > mct.MAX_BATCH or min(n_tokens * n_used, g.n_expert) > c.n_slots:
            if count:
                cpu += len(set(ids)) * g.expert_bytes
            continue

        def n_cpu(n_miss):
            v = n_miss * (share_q if c.n_filled == c.n_slots else 0) + acc[il]
            acc[il] = v & 0xFFFF
            return v >> 16
        n_fill, n_c = c.plan_gate(p, ids, n_used, n_zero, n_cpu, gate, admit_min, il == p)
        if count:
            u = len(set(ids))
            up += n_fill * g.expert_bytes; cpu += n_c * g.expert_bytes
            hit += u - n_fill - n_c; lookups += u
    tokens = max(tokens, 1)
    return up / 2**30 / tokens, cpu / 2**30 / tokens, hit / max(lookups, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+"); ap.add_argument("--mib", default="4096,8192")
    ap.add_argument("--share", default="0.5,0.9"); ap.add_argument("--loop", default="24:6:18")
    ap.add_argument("--skip", type=int, default=256); ap.add_argument("--admit-min", type=float, default=0.0)
    a = ap.parse_args()
    trace = mct.concat_traces(a.traces)
    first, lo, hi = map(int, a.loop.split(":"))
    alias_of = {il: lo + (il - first) % (hi - lo) for il in range(first, trace[0])} if a.loop else {}
    print(f"{mct.trace_tokens(trace)} tokens, {len(trace[3])} lookups; GiB/token uploaded | computed by the holder | hit rate")
    print(f"{'MiB':>6} {'share':>5}  " + "  ".join(f"{v:^24}" for v in ["upstream", "+alias", "+gate", "+alias+gate"]))
    for mib in map(int, a.mib.split(",")):
        for share in map(float, a.share.split(",")):
            row = []
            for al, gate in [(False, False), (True, False), (False, True), (True, True)]:
                u, c, h = replay(trace, mib, share, a.skip, alias_of if al else {}, gate, a.admit_min)
                row.append(f"{u:6.3f} {c:6.3f} {h:7.1%}  ")
            print(f"{mib:6d} {share:5.2f}  " + "  ".join(row))



# ---------------------------------------------------------------------------------------------------------- prefetch
# Learned predictor: counts of (expert i at the step before, expert j at this step) per step, in execution order.
# At each decode step the experts of the step `ahead` later are predicted from this step's selection; the ones with an
# estimated probability >= p_min that are not cached are uploaded early (a second stream: no stall) into victims colder
# than evict_max, at most budget_mib per step. Demand misses then stall as before; prefetched experts become hits.

class Prefetcher:
    def __init__(self, n_expert, ahead):
        self.n_expert, self.ahead = n_expert, ahead
        self.pair = {}      # (step a, step b) -> counts [i][j]
        self.cnt = {}       # (step a, step b) -> counts [i]
        self.next = {}      # step -> step `ahead` later, learned from the order
        self.recent = []    # (step, selection) of this token, in order

    def observe(self, il, sel):
        """sel: experts of step il for one token; learns the pairs with the step `ahead` before"""
        self.recent.append((il, sel))
        if len(self.recent) > self.ahead:
            a, sa = self.recent[-1 - self.ahead]
            self.next[a] = il
            key = (a, il)
            P = self.pair.setdefault(key, [[0] * self.n_expert for _ in range(self.n_expert)])
            C = self.cnt.setdefault(key, [0] * self.n_expert)
            for i in sa:
                C[i] += 1
                row = P[i]
                for j in sel:
                    row[j] += 1
        if len(self.recent) > 64:
            del self.recent[:32]

    def predict(self, il, sel, p_min, k_max):
        b = self.next.get(il)
        if b is None:
            return None, []
        P, C = self.pair[(il, b)], self.cnt[(il, b)]
        score = [0.0] * self.n_expert
        for i in sel:
            if C[i] >= 4:
                row, c = P[i], C[i]
                for j in range(self.n_expert):
                    if row[j]:
                        score[j] = max(score[j], row[j] / c)
        best = sorted((j for j in range(self.n_expert) if score[j] >= p_min), key=lambda j: -score[j])[:k_max]
        return b, best


def replay_pf(trace, size_mib, share, skip, alias_of, gate, admit_min, ahead, p_min, budget_mib, evict_max):
    """like replay(), decode steps get prefetch; returns demand GiB/token, holder GiB/token, prefetch GiB/token,
    hit rate, prefetch precision (prefetched experts used before eviction)"""
    n_layer, n_expert_used, groups, records = trace
    share = f32(share)
    share_q = int(math.floor(f32(share * 65536.0) + 0.5))
    n_zero = min(n_expert_used, 64) if share > 0.0 else 0
    phys = lambda il: alias_of.get(il, il)
    gs = []
    for g in groups:
        h = mct.Group(); h.__dict__.update(g.__dict__)
        if alias_of:
            keep = [il for il in g.layers if il not in alias_of]
            h.host_bytes = g.host_bytes * len(keep) // len(g.layers); h.layers = keep
        gs.append(h)
    if alias_of:
        dev = sum(h.host_bytes for h in gs)
        for h in gs:
            h.dev_host_bytes = dev
    caches, group_of = [], {}
    for ig, g in enumerate(gs):
        n = mct.n_slots_of(g, size_mib, n_zero, n_expert_used)
        caches.append(GateLRU(g.layers, g.n_expert, n) if n > 0 else None)
        group_of.update((il, ig) for il in g.layers)
    pf = Prefetcher(gs[0].n_expert, ahead)
    pending = {}   # (phys layer, expert) -> True while prefetched and not yet used
    first = min(il for il, _, _ in records)
    acc = [0] * n_layer
    tokens = seen = up = cpu = hit = lookups = pf_bytes = pf_n = pf_used = 0
    for il, n_used, ids in records:
        n_tokens = len(ids) // n_used
        if il == first:
            seen += n_tokens; pf.recent = []
            if seen > skip:
                tokens += n_tokens
        count = seen > skip
        p = phys(il)
        g, c = gs[group_of[p]], caches[group_of[p]]
        if c is None or n_tokens > mct.MAX_BATCH or min(n_tokens * n_used, g.n_expert) > c.n_slots:
            if count:
                cpu += len(set(ids)) * g.expert_bytes
            continue
        u = sorted(set(ids))
        for e in u:
            if pending.pop((p, e), None) and c.slot_map[p][e] < c.n_slots and count:
                pf_used += 1

        def n_cpu(n_miss):
            v = n_miss * (share_q if c.n_filled == c.n_slots else 0) + acc[il]
            acc[il] = v & 0xFFFF
            return v >> 16
        n_fill, n_c = c.plan_gate(p, ids, n_used, n_zero, n_cpu, gate, admit_min, il == p)
        if count:
            up += n_fill * g.expert_bytes; cpu += n_c * g.expert_bytes
            hit += len(u) - n_fill - n_c; lookups += len(u)
        if n_tokens != 1:
            continue
        pf.observe(il, u)
        b, best = pf.predict(il, u, p_min, 16)
        if b is None:
            continue
        pb = phys(b)
        if pb not in group_of:
            continue
        gb, cb = gs[group_of[pb]], caches[group_of[pb]]
        if cb is None:
            continue
        budget = budget_mib * 2**20
        for e in best:
            if cb.slot_map[pb][e] < cb.n_slots or budget < gb.expert_bytes:
                continue
            # victim: not one of this step's experts (still to be computed) when the groups are the same
            s = cb.victim(p if cb is c else pb)
            vk = cb.key_of[s]
            if vk >= 0 and cb.crf_now(vk) >= evict_max:
                break
            if vk >= 0:
                cb.slot_map[vk // cb.n_expert][vk % cb.n_expert] = cb.n_slots
                pending.pop((vk // cb.n_expert, vk % cb.n_expert), None)
            else:
                cb.n_filled += 1
            key = pb * cb.n_expert + e
            cb.key_of[s] = key; cb.slot_map[pb][e] = s
            cb.move(s, cb.class_of(key) if cb.crf.get(key, 0.0) >= 1.0 else 0)
            pending[(pb, e)] = True
            budget -= gb.expert_bytes
            if count:
                pf_bytes += gb.expert_bytes; pf_n += 1
    tokens = max(tokens, 1)
    return (up / 2**30 / tokens, cpu / 2**30 / tokens, pf_bytes / 2**30 / tokens, hit / max(lookups, 1),
            pf_used / max(pf_n, 1))


def main_pf():
    ap = argparse.ArgumentParser(description="prefetch replay")
    ap.add_argument("traces", nargs="+"); ap.add_argument("--mib", default="3072,6144,9216")
    ap.add_argument("--share", default="0,0.5"); ap.add_argument("--loop", default="24:6:18")
    ap.add_argument("--skip", type=int, default=256); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--ahead", default="1,2"); ap.add_argument("--p-min", default="0.3,0.5")
    ap.add_argument("--budget-mib", type=float, default=8.0); ap.add_argument("--evict-max", type=float, default=1.0)
    a = ap.parse_args(sys.argv[2:])
    trace = mct.concat_traces(a.traces)
    first, lo, hi = map(int, a.loop.split(":"))
    alias_of = {il: lo + (il - first) % (hi - lo) for il in range(first, trace[0])} if a.loop else {}
    print(f"{mct.trace_tokens(trace)} tokens; alias on, gate {'on' if a.gate else 'off'}; budget {a.budget_mib} MiB/step, "
          f"evict below CRF {a.evict_max}")
    print(f"{'MiB':>6} {'share':>5} {'ahead':>5} {'p_min':>5} | {'stall GiB/t':>11} {'holder GiB/t':>12} {'prefetch GiB/t':>14} "
          f"{'hit':>6} {'pf used':>7}")
    for mib in map(int, a.mib.split(",")):
        for share in map(float, a.share.split(",")):
            u, c, h = replay(trace, mib, share, a.skip, alias_of, a.gate, 0.0)
            print(f"{mib:6d} {share:5.2f} {'-':>5} {'-':>5} | {u:11.3f} {c:12.3f} {0:14.3f} {h:6.1%} {'-':>7}")
            for ahead in map(int, a.ahead.split(",")):
                for p_min in map(float, a.p_min.split(",")):
                    u, c, pb, h, pu = replay_pf(trace, mib, share, a.skip, alias_of, a.gate, 0.0, ahead, p_min,
                                                a.budget_mib, a.evict_max)
                    print(f"{mib:6d} {share:5.2f} {ahead:5d} {p_min:5.2f} | {u:11.3f} {c:12.3f} {pb:14.3f} {h:6.1%} {pu:7.1%}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "prefetch":
    main_pf()
    sys.exit(0)


if __name__ == "__main__":
    main()
