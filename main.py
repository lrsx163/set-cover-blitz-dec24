# Exact minimum set cover, batch form.
#
# Input file: T, then per instance "U M" and M lines "k e1 ... ek".
# Output file: one line per instance, the fewest subsets covering
# 0..U-1, or -1 when some element is in no subset.
#
# Gate: read /input/<id>.in, write /output/<id>.out, one plain
# decimal answer per line (minimum subsets, or -1), LF-terminated.
# Deterministic: fixed LCG seed, sorted tie-breaks, no network.
# Method: subsets as bit masks (U <= 40). Dominated subsets are
# dropped and elements renumbered rarest-first, so the lowest set bit
# of the uncovered mask is a good branching element. A lower bound
# (packing + fractional-packing dual weights + largest-sizes sum) and
# a randomized-greedy upper bound bracket the answer; an
# iterative-deepening DFS then decides each k in between, branching
# over the subsets that cover the rarest uncovered element, pruning
# with the same bounds, dominated gains, and a failed-state memo.
import os


def solve(U, raw):
    full = (1 << U) - 1
    union = 0
    for s in raw:
        union |= s
    if union != full:
        return -1
    # Dedupe, drop empty, keep only maximal subsets.
    sets = list({s for s in raw if s})
    sets.sort(key=lambda s: (-s.bit_count(), s))
    maximal = []
    for s in sets:
        for t in maximal:
            if s & t == s:
                break
        else:
            maximal.append(s)
    sets = maximal
    sizes = sorted((s.bit_count() for s in sets), reverse=True)
    maxsize = sizes[0]
    if maxsize == U:
        return 1
    prefix = [0]
    for z in sizes:
        prefix.append(prefix[-1] + z)
    # Renumber elements by degree ascending: rarest gets bit 0.
    deg = [0] * U
    for s in sets:
        m = s
        while m:
            b = m & -m
            deg[b.bit_length() - 1] += 1
            m ^= b
    order = sorted(range(U), key=lambda e: deg[e])
    pos = [0] * U
    for i, e in enumerate(order):
        pos[e] = i
    rsets = []
    elems = []
    for s in sets:
        r = 0
        es = []
        m = s
        while m:
            b = m & -m
            e = pos[b.bit_length() - 1]
            r |= 1 << e
            es.append(e)
            m ^= b
        rsets.append(r)
        elems.append(es)
    sets = rsets
    cand = [[] for _ in range(U)]       # element -> subset masks
    cand_idx = [[] for _ in range(U)]   # element -> subset indices
    for i, s in enumerate(sets):
        for e in elems[i]:
            cand[e].append(s)
            cand_idx[e].append(i)
    # conflict[e]: every element sharing a subset with e.
    conflict = [0] * U
    for e in range(U):
        c = 0
        for s in cand[e]:
            c |= s
        conflict[e] = c
    # Dual weights: w[e] >= 0 with sum of w over any subset <= 1, so
    # sum of w over uncovered elements lower-bounds subsets needed.
    # Start uniform, then one coordinate-ascent sweep raises each
    # weight to the slack of its tightest subset.
    w = [1.0 / maxsize] * U
    load = [len(es) / maxsize for es in elems]
    for el in range(U):
        delta = min(1.0 - load[i] for i in cand_idx[el])
        if delta > 1e-12:
            w[el] += delta
            for i in cand_idx[el]:
                load[i] += delta
    # Byte-chunk tables for weight sums of a mask.
    tables = []
    for chunk in range(5):
        tab = [0.0] * 256
        base = chunk * 8
        for v in range(1, 256):
            b = v & -v
            e = base + b.bit_length() - 1
            tab[v] = tab[v ^ b] + (w[e] if e < U else 0.0)
        tables.append(tab)
    t0, t1, t2, t3, t4 = tables

    def wsum(u):
        return (t0[u & 255] + t1[(u >> 8) & 255] + t2[(u >> 16) & 255]
                + t3[(u >> 24) & 255] + t4[u >> 32])

    # Packing lower bound: greedily take rarest uncovered element,
    # discard everything conflicting with it; each taken element
    # needs its own subset.
    c = 0
    uu = full
    while uu:
        b = uu & -uu
        c += 1
        uu &= ~conflict[b.bit_length() - 1]
    wf = wsum(full)
    lb = c
    wlb = int(wf)
    if wf - wlb > 1e-9:
        wlb += 1
    if wlb > lb:
        lb = wlb
    while prefix[lb] < U:
        lb += 1
    # Upper bound: randomized rarest-element greedy paths (fixed LCG,
    # deterministic). Often optimal, leaving only an infeasibility
    # proof for k = lb .. ub-1.
    ub = U + 1
    state = 987654321
    for r in range(24):
        u = full
        n = 0
        while u:
            e = (u & -u).bit_length() - 1
            best_s = 0
            best_key = -1
            for s in cand[e]:
                pcg = (s & u).bit_count()
                if r:
                    state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
                    key = pcg * 16 + (state >> 28)
                else:
                    key = pcg * 16
                if key > best_key:
                    best_key = key
                    best_s = s
            u &= ~best_s
            n += 1
            if n >= ub:
                break
        if not u and n < ub:
            ub = n
            if ub == lb:
                return ub
    failed = {}
    cand_t = tuple(tuple(x) for x in cand)
    conflict_t = tuple(conflict)
    sets_t = tuple(sets)
    prefix_t = tuple(prefix)

    def dfs(u, k, wu, cand=cand_t, conflict=conflict_t, sets=sets_t,
            prefix=prefix_t, failed=failed,
            t0=t0, t1=t1, t2=t2, t3=t3, t4=t4):
        if not u:
            return True
        if k == 1:
            for s in sets:
                if u & ~s == 0:
                    return True
            return False
        if wu > k + 1e-9:
            return False
        pc = u.bit_count()
        if pc > prefix[k]:
            return False
        f = failed.get(u)
        if f is not None and f >= k:
            return False
        # Packing bound on the uncovered set.
        c = 0
        uu = u
        while uu:
            b = uu & -uu
            c += 1
            if c > k:
                failed[u] = k
                return False
            uu &= ~conflict[b.bit_length() - 1]
        # Branch on the rarest uncovered element. A chosen subset
        # must gain at least pc - (sum of k-1 largest sizes) new
        # elements; gains are packed as (gain_count << 40) | mask.
        e = (u & -u).bit_length() - 1
        need = pc - prefix[k - 1]
        gains = []
        for s in cand[e]:
            g = s & u
            pcg = g.bit_count()
            if pcg >= need:
                gains.append((pcg << 40) | g)
        if not gains:
            failed[u] = k
            return False
        gains.sort(reverse=True)
        kept = []
        for code in gains:
            g = code & 0xFFFFFFFFFF
            for h in kept:
                if g & h == g:
                    break
            else:
                kept.append(g)
        for g in kept:
            wg = (t0[g & 255] + t1[(g >> 8) & 255] + t2[(g >> 16) & 255]
                  + t3[(g >> 24) & 255] + t4[g >> 32])
            if dfs(u & ~g, k - 1, wu - wg):
                return True
        failed[u] = k
        return False

    for k in range(lb, ub):
        if dfs(full, k, wf):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = list(map(int, fh.read().split()))
    answers = []
    i = 1
    for _ in range(data[0]):
        U = data[i]
        M = data[i + 1]
        i += 2
        raw = []
        for _ in range(M):
            k = data[i]
            i += 1
            mask = 0
            for e in data[i:i + k]:
                mask |= 1 << e
            i += k
            raw.append(mask)
        answers.append(str(solve(U, raw)))
    out_path = os.path.join(out_dir, name[:-3] + ".out")
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
