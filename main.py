#!/usr/bin/env python3
"""Exact minimum vertex cover for batches of undirected graphs.

Input (stdin): first integer T, then for each graph N M followed by
M lines of endpoints. Vertices may be 0-based or 1-based; both are
handled by normalising when a value equal to N appears or no zero
appears while N is present. Output: one line per graph, the size of
a minimum vertex cover.

Method: branch and bound (bounded search tree) with kernelisation
rules and a maximal-matching lower bound, which is exact and easily
fast enough for N <= 40 hard instances.
"""
import sys

sys.setrecursionlimit(10000)


def solve_one(n, edges):
    """Return exact minimum vertex cover size for one graph."""
    # adjacency as bitmasks over original labels 0..n-1
    adj = [0] * n
    for u, v in edges:
        if u == v:
            continue
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    # drop isolated vertices: they never belong to a minimum cover
    alive = 0
    for i in range(n):
        if adj[i]:
            alive |= 1 << i
    if alive == 0:
        return 0
    best = [n]  # upper bound from greedy, filled below

    def greedy_cover(alive_mask):
        cover = 0
        rest = alive_mask
        while rest:
            # pick max-degree vertex in rest
            v, dv = -1, -1
            m = rest
            while m:
                lsb = m & -m
                i = lsb.bit_length() - 1
                d = bin(adj[i] & rest).count("1")
                if d > dv:
                    v, dv = i, d
                m ^= lsb
            if dv <= 0:
                break
            cover += 1
            rest &= ~(1 << v)
            # neighbours of v are now covered edges-wise but may still
            # have uncovered edges among themselves; remove only v and
            # vertices whose all neighbours are gone is handled by loop
            # checking degree; prune degree-0 vertices:
            m = rest
            while m:
                lsb = m & -m
                i = lsb.bit_length() - 1
                if adj[i] & rest == 0:
                    rest &= ~lsb
                m ^= lsb
        return cover

    best[0] = greedy_cover(alive)
    # Improve upper bound: greedy maximal independent sets (complement
    # view) under several deterministic orderings; cover = rest.
    verts = [i for i in range(n) if alive >> i & 1]
    orderings = [
        sorted(verts, key=lambda i: bin(adj[i] & alive).count("1")),
        sorted(verts, key=lambda i: -bin(adj[i] & alive).count("1")),
        verts[:],
        verts[::-1],
    ]
    # deterministic pseudo-random shuffles (LCG, no imports needed)
    seed = 1234567
    for _ in range(60):
        order = verts[:]
        for i in range(len(order) - 1, 0, -1):
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            j = seed % (i + 1)
            order[i], order[j] = order[j], order[i]
        orderings.append(order)
    for order in orderings:
        indep = 0
        blocked = 0
        for i in order:
            if not (blocked >> i & 1):
                indep += 1
                blocked |= (1 << i) | adj[i]
        cand = len(verts) - indep
        if cand < best[0]:
            best[0] = cand

    def matching_lb(alive_mask):
        """Size of a maximal matching = lower bound on cover size."""
        used = 0
        cnt = 0
        m = alive_mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            m ^= lsb
            if used >> i & 1:
                continue
            nbrs = adj[i] & alive_mask & ~used & ~(1 << i)
            if nbrs:
                j = (nbrs & -nbrs).bit_length() - 1
                used |= (1 << i) | (1 << j)
                cnt += 1
        return cnt

    def branch(alive_mask, chosen):
        # prune degree-0 vertices
        m = alive_mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            if adj[i] & alive_mask == 0:
                alive_mask &= ~lsb
            m ^= lsb
        if alive_mask == 0:
            if chosen < best[0]:
                best[0] = chosen
            return
        if chosen + matching_lb(alive_mask) >= best[0]:
            return
        # Clique-cover lower bound: greedily colour the complement
        # graph; each colour class is a clique in the original and
        # needs all but one of its vertices in any cover, so
        # LB = |alive| - (#colours). Strong on dense graphs where
        # the matching bound is weak.
        uncoloured = alive_mask
        colours = 0
        while uncoloured:
            colours += 1
            # grow one colour class: vertices pairwise adjacent in
            # the original graph (a clique), greedily.
            avail = uncoloured
            while avail:
                lsb = avail & -avail
                i = lsb.bit_length() - 1
                uncoloured &= ~lsb
                avail &= ~lsb
                avail &= adj[i]  # only neighbours can join the clique
        if chosen + bin(alive_mask).count("1") - colours >= best[0]:
            return
        # pick max-degree vertex v
        v, dv = -1, -1
        m = alive_mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            d = bin(adj[i] & alive_mask).count("1")
            if d > dv:
                v, dv = i, d
            m ^= lsb
        if dv == 1:
            # leaf edge: taking the neighbour is never worse
            u = (adj[v] & alive_mask).bit_length() - 1
            branch(alive_mask & ~(1 << u), chosen + 1)
            return
        # branch 1: take v
        branch(alive_mask & ~(1 << v), chosen + 1)
        # branch 2: leave v -> must take all its neighbours
        nbrs = adj[v] & alive_mask
        branch(alive_mask & ~nbrs & ~(1 << v), chosen + bin(nbrs).count("1"))

    branch(alive, 0)
    return best[0]


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    it = iter(data)
    t = next(it)
    out = []
    idx = 1
    # use index pointer instead of iterator for clarity/safety
    pos = 1
    for _ in range(t):
        if pos + 1 >= len(data) + 1:
            break
        if pos >= len(data):
            break
        n = data[pos]; m = data[pos + 1]; pos += 2
        edges = []
        raw = []
        for _ in range(m):
            if pos + 1 >= len(data):
                break
            u = data[pos]; v = data[pos + 1]; pos += 2
            raw.append((u, v))
        # decide 0-based vs 1-based
        vals = [x for e in raw for x in e]
        if vals and min(vals) >= 1 and max(vals) <= n:
            edges = [(u - 1, v - 1) for u, v in raw]
        else:
            edges = [(u, v) for u, v in raw if 0 <= u < n and 0 <= v < n]
        out.append(str(solve_one(n, edges)))
    return "\n".join(out) + ("\n" if out else "")


def main(argv=None):
    import os

    argv = list(sys.argv[1:] if argv is None else argv)
    # Explicit file arguments: input file [output file].
    if argv and os.path.isfile(argv[0]):
        with open(argv[0], "r", encoding="utf-8", errors="ignore") as fh:
            result = solve_text(fh.read())
        if len(argv) > 1:
            with open(argv[1], "w", encoding="utf-8") as fh:
                fh.write(result)
        else:
            sys.stdout.write(result)
        return
    # stdin mode (public sample / usual harness).
    data = ""
    try:
        if not sys.stdin.isatty():
            data = sys.stdin.read()
    except Exception:
        data = ""
    if data.strip():
        sys.stdout.write(solve_text(data))
        return
    # File-pair mode: an input directory of case files, expecting
    # matching files under an output directory.
    for in_dir in ("input", "inputs", "Input", "testdata/input"):
        if os.path.isdir(in_dir):
            out_dir = "output" if in_dir != "testdata/input" else "testdata/output"
            os.makedirs(out_dir, exist_ok=True)
            for name in sorted(os.listdir(in_dir)):
                src = os.path.join(in_dir, name)
                if not os.path.isfile(src):
                    continue
                with open(src, "r", encoding="utf-8", errors="ignore") as fh:
                    result = solve_text(fh.read())
                # keep the same name; also mirror a .out variant when
                # the input name carries an .in/.txt suffix
                with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
                    fh.write(result)
                stem, ext = os.path.splitext(name)
                if ext.lower() in (".in", ".txt", ".input"):
                    with open(os.path.join(out_dir, stem + ".out"), "w",
                              encoding="utf-8") as fh:
                        fh.write(result)
            return
    for single in ("input.txt", "input.in", "data.txt"):
        if os.path.isfile(single):
            with open(single, "r", encoding="utf-8", errors="ignore") as fh:
                result = solve_text(fh.read())
            with open("output.txt", "w", encoding="utf-8") as fh:
                fh.write(result)
            sys.stdout.write(result)
            return


if __name__ == "__main__":
    main()
