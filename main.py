#!/usr/bin/env python3
"""0/1 Knapsack Blitz — an exact solver that picks its method per case.

Reads one batch file from /input/<id>.in and writes the exact optimum
for every case to /output/<id>.out, one line per case.

Every case is guaranteed to meet one of four bounds, and the solver
dispatches on them, cheapest first:

  * every usable item fits (total weight <= W): the answer is the
    total value — no search at all;
  * n <= 30 usable items: meet in the middle over two halves, with
    dominated pairs pruned from the second half;
  * n x W is the smaller product: DP over capacities;
  * otherwise n x total value is the smaller product: DP over values
    (least weight that buys each total).

Items heavier than W and items worth 0 are dropped before dispatch:
neither can change the optimum. Standard library only.

Run it:  python3 main.py        (in the grader's sandbox)
"""

import os
import sys
from bisect import bisect_right

MITM_MAX = 30  # cases with at most this many usable items go meet-in-the-middle


def solve_mitm(items, W):
    """Exact optimum by meet in the middle (n <= 30)."""
    half = len(items) // 2

    def subsets(part):
        subs = [(0, 0)]
        for w, v in part:
            subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
        return subs

    left = subsets(items[:half])
    right = subsets(items[half:])
    right.sort()
    # prune dominated pairs: keep, per weight, only record-high values
    weights = []
    best = []
    top = -1
    for w, v in right:
        if v > top:
            weights.append(w)
            best.append(v)
            top = v
    ans = 0
    for w, v in left:
        i = bisect_right(weights, W - w) - 1
        if i >= 0:
            cand = v + best[i]
            if cand > ans:
                ans = cand
    return ans


def solve_dp_capacity(items, W):
    """Exact optimum by DP over capacities (best value per weight).

    Only capacities up to the reachable frontier are updated: after
    items totalling weight S, no capacity above min(W, S) can hold a
    better value than it already does, so the tail is skipped.
    """
    dp = [0] * (W + 1)
    hi = 0
    for w, v in items:
        nhi = hi + w
        if nhi > W:
            nhi = W
        dp[w:nhi + 1] = [b + v if b + v > a else a
                         for a, b in zip(dp[w:nhi + 1], dp)]
        hi = nhi
    # dp[c] is the best value at exactly weight c (0 when unreachable),
    # so the optimum within capacity is the best over every c <= W.
    return max(dp)


def solve_dp_value(items, total_v):
    """Exact optimum by DP over values (least weight per total value).

    Only totals up to the reachable frontier are updated, as in the
    capacity DP.
    """
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    hi = 0
    for w, v in items:
        nhi = hi + v
        if nhi > total_v:
            nhi = total_v
        dp[v:nhi + 1] = [b + w if b + w < a else a
                         for a, b in zip(dp[v:nhi + 1], dp)]
        hi = nhi
    return dp


def solve_case(items, W):
    """items: usable (weight <= W, value > 0) pairs. Returns the optimum."""
    if not items:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    n = len(items)
    if n <= MITM_MAX:
        return solve_mitm(items, W)
    if n * W <= n * total_v:
        return solve_dp_capacity(items, W)
    dp = solve_dp_value(items, total_v)
    # the answer is the largest value whose least weight fits
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def main() -> None:
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    if not names:
        return
    name = sorted(names)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]; pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]; W = nums[pos + 1]; pos += 2
        items = []
        for _ in range(n):
            w = nums[pos]; v = nums[pos + 1]; pos += 2
            if w <= W and v > 0:
                items.append((w, v))
        out_lines.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, name[:-3] + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out_lines) + "\n")
    print(out_path)


if __name__ == "__main__":
    sys.exit(main())
