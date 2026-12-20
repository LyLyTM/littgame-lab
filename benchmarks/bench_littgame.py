"""Benchmark / exploration tables for littgame-lab (exact arithmetic).

Run: python3 benchmarks/bench_littgame.py
"""

import itertools
import math
import random
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from littgame_lab.core import (  # noqa: E402
    all_words, asymptotics, autocorrelation, excess_g, first_difference,
    hit_stats, joint_dist, margin_tail, n0_uniform, overlap_polys,
    paper_series, score_dist, score_dist_upto, s_mul, win_counts,
    win_probs, word,
)

HALF = [Fraction(1, 2)] * 2
fmt = lambda w: "".join(map(str, w))  # noqa: E731


def table(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()

    table("1. Table 1 of the paper (win counts, fair coin)")
    for A, B in [("HH", "HT"), ("010", "011")]:
        dists = score_dist_upto(word(A), word(B), 8, q=2)
        print(A, "vs", B)
        print("  A wins ", [win_counts(d)[0] for d in dists])
        print("  B wins ", [win_counts(d)[2] for d in dists])
        print("  lead   ", [win_counts(d)[2] - win_counts(d)[0] for d in dists])
        print("  margin ", [2 ** n - 2 * win_counts(d)[2]
                             for n, d in enumerate(dists)])
    pa, pt, pb = win_probs(word("HH"), word("HT"), 100, q=2)
    print(f"  HH vs HT, n=100: pA={float(pa):.4f} tie={float(pt):.4f} "
          f"pB={float(pb):.4f} (paper: 0.4576 / 0.4858)")

    table("2. Theorem 1 exhaustive (equal before n0, lead 1 string at n0, "
          "strict after, p < 1/2)")
    for ell, q, n_max in [(2, 2, 30), (3, 2, 30), (4, 2, 30), (5, 2, 24),
                          (2, 3, 24), (3, 3, 21), (3, 4, 18)]:
        bad = eq = uneq = 0
        n0s = Counter()
        for a, b in itertools.combinations(all_words(ell, q), 2):
            ca, cb = autocorrelation(a, q), autocorrelation(b, q)
            dists = score_dist_upto(a, b, n_max, q=q)
            leads = [win_counts(d)[2] - win_counts(d)[0] for d in dists]
            if ca == cb:
                eq += 1
                bad += any(l != 0 for l in leads)
            else:
                uneq += 1
                sgn = 1 if ca > cb else -1
                n0 = n0_uniform(a, b)
                n0s[n0] += 1
                bad += any(sgn * l != 0 for l in leads[:n0])
                bad += sgn * leads[n0] != 1
                bad += any(sgn * l <= 0 for l in leads[n0:])
                bad += any(2 * max(win_counts(d)[0], win_counts(d)[2]) >= q ** n
                           for n, d in enumerate(dists) if n > 0)
        print(f"  ell={ell} q={q} n<={n_max}: equal {eq}, unequal {uneq}, "
              f"violations {bad}, n0 dist {dict(sorted(n0s.items()))}")

    table("3. Equal autocorrelation: joint exchangeability, R(1), "
          "bounded-score pairs")
    for ell in (2, 3, 4, 5):
        rows, r0 = [], []
        for a, b in itertools.combinations(all_words(ell, 2), 2):
            if autocorrelation(a, 2) != autocorrelation(b, 2):
                continue
            asym = asymptotics(a, b, HALF)
            pa, pt, pb = win_probs(a, b, 50, q=2)
            rows.append((float(pt), a, b, asym["R1"]))
            if asym["R1"] == 0:
                r0.append((fmt(a), fmt(b)))
        rows.sort()
        print(f"  ell={ell}: {len(rows)} equal pairs, R(1)=0 pairs {r0}, "
              f"tie(50) min {rows[0][0]:.3f} ({fmt(rows[0][1])}v{fmt(rows[0][2])}) "
              f"max {rows[-1][0]:.3f} ({fmt(rows[-1][1])}v{fmt(rows[-1][2])}), "
              f"R(1) dist {dict(sorted(Counter(r[3] for r in rows).items()))}")
    for A, B in [("HT", "TH"), ("001", "100"), ("000", "111")]:
        a, b = word(A), word(B)
        line = []
        for n in (20, 100, 200):
            d = score_dist(a, b, n, q=2)
            var = sum(c * dif * dif for dif, c in d.items()) / 2 ** n
            pa, pt, pb = win_probs(a, b, n, q=2)
            line.append(f"n={n} range[{min(d)},{max(d)}] var={var:.3f} "
                        f"tie={float(pt):.3f}")
        print(f"  {A} vs {B}: " + " | ".join(line))

    table("4. Generating-function identities (3.9)-(3.12), variance, "
          "Lemma 20")
    cases = [(word("HH"), word("HT"), dict(q=2)),
             (word("010"), word("011"), dict(q=2)),
             (word("0001"), word("0110"), dict(q=2)),
             ((0, 1, 2), (2, 1, 0), dict(q=3)),
             (word("2002"), word("0220"),
              dict(weights=[Fraction(1, 3), Fraction(1, 3),
                            Fraction(1, 6), Fraction(1, 6)]))]
    for a, b, kw in cases:
        order = 16
        ps = paper_series(a, b, order, **kw)
        dists = score_dist_upto(a, b, order, **kw)
        ok = all(
            ps["W_A"][n] == win_counts(d)[0]
            and ps["W_B"][n] == win_counts(d)[2]
            and ps["lead"][n] == win_counts(d)[2] - win_counts(d)[0]
            and ps["M_B"][n] == sum(win_counts(d)) - 2 * win_counts(d)[2]
            and ps["var"][n] == sum(c * dif * dif for dif, c in d.items())
            for n, d in enumerate(dists))
        print(f"  {fmt(a)} vs {fmt(b)} {list(kw)}: identities to order "
              f"{order} exact: {ok}")
    ps = paper_series(word("HH"), word("HT"), 8, q=2)
    print("  HH/HT x coeffs", [int(c) for c in ps["x"]],
          "y coeffs", [int(c) for c in ps["y"]],
          "(paper: x=z+z^4+z^5+z^6+3z^7, y=z^2+z^3+z^4+2z^5+3z^6)")

    table("5. Table 2 margins and Corollary 22 (010 vs 011, n0=5, d=2)")
    dists = score_dist_upto(word("010"), word("011"), 16, q=2)
    for k in range(1, 6):
        first = next((n for n in range(17) if margin_tail(dists[n], k) < 0),
                     None)
        print(f"  k={k}:", [margin_tail(dists[n], k) for n in range(5, 13)],
              " first Alice margin lead at n =", first)

    table("6. Convex order (Theorem 21): g_m >= 0, second-moment bound")
    bad = pairs = 0
    min_ratio = None
    for a, b in itertools.combinations(all_words(4, 2), 2):
        if autocorrelation(a, 2) <= autocorrelation(b, 2):
            continue
        pairs += 1
        for d in score_dist_upto(a, b, 20, q=2):
            bad += any(excess_g(d, m) < 0 for m in range(6))
            wa, tie, wb = win_counts(d)
            lhs = sum(c * dif * dif * (1 if dif < 0 else -1)
                      for dif, c in d.items() if dif != 0)
            bad += lhs < 2 * (wb - wa)
            if wb > wa:
                ratio = lhs / (2 * (wb - wa))
                min_ratio = ratio if min_ratio is None else min(min_ratio, ratio)
    print(f"  ell=4, {pairs} oriented pairs, n<=20: violations {bad}, "
          f"min second-moment ratio lhs/(2 lead) = {min_ratio:.3f}")

    table("7. Next-hit statistics: U(1) = V(1), timing differs")
    for A, B in [("HH", "HT"), ("010", "011"), ("000", "001"),
                 ("0101", "0011"), ("0000", "0101")]:
        s = hit_stats(word(A), word(B), HALF)
        print(f"  {A} vs {B}: U(1)={s['U1']} V(1)={s['V1']} "
              f"E[gap AA]={s['mean_gap_AA']} E[gap BB]={s['mean_gap_BB']} "
              f"first-hit A={s['first_hit_A']}")
    cnt = tot = 0
    for a, b in itertools.combinations(all_words(4, 2), 2):
        if autocorrelation(a, 2) == autocorrelation(b, 2):
            continue
        tot += 1
        under, over = ((a, b) if autocorrelation(a, 2) > autocorrelation(b, 2)
                       else (b, a))
        cnt += hit_stats(under, over, HALF)["first_hit_A"] > Fraction(1, 2)
    print(f"  ell=4: first hit favors the Litt underdog in {cnt}/{tot} pairs")

    table("8. Lead probability extremes by word length (binary)")
    for ell in (3, 4, 5):
        pairs = [(a, b) for a, b in itertools.combinations(all_words(ell, 2), 2)
                 if autocorrelation(a, 2) != autocorrelation(b, 2)]
        for n in (20, 50, 100):
            vals = []
            for a, b in pairs:
                wa, tie, wb = win_counts(score_dist(a, b, n, q=2))
                vals.append((abs(wb - wa) / 2 ** n, a, b, tie / 2 ** n))
            vals.sort()
            print(f"  ell={ell} n={n}: min {vals[0][0]:.4f} "
                  f"({fmt(vals[0][1])}v{fmt(vals[0][2])}) max {vals[-1][0]:.4f} "
                  f"({fmt(vals[-1][1])}v{fmt(vals[-1][2])}, "
                  f"tie {vals[-1][3]:.3f})")

    table("9. Non-monotonicity of the favorite's win probability")
    for ell in (3, 4, 5):
        drops = []
        for a, b in itertools.combinations(all_words(ell, 2), 2):
            if autocorrelation(a, 2) <= autocorrelation(b, 2):
                continue
            dists = score_dist_upto(a, b, 30, q=2)
            pb = [win_counts(d)[2] / 2 ** n for n, d in enumerate(dists)]
            drops.append((max(pb[n - 1] - pb[n] for n in range(1, 31)), a, b))
        drops.sort(reverse=True)
        print(f"  ell={ell}: {sum(1 for d in drops if d[0] > 1e-12)}/"
              f"{len(drops)} oriented pairs have a drop by n=30; largest "
              f"{drops[0][0]:.4f} ({fmt(drops[0][1])}v{fmt(drops[0][2])})")

    table("10. Cross-overlaps move the size, never the sign "
          "(same a, b shifts, ell=5, n=30)")
    groups = defaultdict(list)
    for a, b in itertools.combinations(all_words(5, 2), 2):
        pa, pb, pu, pv = overlap_polys(a, b)
        if pa == pb:
            continue
        wa, tie, wb = win_counts(score_dist(a, b, 30, q=2))
        groups[(tuple(sorted(pa)), tuple(sorted(pb)))].append(
            abs(wb - wa) / 2 ** 30)
    for k, v in sorted(groups.items()):
        if len(v) >= 10:
            print(f"  a-shifts {k[0]} b-shifts {k[1]}: {len(v)} pairs, "
                  f"lead prob in [{min(v):.4f}, {max(v):.4f}] "
                  f"(spread x{max(v) / min(v):.2f})")

    table("11. Alphabet size: constant word vs low-autocorrelation word, n=60")
    for q in range(2, 8):
        a = (0, 0, 0, 0)
        b = (0, 1, 0, 1) if q == 2 else (0, 1, 0, 2)
        pa, pt, pb = win_probs(a, b, 60, q=q)
        print(f"  q={q}: pA={float(pa):.4f} tie={float(pt):.4f} "
              f"pB={float(pb):.4f} lead={float(pb - pa):.4f} n0={n0_uniform(a, b)}")

    table("12. Theorem 10: weighted example and random laws with "
          "max letter prob <= 1/3")
    w = [Fraction(1, 3), Fraction(1, 3), Fraction(1, 6), Fraction(1, 6)]
    a, b = word("2002"), word("0220")
    print("  2002 vs 0220 first difference", first_difference(a, b, w))
    for n in range(6, 10):
        pa, pt, pb = win_probs(a, b, n, weights=w)
        print(f"    n={n}: pA={pa} pB={pb}")
    rng = random.Random(11)
    bad = checked = dom = rev = 0
    for _ in range(400):
        q = rng.choice([3, 4, 5])
        ell = rng.choice([3, 4, 5])
        raw = [rng.randint(2, 6) for _ in range(q)]
        if max(raw) / sum(raw) > 1 / 3:
            continue
        weights = [Fraction(r, sum(raw)) for r in raw]
        base = [rng.randrange(q) for _ in range(ell)]
        perm = base[:]
        rng.shuffle(perm)
        a, b = tuple(base), tuple(perm)
        if a == b:
            continue
        pa_, pb_, _, _ = overlap_polys(a, b, weights)
        if pa_ == pb_:
            continue
        checked += 1
        dists = score_dist_upto(a, b, 30, weights=weights)
        signs = []
        for d in dists:
            wa, tie, wb = win_counts(d)
            bad += wa >= Fraction(1, 2) or wb >= Fraction(1, 2)
            signs.append((wb > wa) - (wb < wa))
        nz = [s for s in signs if s]
        rev += any(nz[i] != nz[i - 1] for i in range(1, len(nz)))
        s, c = first_difference(a, b, weights)
        bad += signs[ell + s] != (1 if c > 0 else -1)
        bad += any(signs[n] != 0 for n in range(ell + s))
        if c < 0:
            pa_, pb_, c = pb_, pa_, -c
        neg = sum(max(Fraction(0),
                      -(pa_.get(j, Fraction(0)) - pb_.get(j, Fraction(0))))
                  for j in range(s + 1, ell))
        theta = Fraction(1, 6) if len(set(a if signs[ell + s] > 0 else b)) == 1 \
            else Fraction(1, 2)
        if neg <= theta * c:
            dom += 1
            want = 1 if signs[ell + s] > 0 else -1
            bad += any(signs[n] == -want for n in range(ell + s, 31))
    print(f"  random laws: checked {checked}, dominance condition holds "
          f"{dom}, reversals by n=30 {rev}, violations {bad}")

    table("13. Reversals: biased coin, five letters, late reversal at 485")
    h = Fraction(1, 5)
    a, b = word("HTTTTH"), word("TTHHTT")
    for n in (10, 11, 12):
        pa, pt, pb = win_probs(a, b, n, weights=[1 - h, h])
        print(f"  biased h=1/5 n={n}: pB-pA={float(pb - pa):+.6f}")
    w5 = [Fraction(x, 300) for x in (100, 100, 10, 1, 89)]
    a5, b5 = word("01301"), word("20102")
    for n in (8, 9, 12):
        pa, pt, pb = win_probs(a5, b5, n, weights=w5)
        print(f"  five letters n={n}: pB-pA={float(pb - pa):+.3e} "
              f"(max letter prob 1/3)")
    dists = score_dist_upto(a, b, 1600, q=3, weights=[3, 1, 2])
    signs = []
    for d in dists:
        wa, tie, wb = win_counts(d)
        signs.append((wb > wa) - (wb < wa))
    changes = [n for n in range(1, 1601)
               if signs[n] != 0 and signs[n] != signs[n - 1]]
    print(f"  H=1/6 T=1/2 other=1/3: sign changes at n={changes} "
          f"(Alice leads 10..484, Bob from 485)")
    weights = [Fraction(1, 2), Fraction(1, 6), Fraction(1, 3)]
    asym = asymptotics(a, b, weights)
    pa_, pb_, _, _ = overlap_polys(a, b, weights)
    deriv = sum(j * (pa_.get(j, Fraction(0)) - pb_.get(j, Fraction(0)))
                for j in range(1, 6))
    pred = 2 * float(deriv) / (8 * math.sqrt(math.pi * asym["pi"] * asym["R1"]))
    print(f"  a(1)=b(1)={asym['a1']:.5f}, (a-b)'(1)={deriv}, predicted "
          f"lead ~ {pred:.5f} n^-3/2")
    for n in (100, 400, 800, 1600):
        wa, tie, wb = win_counts(dists[n])
        lead = (wb - wa) / 6 ** n
        print(f"    n={n}: lead*n^1.5 = {lead * n ** 1.5:+.5f}")
    rev = tot = 0
    examples = []
    for a6, b6 in itertools.combinations(all_words(6, 2), 2):
        if sum(a6) != sum(b6):
            continue
        pa_, pb_, _, _ = overlap_polys(a6, b6, [Fraction(4, 5), Fraction(1, 5)])
        if pa_ == pb_:
            continue
        tot += 1
        dists6 = score_dist_upto(a6, b6, 60,
                                 weights=[Fraction(4, 5), Fraction(1, 5)])
        nz = []
        for d in dists6:
            wa, tie, wb = win_counts(d)
            s = (wb > wa) - (wb < wa)
            if s:
                nz.append(s)
        if any(nz[i] != nz[i - 1] for i in range(1, len(nz))):
            rev += 1
            examples.append((fmt(a6), fmt(b6)))
    print(f"  biased coin h=1/5, ell=6 equal-#ones pairs: {rev}/{tot} "
          f"reverse by n=60 {examples[:4]}")

    table("14. Theorem 23 asymptotics: scaled lead / tie / margin")
    for A, B in [("HH", "HT"), ("010", "011"), ("000", "010")]:
        a, b = word(A), word(B)
        asym = asymptotics(a, b, HALF)
        print(f"  {A} vs {B}: a(1)={asym['a1']} b(1)={asym['b1']} "
              f"R(1)={asym['R1']} lead coeff {asym['lead']:.4f} "
              f"tie coeff {asym['tie']:.4f} var rate {asym['var_rate']}")
        for n in (25, 100, 400, 1600):
            pa, pt, pb = win_probs(a, b, n, q=2)
            print(f"    n={n}: lead*sqrt(n)={float(pb - pa) * math.sqrt(n):.4f} "
                  f"tie*sqrt(n)={float(pt) * math.sqrt(n):.4f} "
                  f"(1/2-pB)*sqrt(n)={(0.5 - float(pb)) * math.sqrt(n):.4f} "
                  f"(pred {asym['half_minus_pB']:.4f})")

    table("15. Penney first-hit race vs Litt ranking (best responses)")
    for ell in (3, 4):
        words = all_words(ell, 2)
        penney = sum(1 for b in words if any(
            hit_stats(a, b, HALF)["first_hit_A"] > Fraction(1, 2)
            for a in words if a != b))
        litt = sum(1 for b in words if any(
            autocorrelation(a, 2) < autocorrelation(b, 2)
            for a in words if a != b))
        min_auto = min(autocorrelation(wd, 2) for wd in words)
        champs = [fmt(wd) for wd in words if autocorrelation(wd, 2) == min_auto]
        print(f"  ell={ell}: beatable in Penney {penney}/{len(words)}, "
              f"beatable in Litt {litt}/{len(words)}, "
              f"unbeatable class (autocorr {min_auto}): {champs}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
