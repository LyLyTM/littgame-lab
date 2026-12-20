import itertools
import math
import unittest
from fractions import Fraction

from littgame_lab.core import (
    Automaton, all_words, asymptotics, autocorrelation, borders,
    brute_dist, brute_joint, excess_g, first_difference, hit_stats,
    joint_dist, margin_tail, n0_uniform, overlap_polys, paper_series,
    score_dist, score_dist_upto, s_mul, win_counts, win_probs, word,
)

HALF = [Fraction(1, 2)] * 2


class TestBasics(unittest.TestCase):
    def test_word_and_borders(self):
        self.assertEqual(word("010"), (0, 1, 0))
        self.assertEqual(word("HT"), (1, 0))
        self.assertEqual(borders(word("010")), frozenset({1, 3}))
        self.assertEqual(borders(word("011")), frozenset({3}))
        self.assertEqual(borders(word("000")), frozenset({1, 2, 3}))

    def test_autocorrelation(self):
        self.assertEqual(autocorrelation(word("HH"), 2), 2 + 4)
        self.assertEqual(autocorrelation(word("HT"), 2), 4)
        self.assertEqual(autocorrelation(word("010"), 2), 2 + 8)
        self.assertEqual(autocorrelation(word("011"), 2), 8)

    def test_overlap_polys_examples(self):
        # Paper Section 3.1: HH vs HT gives a = u = z, b = v = 0 (counting).
        a, b, u, v = overlap_polys(word("HH"), word("HT"))
        self.assertEqual(a, {1: Fraction(1)})
        self.assertEqual(u, {1: Fraction(1)})
        self.assertEqual(b, {})
        self.assertEqual(v, {})
        a, b, u, v = overlap_polys(word("010"), word("011"))
        self.assertEqual(a, {2: Fraction(1)})
        self.assertEqual(u, {2: Fraction(1)})
        self.assertEqual(b, {})
        self.assertEqual(v, {})

    def test_n0(self):
        self.assertEqual(n0_uniform(word("HH"), word("HT")), 3)
        self.assertEqual(n0_uniform(word("010"), word("011")), 5)
        self.assertIsNone(n0_uniform(word("001"), word("100")))

    def test_automaton_matches_brute(self):
        for ell, q, n in [(2, 2, 10), (3, 2, 11), (3, 3, 8), (4, 2, 10)]:
            words = all_words(ell, q)
            for a, b in itertools.combinations(words[::max(1, len(words) // 6)], 2):
                self.assertEqual(score_dist(a, b, n, q=q),
                                 brute_dist(a, b, n, q))

    def test_joint_matches_brute(self):
        a, b = word("010"), word("011")
        self.assertEqual(joint_dist(a, b, 9, q=2), brute_joint(a, b, 9, 2))


class TestPaperTables(unittest.TestCase):
    def test_table1_hh_ht(self):
        dists = score_dist_upto(word("HH"), word("HT"), 8, q=2)
        self.assertEqual([win_counts(d)[0] for d in dists],
                         [0, 0, 1, 2, 4, 10, 21, 42, 89])
        self.assertEqual([win_counts(d)[2] for d in dists],
                         [0, 0, 1, 3, 6, 13, 28, 56, 113])
        self.assertEqual([2 ** n - 2 * win_counts(d)[2]
                          for n, d in enumerate(dists)],
                         [1, 2, 2, 2, 4, 6, 8, 16, 30])

    def test_table1_010_011(self):
        dists = score_dist_upto(word("010"), word("011"), 8, q=2)
        self.assertEqual([win_counts(d)[0] for d in dists],
                         [0, 0, 0, 1, 4, 10, 21, 41, 80])
        self.assertEqual([win_counts(d)[2] for d in dists],
                         [0, 0, 0, 1, 4, 11, 25, 51, 100])
        # p_B drops from 51/128 at n=7 to 50/128 at n=8 (paper, Sec. 1.1)
        self.assertEqual(Fraction(win_counts(dists[7])[2], 2 ** 7),
                         Fraction(51, 128))
        self.assertEqual(Fraction(win_counts(dists[8])[2], 2 ** 8),
                         Fraction(50, 128))

    def test_table2_margins(self):
        dists = score_dist_upto(word("010"), word("011"), 12, q=2)
        expected = {
            1: [1, 4, 10, 20, 35, 59, 105, 204],
            2: [-1, -4, -9, -14, -14, -3, 21, 52],
            3: [0, 0, -1, -6, -20, -49, -97, -164],
            4: [0, 0, 0, 0, -1, -7, -28, -84],
            5: [0, 0, 0, 0, 0, 0, -1, -8],
        }
        for k, row in expected.items():
            self.assertEqual([margin_tail(dists[n], k) for n in range(5, 13)],
                             row)

    def test_hundred_tosses(self):
        pa, pt, pb = win_probs(word("HH"), word("HT"), 100, q=2)
        self.assertAlmostEqual(float(pb), 0.4858, places=4)
        self.assertAlmostEqual(float(pa), 0.4576, places=4)

    def test_margin_example_000_010(self):
        # Paper Section 9: n = 4 distributions of the winning margins.
        jd = joint_dist(word("000"), word("010"), 4, q=2)
        self.assertEqual(jd.get((2, 0), 0), 1)
        self.assertEqual(jd.get((1, 0), 0), 2)
        self.assertEqual(jd.get((0, 1), 0), 4)


class TestTheorem1Exhaustive(unittest.TestCase):
    def check(self, ell, q, n_max):
        for a, b in itertools.combinations(all_words(ell, q), 2):
            ca, cb = autocorrelation(a, q), autocorrelation(b, q)
            dists = score_dist_upto(a, b, n_max, q=q)
            leads = [win_counts(d)[2] - win_counts(d)[0] for d in dists]
            if ca == cb:
                self.assertTrue(all(l == 0 for l in leads), (a, b))
            else:
                sgn = 1 if ca > cb else -1
                n0 = n0_uniform(a, b)
                self.assertTrue(all(sgn * l == 0 for l in leads[:n0]), (a, b))
                self.assertEqual(sgn * leads[n0], 1, (a, b))
                self.assertTrue(all(sgn * l > 0 for l in leads[n0:]), (a, b))
                for n, d in enumerate(dists):
                    wa, tie, wb = win_counts(d)
                    if n > 0:
                        self.assertLess(2 * max(wa, wb), q ** n, (a, b, n))

    def test_binary_ell2_to_5(self):
        self.check(2, 2, 25)
        self.check(3, 2, 25)
        self.check(4, 2, 25)
        self.check(5, 2, 20)

    def test_ternary(self):
        self.check(2, 3, 20)
        self.check(3, 3, 16)

    def test_joint_exchangeable_iff_a_eq_b(self):
        for a, b in itertools.combinations(all_words(4, 2), 2):
            jd = joint_dist(a, b, 10, q=2)
            sym = all(jd.get((i, j), 0) == jd.get((j, i), 0)
                      for i in range(11) for j in range(11))
            pa, pb, _, _ = overlap_polys(a, b)
            self.assertEqual(sym, pa == pb, (a, b))

    def test_bounded_score_r1_zero(self):
        # HT vs TH and 001 vs 100: R(1) = 0, score in {-1, 0, 1} forever.
        for A, B, tie in [("HT", "TH", Fraction(1, 2)),
                          ("001", "100", Fraction(5, 8))]:
            a, b = word(A), word(B)
            self.assertEqual(asymptotics(a, b, HALF)["R1"], 0.0)
            for n in (10, 50, 120):
                d = score_dist(a, b, n, q=2)
                self.assertTrue(set(d) <= {-1, 0, 1})
                self.assertEqual(Fraction(d[0], 2 ** n), tie)


class TestSeriesIdentities(unittest.TestCase):
    def check_series(self, a, b, order=14, q=None, weights=None):
        ps = paper_series(a, b, order, q=q, weights=weights)
        dists = score_dist_upto(a, b, order, q=q, weights=weights)
        for n, d in enumerate(dists):
            wa, tie, wb = win_counts(d)
            self.assertEqual(ps["W_A"][n], wa)
            self.assertEqual(ps["W_B"][n], wb)
            self.assertEqual(ps["lead"][n], wb - wa)
            total = wa + tie + wb
            self.assertEqual(ps["M_B"][n], total - 2 * wb)
            var = sum(c * dif * dif for dif, c in d.items())
            self.assertEqual(ps["var"][n], var)

    def test_series_uniform(self):
        self.check_series(word("HH"), word("HT"), q=2)
        self.check_series(word("010"), word("011"), q=2)
        self.check_series(word("0001"), word("0110"), q=2)
        self.check_series((0, 1, 2), (2, 1, 0), q=3)

    def test_series_weighted(self):
        w = [Fraction(1, 3), Fraction(1, 3), Fraction(1, 6), Fraction(1, 6)]
        self.check_series(word("2002"), word("0220"), weights=w)

    def test_xy_series_hh_ht(self):
        # Paper Sec. 3.3: x = z + z^4 + z^5 + z^6 + 3 z^7 + ...,
        # y = z^2 + z^3 + z^4 + 2 z^5 + 3 z^6 + ... (counting, gamma=2)
        ps = paper_series(word("HH"), word("HT"), 8, q=2)
        self.assertEqual(ps["x"][:8],
                         [Fraction(v) for v in (0, 1, 0, 0, 1, 1, 1, 3)])
        self.assertEqual(ps["y"][:8],
                         [Fraction(v) for v in (0, 0, 1, 1, 1, 2, 3, 4)])

    def test_lemma20_excess_series(self):
        a, b = word("010"), word("011")
        order = 14
        ps = paper_series(a, b, order, q=2)
        dists = score_dist_upto(a, b, order, q=2)
        for m in (1, 2, 3):
            factor = [Fraction(0)] * (order + 1)
            for i in range(m):
                term = [Fraction(0)] * (order + 1)
                term[0] = Fraction(1)
                for _ in range(i):
                    term = s_mul(term, ps["x"])
                for _ in range(m - 1 - i):
                    term = s_mul(term, ps["y"])
                factor = [f + t for f, t in zip(factor, term)]
            rhs = s_mul(ps["lead"], factor)
            self.assertEqual(rhs, [excess_g(d, m) for d in dists])

    def test_variance_hh_ht(self):
        for n in (1, 2, 10, 50):
            d = score_dist(word("HH"), word("HT"), n, q=2)
            var = Fraction(sum(c * dif * dif for dif, c in d.items()), 2 ** n)
            self.assertEqual(var, Fraction(n - 1, 2))


class TestConvexOrder(unittest.TestCase):
    def test_g_m_nonnegative_ell4(self):
        for a, b in itertools.combinations(all_words(4, 2), 2):
            if autocorrelation(a, 2) <= autocorrelation(b, 2):
                continue
            for d in score_dist_upto(a, b, 18, q=2):
                for m in range(6):
                    self.assertGreaterEqual(excess_g(d, m), 0)
                wa, tie, wb = win_counts(d)
                lhs = sum(c * dif * dif * (1 if dif < 0 else -1)
                          for dif, c in d.items() if dif != 0)
                self.assertGreaterEqual(lhs, 2 * (wb - wa))

    def test_corollary22_thresholds(self):
        # 010 vs 011: n0 = 5, d = 2; margin-k advantage starts at
        # n0 + (k-2) d for Alice, equality before.
        dists = score_dist_upto(word("010"), word("011"), 16, q=2)
        for k in range(2, 6):
            start = 5 + (k - 2) * 2
            for n in range(start):
                self.assertEqual(margin_tail(dists[n], k), 0)
            self.assertLess(margin_tail(dists[start], k), 0)


class TestGeneralLaws(unittest.TestCase):
    def test_theorem10_example(self):
        w = [Fraction(1, 3), Fraction(1, 3), Fraction(1, 6), Fraction(1, 6)]
        a, b = word("2002"), word("0220")
        self.assertEqual(first_difference(a, b, w), (3, Fraction(1, 108)))
        expected = {6: (Fraction(13, 1458), Fraction(13, 1458)),
                    7: (Fraction(406, 34992), Fraction(407, 34992)),
                    8: (Fraction(250, 17496), Fraction(251, 17496)),
                    9: (Fraction(2671, 157464), Fraction(2684, 157464))}
        for n, (pa, pb) in expected.items():
            got_a, _, got_b = win_probs(a, b, n, weights=w)
            self.assertEqual((got_a, got_b), (pa, pb))

    def test_biased_coin_reversal(self):
        h = Fraction(1, 5)
        w = [1 - h, h]  # P(T), P(H)
        a, b = word("HTTTTH"), word("TTHHTT")
        pa10, _, pb10 = win_probs(a, b, 10, weights=w)
        pa11, _, pb11 = win_probs(a, b, 11, weights=w)
        self.assertLess(pb10, pa10)   # Alice leads at 10
        self.assertGreater(pb11, pa11)  # Bob leads at 11
        # Paper formulas: pB-pA at 10 is -pi h^2 t^2, pi = h^2 t^4.
        pi = h ** 2 * (1 - h) ** 4
        self.assertEqual(pb10 - pa10, -pi * h ** 2 * (1 - h) ** 2)

    def test_five_letter_reversal(self):
        w = [Fraction(x, 300) for x in (100, 100, 10, 1, 89)]
        a, b = word("01301"), word("20102")
        pa8, _, pb8 = win_probs(a, b, 8, weights=w)
        pa9, _, pb9 = win_probs(a, b, 9, weights=w)
        self.assertGreater(pb8, pa8)
        self.assertLess(pb9, pa9)
        self.assertTrue(all(x <= Fraction(1, 3) for x in w))

    def test_late_reversal_at_485(self):
        # H = 1/6, T = 1/2, third letter 1/3: Alice leads 10..484,
        # Bob from 485 (paper Sec. 11, exact computation to n = 3000).
        a, b = word("HTTTTH"), word("TTHHTT")
        dists = score_dist_upto(a, b, 520, q=3, weights=[3, 1, 2])
        signs = []
        for d in dists:
            wa, tie, wb = win_counts(d)
            signs.append((wb > wa) - (wb < wa))
        self.assertTrue(all(s == -1 for s in signs[10:485]))
        self.assertTrue(all(s == 1 for s in signs[485:521]))

    def test_weighted_a_eq_b_exchangeable(self):
        # 110 vs 011: a = b = 0 for every biased coin, joint symmetric.
        w = [Fraction(4, 5), Fraction(1, 5)]
        jd = joint_dist(word("110"), word("011"), 12, weights=w)
        for (i, j), c in jd.items():
            self.assertEqual(jd.get((j, i), 0), c)


class TestHitStatsAndAsymptotics(unittest.TestCase):
    def test_repeat_probability_equal_timing_differs(self):
        stats = hit_stats(word("HH"), word("HT"), HALF)
        self.assertEqual(stats["U1"], Fraction(1, 2))
        self.assertEqual(stats["V1"], Fraction(1, 2))
        self.assertEqual(stats["mean_gap_AA"], Fraction(1))
        self.assertEqual(stats["mean_gap_BB"], Fraction(3))
        stats = hit_stats(word("0101"), word("0011"), HALF)
        self.assertEqual(stats["U1"], stats["V1"])
        self.assertLess(stats["mean_gap_AA"], stats["mean_gap_BB"])

    def test_u1_eq_v1_all_ell4(self):
        for a, b in itertools.combinations(all_words(4, 2), 2):
            stats = hit_stats(a, b, HALF)
            self.assertEqual(stats["U1"], stats["V1"], (a, b))

    def test_asymptotics_hh_ht(self):
        a, b = word("HH"), word("HT")
        asym = asymptotics(a, b, HALF)
        self.assertAlmostEqual(asym["lead"], 1 / (2 * math.sqrt(math.pi)),
                               places=12)
        pa, pt, pb = win_probs(a, b, 1600, q=2)
        self.assertAlmostEqual(float(pb - pa) * 40, asym["lead"], places=3)
        self.assertAlmostEqual(float(pt) * 40, asym["tie"], places=3)
        # leading terms at n = 100: 0.4859 / 0.4577 (paper Sec. 11)
        self.assertAlmostEqual(0.5 - asym["half_minus_pB"] / 10, 0.4859,
                               places=4)
        self.assertAlmostEqual(0.5 - asym["half_minus_pA"] / 10, 0.4577,
                               places=4)

    def test_penney_beatable_litt_not(self):
        # Every binary word of length 3, 4 can be beaten in the Penney
        # first-hit race, but the minimum-autocorrelation class is
        # unbeatable in Litt's game.
        for ell in (3, 4):
            words = all_words(ell, 2)
            for b in words:
                self.assertTrue(any(
                    hit_stats(a, b, HALF)["first_hit_A"] > Fraction(1, 2)
                    for a in words if a != b))
            min_auto = min(autocorrelation(wd, 2) for wd in words)
            unbeatable = [wd for wd in words
                          if autocorrelation(wd, 2) == min_auto]
            self.assertTrue(unbeatable)
            for b in unbeatable:
                for a in words:
                    if a == b:
                        continue
                    pa, pt, pb = win_probs(a, b, 40, q=2)
                    self.assertLessEqual(pa, pb)


if __name__ == "__main__":
    unittest.main()
