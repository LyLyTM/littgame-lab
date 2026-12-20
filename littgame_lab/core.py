"""Exact small-scale simulation of Litt's game (arXiv:2612.29309).

Two players pick distinct words A, B of equal length ell over a finite
alphabet.  A random string is read; each player scores one point per
(possibly overlapping) occurrence of their word.  The paper proves that
for uniform letters the word with smaller autocorrelation
[X|X]_q = sum_{k in Cor(X)} q^k wins strictly more often at every string
length n >= n0 = 2*ell - max(Cor(A) triangle Cor(B)), ties in win
probability before n0, leads by exactly one string at n0, and never
reaches win probability 1/2.  For general letter laws with P(A) = P(B)
the first difference is at n = ell + s (s = first shift where the
weighted self-overlaps a, b differ) with size c*pi; if no letter has
probability > 1/3 both win probabilities stay below 1/2, and the
ordering persists under a dominance condition on later overlap
differences.  Without it the advantage can reverse.  The player who
wins less often wins by more (convex order), and long-string asymptotics
split the tie loss in the ratio (1-a(1)+b(1)) : (1+a(1)-b(1)).

Everything here is exact: integer string counts for uniform letters,
Fraction weights for general letter laws, and truncated power series
with Fraction coefficients for the generating-function identities
(3.6), (3.9)-(3.12) and Lemma 20 of the paper.  Standard library only.
"""

from fractions import Fraction
from itertools import product
import math

__all__ = [
    "word", "borders", "autocorrelation", "overlap_poly", "overlap_polys",
    "first_difference", "n0_uniform", "Automaton", "score_dist",
    "score_dist_upto", "win_counts", "win_probs", "joint_dist",
    "brute_dist", "brute_joint", "series_from_poly", "s_add", "s_mul",
    "s_div", "paper_series", "excess_g", "margin_tail", "asymptotics",
    "all_words", "pairs_by_autocorr", "hit_stats",
]


def word(s):
    """'010' -> (0, 1, 0); 'HT' -> (1, 0) with H=1, T=0."""
    out = []
    for ch in s:
        if ch.isdigit():
            out.append(int(ch))
        elif ch == "H":
            out.append(1)
        elif ch == "T":
            out.append(0)
        else:
            raise ValueError(f"bad letter {ch!r}")
    return tuple(out)


def borders(x):
    """Cor(X): lengths k in 1..ell with prefix_k(X) == suffix_k(X)."""
    ell = len(x)
    return frozenset(k for k in range(1, ell + 1) if x[:k] == x[ell - k:])


def autocorrelation(x, q):
    return sum(q ** k for k in borders(x))


def _check_pair(a, b):
    if len(a) != len(b):
        raise ValueError("words must have equal length")
    if a == b:
        raise ValueError("words must be distinct")


def overlap_poly(x, y, weights=None):
    """o_XY as dict shift -> weight, for shifts 1 <= j < ell where Y can
    follow X at shift j (suffix of X of length ell-j = prefix of Y).

    weights=None gives the uniform counting weight 1 per overlap
    (gamma = q).  Otherwise weights is a list of Fraction letter
    probabilities and the weight is P(last j letters of Y) (gamma = 1).
    """
    ell = len(x)
    out = {}
    for j in range(1, ell):
        if x[j:] == y[:ell - j]:
            if weights is None:
                out[j] = Fraction(1)
            else:
                w = Fraction(1)
                for ch in y[ell - j:]:
                    w *= weights[ch]
                out[j] = w
    return out


def overlap_polys(a, b, weights=None):
    """(a, b, u, v) = (o_AA, o_BB, o_AB, o_BA) as shift->weight dicts."""
    _check_pair(a, b)
    return (overlap_poly(a, a, weights), overlap_poly(b, b, weights),
            overlap_poly(a, b, weights), overlap_poly(b, a, weights))


def first_difference(a, b, weights=None):
    """(s, c) with a-b = c z^s + O(z^(s+1)), or None if a == b."""
    pa, pb, _, _ = overlap_polys(a, b, weights)
    for j in range(1, len(a)):
        c = pa.get(j, Fraction(0)) - pb.get(j, Fraction(0))
        if c != 0:
            return j, c
    return None


def n0_uniform(a, b):
    """Theorem 1 cutoff; None when autocorrelations are equal."""
    _check_pair(a, b)
    sym = borders(a) ^ borders(b)
    if not sym:
        return None
    return 2 * len(a) - max(sym)


class Automaton:
    """Aho-Corasick automaton for the two patterns A (delta -1) and
    B (delta +1).  A state is the longest suffix of the string read so
    far that is a proper prefix of A or B (the empty suffix included).
    """

    def __init__(self, a, b, q):
        _check_pair(a, b)
        self.a, self.b, self.q, self.ell = a, b, q, len(a)
        prefixes = {()}
        for pat in (a, b):
            for k in range(1, self.ell):
                prefixes.add(pat[:k])
        self.states = sorted(prefixes, key=lambda s: (len(s), s))
        self.index = {s: i for i, s in enumerate(self.states)}
        # trans[state][letter] = (next_state, delta)
        self.trans = []
        for s in self.states:
            row = []
            for ch in range(q):
                t = s + (ch,)
                delta = 0
                if t[-self.ell:] == a:
                    delta -= 1
                if t[-self.ell:] == b:
                    delta += 1
                nxt = ()
                for k in range(min(len(t), self.ell - 1), 0, -1):
                    if t[-k:] in prefixes:
                        nxt = t[-k:]
                        break
                row.append((self.index[nxt], delta))
            self.trans.append(row)
        self.start = self.index[()]


def _letter_weights(q, weights):
    if weights is None:
        return [1] * q
    return list(weights)


def score_dist(a, b, n, q=None, weights=None):
    """Exact distribution of N_B - N_A at string length n.

    Uniform letters: dict diff -> integer string count.
    weights given (Fractions summing to 1): dict diff -> Fraction.
    Integer weights are also accepted and give weighted counts.
    """
    if q is None:
        q = max(max(a), max(b)) + 1 if weights is None else len(weights)
    auto = Automaton(a, b, q)
    lw = _letter_weights(q, weights)
    cur = {(auto.start, 0): 1}
    for _ in range(n):
        nxt = {}
        for (st, d), c in cur.items():
            row = auto.trans[st]
            for ch in range(q):
                ns, delta = row[ch]
                key = (ns, d + delta)
                nxt[key] = nxt.get(key, 0) + c * lw[ch]
        cur = nxt
    out = {}
    for (_, d), c in cur.items():
        out[d] = out.get(d, 0) + c
    return out


def score_dist_upto(a, b, n_max, q=None, weights=None):
    """[dist_0, ..., dist_n_max] in one DP sweep."""
    if q is None:
        q = max(max(a), max(b)) + 1 if weights is None else len(weights)
    auto = Automaton(a, b, q)
    lw = _letter_weights(q, weights)
    cur = {(auto.start, 0): 1}
    dists = [{0: 1}]
    for _ in range(n_max):
        nxt = {}
        for (st, d), c in cur.items():
            row = auto.trans[st]
            for ch in range(q):
                ns, delta = row[ch]
                key = (ns, d + delta)
                nxt[key] = nxt.get(key, 0) + c * lw[ch]
        cur = nxt
        out = {}
        for (_, d), c in cur.items():
            out[d] = out.get(d, 0) + c
        dists.append(out)
    return dists


def win_counts(dist):
    """(A wins, ties, B wins) from a score-difference distribution."""
    wa = sum(c for d, c in dist.items() if d < 0)
    tie = dist.get(0, 0)
    wb = sum(c for d, c in dist.items() if d > 0)
    return wa, tie, wb


def win_probs(a, b, n, q=None, weights=None):
    dist = score_dist(a, b, n, q=q, weights=weights)
    wa, tie, wb = win_counts(dist)
    total = wa + tie + wb
    return Fraction(wa, total), Fraction(tie, total), Fraction(wb, total)


def joint_dist(a, b, n, q=None, weights=None):
    """Exact joint distribution of (N_A, N_B) at length n."""
    if q is None:
        q = max(max(a), max(b)) + 1 if weights is None else len(weights)
    auto = Automaton(a, b, q)
    lw = _letter_weights(q, weights)
    cur = {(auto.start, 0, 0): 1}
    for _ in range(n):
        nxt = {}
        for (st, na, nb), c in cur.items():
            row = auto.trans[st]
            for ch in range(q):
                ns, delta = row[ch]
                key = (ns, na + (delta < 0), nb + (delta > 0))
                nxt[key] = nxt.get(key, 0) + c * lw[ch]
        cur = nxt
    out = {}
    for (_, na, nb), c in cur.items():
        out[(na, nb)] = out.get((na, nb), 0) + c
    return out


def _occurrences(pat, s):
    ell = len(pat)
    return sum(1 for i in range(len(s) - ell + 1) if s[i:i + ell] == pat)


def brute_dist(a, b, n, q):
    """Oracle: enumerate all q^n strings, count occurrences naively."""
    out = {}
    for s in product(range(q), repeat=n):
        d = _occurrences(b, s) - _occurrences(a, s)
        out[d] = out.get(d, 0) + 1
    return out


def brute_joint(a, b, n, q):
    out = {}
    for s in product(range(q), repeat=n):
        key = (_occurrences(a, s), _occurrences(b, s))
        out[key] = out.get(key, 0) + 1
    return out


# --- truncated power series with Fraction coefficients ---------------------

def series_from_poly(poly, order):
    out = [Fraction(0)] * (order + 1)
    for j, c in poly.items():
        if j <= order:
            out[j] += c
    return out


def s_add(f, g, scale=Fraction(1)):
    return [x + scale * y for x, y in zip(f, g)]


def s_mul(f, g):
    order = len(f) - 1
    out = [Fraction(0)] * (order + 1)
    for i, x in enumerate(f):
        if x == 0:
            continue
        for j in range(order + 1 - i):
            if g[j]:
                out[i + j] += x * g[j]
    return out


def s_div(f, g):
    """f / g truncated; g must have nonzero constant term."""
    order = len(f) - 1
    out = [Fraction(0)] * (order + 1)
    for n in range(order + 1):
        acc = f[n] - sum(g[k] * out[n - k] for k in range(1, n + 1))
        out[n] = acc / g[0]
    return out


def _poly_series(poly, order):
    return series_from_poly(poly, order)


def paper_series(a, b, order, q=None, weights=None):
    """All series of Section 3 of the paper, truncated to `order`.

    Uniform letters use gamma = q (coefficients count strings);
    a general letter law uses gamma = 1 (coefficients are probabilities
    or expected values).  Returns a dict with a, b, u, v, L, S, R, J, P,
    E, G, D, C0, U, V, F_AB, F_BA, Z, H, x, y, K0, Q, W_A, W_B, M_B and
    the variance series 2SR/L^2.
    """
    ell = len(a)
    if weights is None:
        if q is None:
            q = max(max(a), max(b)) + 1
        gamma = Fraction(q)
        pi = Fraction(1, q ** ell)
    else:
        gamma = Fraction(1)
        pi = Fraction(1)
        for ch in a:
            pi *= weights[ch]
    pa, pb, pu, pv = overlap_polys(a, b, weights)
    A = _poly_series(pa, order)
    B = _poly_series(pb, order)
    Uu = _poly_series(pu, order)
    Vv = _poly_series(pv, order)
    one = series_from_poly({0: Fraction(1)}, order)
    L = series_from_poly({0: Fraction(1), 1: -gamma}, order)
    S = series_from_poly({ell: pi * gamma ** ell}, order)
    R = s_add(s_add(one, A), s_add(B, s_add(Uu, Vv), Fraction(-1)))
    # R = 1 + a + b - u - v
    R = [one[i] + A[i] + B[i] - Uu[i] - Vv[i] for i in range(order + 1)]
    J = [one[i] - A[i] + B[i] for i in range(order + 1)]
    ab = s_mul(A, B)
    uv = s_mul(Uu, Vv)
    P = [A[i] + ab[i] - uv[i] for i in range(order + 1)]
    Pp = [B[i] + ab[i] - uv[i] for i in range(order + 1)]
    E = [one[i] + A[i] + B[i] + ab[i] - uv[i] for i in range(order + 1)]
    G = [one[i] + A[i] + B[i] + 2 * ab[i] - 2 * uv[i]
         for i in range(order + 1)]
    D = s_add(s_mul(L, E), s_mul(S, s_add(one, R)))
    C0 = s_add(s_mul(L, G), [2 * c for c in s_mul(S, R)])
    # D U = L P + S R ; D V = L P' + S R ; D F_AB = L u + S ; D F_BA = L v + S
    U = s_div(s_add(s_mul(L, P), s_mul(S, R)), D)
    V = s_div(s_add(s_mul(L, Pp), s_mul(S, R)), D)
    F_AB = s_div(s_add(s_mul(L, Uu), S), D)
    F_BA = s_div(s_add(s_mul(L, Vv), S), D)
    Z = s_mul(F_AB, F_BA)
    # H - 1 = Z H + U V H (H - 1), H(0) = 1: solve coefficient by coefficient.
    UV = s_mul(U, V)
    H = [Fraction(0)] * (order + 1)
    H[0] = Fraction(1)
    for n in range(1, order + 1):
        # H_n = (Z H)_n + (UV (H^2 - H))_n ; terms involving H_n on the
        # right: Z_0 H_n + UV_0 (2 H_n) ; Z_0 = UV_0 = 0 since U, V, Z
        # have zero constant term (ell >= 2 or overlaps start at shift>=1
        # and S has order ell >= 1; for ell = 1, a = b = 0 handled too).
        acc = Fraction(0)
        for k in range(n + 1):
            acc += Z[k] * H[n - k]
        h2 = [sum(H[i] * H[m - i] for i in range(m + 1)) if m < n else None
              for m in range(n + 1)]
        for k in range(n + 1):
            m = n - k
            if m < n:
                acc += UV[k] * (h2[m] - H[m])
            elif UV[k]:
                # m == n means k == 0 and UV[0] = 0, so unreachable
                raise AssertionError("H recursion hit H_n term")
        H[n] = acc
    x = s_mul(U, H)
    y = s_mul(V, H)
    xy = s_mul(x, y)
    K0 = s_div(H, s_add(one, xy, Fraction(-1)))
    Q = s_div(D, K0)
    # W_B - W_A = S (a-b)/D * R/D * K0 H   (3.10)
    amb = [A[i] - B[i] for i in range(order + 1)]
    lead = s_mul(s_mul(s_mul(S, s_div(amb, D)), s_div(R, D)), s_mul(K0, H))
    # L W_B = S R (1-y)/Q ; L W_A = S R (1-x)/Q   (3.9)
    SR = s_mul(S, R)
    W_B = s_div(s_div(s_mul(SR, s_add(one, y, Fraction(-1))), Q), L)
    W_A = s_div(s_div(s_mul(SR, s_add(one, x, Fraction(-1))), Q), L)
    # M_B = G/C0 + 2 S (R/C0) (J/Q) y   (3.11)
    M_B = s_add(s_div(G, C0),
                s_mul(s_mul([2 * c for c in S], s_div(R, C0)),
                      s_mul(s_div(J, Q), y)))
    var_series = s_div([2 * c for c in SR], s_mul(L, L))
    return {
        "a": A, "b": B, "u": Uu, "v": Vv, "L": L, "S": S, "R": R, "J": J,
        "P": P, "Pp": Pp, "E": E, "G": G, "D": D, "C0": C0, "U": U, "V": V,
        "F_AB": F_AB, "F_BA": F_BA, "Z": Z, "H": H, "x": x, "y": y,
        "K0": K0, "Q": Q, "lead": lead, "W_A": W_A, "W_B": W_B, "M_B": M_B,
        "var": var_series, "gamma": gamma, "pi": pi,
    }


def excess_g(dist, m):
    """g_m = E[(N_A-N_B-m)^+] - E[(N_B-N_A-m)^+] times total weight."""
    return sum(c * (max(-d - m, 0) - max(d - m, 0)) for d, c in dist.items())


def margin_tail(dist, k):
    """#(B wins by >= k) - #(A wins by >= k), weighted."""
    return (sum(c for d, c in dist.items() if d >= k)
            - sum(c for d, c in dist.items() if d <= -k))


def asymptotics(a, b, weights):
    """Theorem 23 constants for a general letter law (floats).

    Returns dict with pi, a1, b1, R1 and the coefficients of n^-1/2 in
    1/2 - p_B, 1/2 - p_A, p_B - p_A (m = 0 case) and P(tie).
    """
    pa, pb, pu, pv = overlap_polys(a, b, weights)
    a1 = float(sum(pa.values()))
    b1 = float(sum(pb.values()))
    u1 = float(sum(pu.values()))
    v1 = float(sum(pv.values()))
    pi = 1.0
    for ch in a:
        pi *= float(weights[ch])
    R1 = 1.0 + a1 + b1 - u1 - v1
    if R1 <= 0:
        # Even game with R(1) = 0 (e.g. HT vs TH): score stays bounded,
        # tie probability does not vanish; Theorem 23 does not apply.
        return {"pi": pi, "a1": a1, "b1": b1, "u1": u1, "v1": v1,
                "R1": R1, "half_minus_pB": None, "half_minus_pA": None,
                "lead": None, "tie": None, "var_rate": 0.0}
    denom = 4.0 * math.sqrt(math.pi * pi * R1)
    return {
        "pi": pi, "a1": a1, "b1": b1, "u1": u1, "v1": v1, "R1": R1,
        "half_minus_pB": (1.0 - a1 + b1) / denom,
        "half_minus_pA": (1.0 + a1 - b1) / denom,
        "lead": (a1 - b1) / (2.0 * math.sqrt(math.pi * pi * R1)),
        "tie": 1.0 / (2.0 * math.sqrt(math.pi * pi * R1)),
        "var_rate": 2.0 * pi * R1,
    }


def all_words(ell, q):
    return list(product(range(q), repeat=ell))


def pairs_by_autocorr(ell, q):
    """All unordered distinct pairs grouped by autocorrelation comparison."""
    words = all_words(ell, q)
    groups = {"a_gt_b": [], "equal": [], "a_lt_b": []}
    for i, a in enumerate(words):
        for b in words[i + 1:]:
            ca, cb = autocorrelation(a, q), autocorrelation(b, q)
            key = "a_gt_b" if ca > cb else "equal" if ca == cb else "a_lt_b"
            groups[key].append((a, b))
    return groups


def _solve_linear(mat, rhs):
    """Exact Gaussian elimination over Fractions; mat is n x n."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def hit_stats(a, b, weights):
    """Exact next-hit statistics for a general letter law.

    Returns dict with, for a string ending in a hit of A (resp. B):
    prob_same = P(next hit is again A) (= U(1), resp. V(1)),
    mean_gap_same = E[gap | next hit is the same word],
    mean_gap = E[gap to next hit of either word];
    and first_hit_A = P(first hit of the whole string is A).
    Solved exactly as linear equations on the automaton states.
    """
    q = len(weights)
    auto = Automaton(a, b, q)
    ns = len(auto.states)

    def solve_from(start_state):
        # unknowns per state: pA = P(next hit is A), eA = E[gap * 1(next=A)],
        # e = E[gap].  Transitions with delta != 0 end the excursion.
        mat_p, rhs_p, mat_e, rhs_e, mat_g, rhs_g = [], [], [], [], [], []
        for st in range(ns):
            row_p = [Fraction(0)] * ns
            row_e = [Fraction(0)] * ns
            row_g = [Fraction(0)] * ns
            row_p[st] = row_e[st] = row_g[st] = Fraction(1)
            rp = re = rg = Fraction(0)
            for ch in range(q):
                nsx, delta = auto.trans[st][ch]
                w = weights[ch]
                if delta != 0:
                    if delta < 0:
                        rp += w
                        re += w  # gap contribution 1 step
                    rg += w
                else:
                    row_p[nsx] -= w
                    row_e[nsx] -= w
                    row_g[nsx] -= w
                    rg += w  # this step counts toward the gap
                    # eA: gap = 1 + rest, so add w * pA(next state) later
            mat_p.append(row_p); rhs_p.append(rp)
            mat_e.append(row_e); rhs_e.append(re)
            mat_g.append(row_g); rhs_g.append(rg)
        pA = _solve_linear(mat_p, rhs_p)
        # fix eA rhs: re += sum over non-terminal transitions w * pA[nsx]
        for st in range(ns):
            extra = Fraction(0)
            for ch in range(q):
                nsx, delta = auto.trans[st][ch]
                if delta == 0:
                    extra += weights[ch] * pA[nsx]
            rhs_e[st] += extra
        eA = _solve_linear(mat_e, rhs_e)
        gap = _solve_linear(mat_g, rhs_g)
        return pA[start_state], eA[start_state], gap[start_state]

    def state_after(pat):
        # longest proper prefix of A or B that is a suffix of pat
        best = ()
        for s in auto.states:
            if len(s) > len(best) and pat[len(pat) - len(s):] == s:
                best = s
        return auto.index[best]

    pA_after_A, eA_after_A, gap_after_A = solve_from(state_after(a))
    pA_after_B, eA_after_B, gap_after_B = solve_from(state_after(b))
    pA_first, _, _ = solve_from(auto.start)
    return {
        "U1": pA_after_A,
        "V1": 1 - pA_after_B,
        "mean_gap_AA": eA_after_A / pA_after_A if pA_after_A else None,
        "mean_gap_BB": (gap_after_B - eA_after_B) / (1 - pA_after_B)
                       if pA_after_B != 1 else None,
        "mean_gap_after_A": gap_after_A,
        "mean_gap_after_B": gap_after_B,
        "first_hit_A": pA_first,
    }
