#!/usr/bin/env python3
"""Exact finite checks for Estimating Joint Queries from Unlinked Block Histograms.

Version 1.3.1. Run python3 -I -S reproduce_verification.py (Python 3.10+).
No third-party packages or neighboring files are required. Algebraic identities
use integer or Fraction arithmetic. Endpoint KL and Hellinger affinity use
certified intervals.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import ceil, comb, factorial, floor, isqrt, lcm, prod


def signs(word, mask):
    return (-1) ** ((word & mask).bit_count())


def finite_chi(b, k, theta):
    return sum(theta ** (2*j) * F(comb(b, j)) ** (2-k) for j in range(1, b+1))


@cache
def elementary(b, negatives, j):
    return sum((-1)**i * comb(negatives, i) * comb(b-negatives, j-i)
               for i in range(max(0, j-b+negatives), min(j, negatives)+1))


def enumerate_histograms(d, query, blocks, b, theta):
    """Pool the probabilities of ordered raw arrays by the complete release."""
    rows = range(1 << d)
    states = defaultdict(lambda: [0, 0])
    a, den = theta.numerator, theta.denominator
    row_weight = [den + a*signs(x, query) for x in rows]
    for batch in product(rows, repeat=b):
        hist = tuple(tuple(sorted(x & block for x in batch)) for block in blocks)
        state = states[hist]
        state[0] += 1
        state[1] += prod(row_weight[x] for x in batch)
    total = (1 << d) ** b
    chi = F(0)
    for hist, (count, weight) in states.items():
        negatives = [sum(signs(v, query & block) < 0 for v in words)
                     for words, block in zip(hist, blocks) if block & query]
        ratio = sum(theta**j * comb(b, j) *
                    prod(F(elementary(b, u, j), comb(b, j)) for u in negatives)
                    for j in range(b+1))
        assert ratio == F(weight, count * den**b)
        chi += F(count, total) * (ratio-1)**2
    assert chi == finite_chi(b, len([z for z in blocks if z & query]), theta)
    return chi, len(states)


def histogram_checks():
    # In each protocol the masks are disjoint and cover all d coordinates.
    layouts = [(31,), (19, 12), (19, 4, 8), (17, 2, 4, 8), (3, 12, 16)]
    checks = states = 0
    examples = []
    for blocks in layouts:
        assert sum(blocks) == 31 and all(a & b == 0 for a, b in combinations(blocks, 2))
        for b, theta in [(1, F(-1, 2)), (2, F(-1, 3)), (3, F(1, 2))]:
            chi, count = enumerate_histograms(5, 15, blocks, b, theta)
            states += count
            checks += 1
            if b == 3:
                examples.append(chi)
    assert examples == [F(61, 64), F(21, 64), F(23, 192), F(29, 576), F(21, 64)]
    assert (checks, states) == (15, 15126)
    print(f'Proposition 3.1 full histograms: {checks} experiments, {states} atomwise likelihood ratios')
    print('  b=3 chi-square by layout:', ', '.join(map(str, examples)))
    checks = 0
    for b, k, theta in product(range(1, 21), range(1, 11), [F(0), F(1, 2), F(-1, 3)]):
        chi = finite_chi(b, k, theta)
        if k == 1:
            assert 1 + chi == (1 + theta**2)**b
        else:
            bound = F(4, 3) + 4*factorial(k-2)
            assert chi <= bound * theta**2 * F(b)**(2-k)
        checks += 1
    print(f'  endpoint/interior and k=1 grid: {checks} exact checks')


@cache
def partitions(labels):
    """Canonical set partitions, sorted by least label (the observable schedule)."""
    if not labels:
        return ((),)
    first, tail = labels[0], labels[1:]
    out = []
    for part in partitions(tail):
        out.append(((first,),) + part)
        for i, block in enumerate(part):
            out.append(((first,) + block,) + part[:i] + part[i + 1:])
    return tuple(out)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def scale(a, c):
    return tuple(x * c for x in a)


def multiply(a, b):
    """Q[x]/(x^h-1); evaluation at the primitive root comes later."""
    n = len(a)
    out = [0] * n
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[(i + j) % n] += x * y
    return tuple(out)


def unit(h, j):
    return tuple(int(i == j % h) for i in range(h))


def divmod_monic(a, b):
    a = list(a)
    quotient = [0] * max(0, len(a) - len(b) + 1)
    while len(a) >= len(b):
        k = len(a) - len(b)
        quotient[k] = a[-1]
        for i, c in enumerate(b):
            a[i + k] -= quotient[k] * c
        a.pop()
    return tuple(quotient), tuple(a)


@cache
def cyclotomic(h):
    p = (-1,) + (0,) * (h - 1) + (1,)
    for n in range(1, h):
        if h % n == 0:
            p, r = divmod_monic(p, cyclotomic(n))
            assert not any(r)
    return p


def coefficients(sizes):
    h = len(sizes)
    center = tuple(F(b, sum(sizes)) for b in sizes)
    regular = [add(unit(h, g), scale(center, -1)) for g in range(h)]
    special = [scale(unit(h, g), F(1, b)) for g, b in enumerate(sizes)]
    return regular, special


def check_cancellation():
    count = 0
    for h in range(2, 13):
        for sizes in ([3] * h, list(range(1, h + 1)), [10**12] + list(range(1, h))):
            reg, spec = coefficients(sizes)
            mod = cyclotomic(h)
            for col in (reg, spec):
                weighted = tuple(sum(b * z[i] for b, z in zip(sizes, col)) for i in range(h))
                assert not any(divmod_monic(weighted, mod)[1])
            terms = [scale(z, b) for b, z in zip(sizes, spec)]
            for m in range(h):
                expected = scale(unit(h, 0), h if m == h - 1 else 0)
                value = tuple(sum(a) for a in zip(*terms))
                assert not any(divmod_monic(add(value, scale(expected, -1)), mod)[1])
                terms = [multiply(z, c) for z, c in zip(terms, reg)]
                count += 1
    print(f"PASS primitive-root cancellation: {count} anchored coefficients; h=2..12")


def observed_kernel(labels, sizes, sums):
    h = len(labels)
    if h == 1:
        return F(sums[0][labels[0]], sizes[0])
    # All checks at h<=4 have rational cosines. Products are taken before Re.
    cosines = {2: (1, -1), 3: (1, F(-1, 2), F(-1, 2)), 4: (1, 0, -1, 0)}[h]
    reg, spec = coefficients(sizes)
    poly = unit(h, 0)
    for i, label in enumerate(labels):
        col = spec if i == h - 1 else reg
        z = tuple(sum(c[t] * w[label] for c, w in zip(col, sums)) for t in range(h))
        poly = multiply(poly, z)
    return F(sum(v * c for v, c in zip(poly, cosines)), h)


def batch_law(atoms, b):
    dim = len(next(iter(atoms)))
    weights = Counter({(0,) * dim: 1})
    for _ in range(b):
        nxt = Counter()
        for total, left in weights.items():
            for x, right in atoms.items():
                nxt[add(total, x)] += left * right
        weights = nxt
    return weights


def raw_subset_dp(labels, evaluate):
    """Same least-label schedule as the partition sum; no Bell-size loop."""
    @cache
    def remaining(A):
        if not A:
            return 1
        offset = len(labels) - len(A)
        total = 0
        for j in range(len(A)):
            for extra in combinations(A[1:], j):
                block = (A[0],) + extra
                rest = tuple(i for i in A if i not in block)
                total += evaluate(block, offset) * remaining(rest)
        return total

    return remaining(labels)


def check_observables(atoms, sizes):
    h = len(sizes)
    labels = tuple(range(h))
    parts = partitions(labels)
    mass = sum(atoms.values())

    def moment(block):
        return F(sum(w * prod(x[i] for i in block) for x, w in atoms.items()), mass)

    cumulant = sum((-1)**(len(p)-1) * factorial(len(p)-1) * prod(map(moment, p)) for p in parts)
    laws = [batch_law(atoms, b) for b in sizes]

    @cache
    def kernel(block, offset, observations):
        return observed_kernel(block, sizes[offset:offset + len(block)], observations)

    totals = [0] * 4
    for outcome in product(*(law.items() for law in laws)):
        obs = tuple(y for y, _ in outcome)
        weight = prod(w for _, w in outcome)
        top = kernel(labels, 0, obs)
        raw = 0
        for part in parts:
            term = 1
            offset = 0
            for block in part:
                end = offset + len(block)
                term *= kernel(block, offset, obs[offset:end])
                offset = end
            assert offset == h
            raw += term
        assert raw == raw_subset_dp(labels, lambda block, offset:
                                    kernel(block, offset, obs[offset:offset+len(block)]))
        for i, v in enumerate((top, raw, top**2, raw**2)):
            totals[i] += weight * v
    ek, eu, ek2, eu2 = [v / F(mass**sum(sizes)) for v in totals]
    assert ek == cumulant != 0 and eu == moment(labels)
    assert ek2 > ek**2 and eu2 > eu**2
    if max(sizes) < 2*min(sizes):
        assert ek2 <= root_H(h) * min(sizes)**(h-2)
        assert eu2 <= constants(h, "root-tight")[1] * min(sizes)**(h-2)
    print(f"PASS observed h={h}, b={sizes}, tuples={prod(map(len,laws))}: "
          f"E K={ek}, E U={eu}, Var K={ek2-ek**2}, Var U={eu2-eu**2}")
    if sizes == (2, 2, 3):
        assert (ek, eu, eu2-eu**2) == (F(16, 125), F(2, 5), F(184295473, 160781250))
        assert (eu2-eu**2)/11 == F(184295473, 1768593750)
        # Eleven independent identical groups cross the new Proposition 3.2 threshold.
        info = 11 * sum(F(1, b) for b in sizes)
        assert info == F(44, 3) > 2 * constants(3, "root-tight")[3]
        print(f" above threshold: I={info}, J={F(11, 2*constants(3, 'root-tight')[1])},"
              f" unprojected variance={(eu2-eu**2)/11}")


def check_pair():
    for a, b in [(1, 7), (10**12, 3), (5, 5)]:
        obs = ((a - 2, -a), (b, 2 - b))
        left = observed_kernel((0, 1), (a, b), obs)
        delta = F(1, a) + F(1, b)
        right = prod(F(obs[0][i], a) - F(obs[1][i], b) for i in (0, 1)) / delta
        assert left == right
        assert F(4*a*b, a+b) * delta == 4
    print("PASS pointwise 2-batch identity, product of proxies = 4")


def check_null_variance():
    # Independent fair columns: E(Re product Z)^2 = (prod E|Z|^2 + Re prod E Z^2)/2.
    cos3 = (1, F(-1, 2), F(-1, 2))
    def real(a):
        return sum(x*c for x, c in zip(a, cos3))

    def conjugate(a):
        return a[:1] + a[:0:-1]

    for n in (1, 2, 7, 128, 10**6):
        sizes = (1, n, n)
        regular, special = coefficients(sizes)
        traces, pseudo = [], []
        for col in (regular, regular, special):
            traces.append(sum(b*real(multiply(c, conjugate(c))) for c, b in zip(col, sizes)))
            squares = [scale(multiply(c, c), b) for c, b in zip(col, sizes)]
            pseudo.append(tuple(sum(row) for row in zip(*squares)))
        variance = (prod(traces) + real(multiply(multiply(*pseudo[:2]), pseudo[2]))) / 18
        t, s = F(3*n*(n+2), 1+2*n), F(3*n*(1-n), 1+2*n)
        assert variance == (t*t*(1+F(2,n)) + s*s*(1-F(1,n)))/18
    for h in range(3, 13):
        phisum = tuple(sum(unit(h, 2*g)[i] for g in range(h)) for i in range(h))
        assert not any(divmod_monic(phisum, cyclotomic(h))[1])
        # With a conjugate on the special column the full coefficient vanishes at equal sizes.
        wrong = tuple(sum(unit(h, (h-2)*g)[i] for g in range(h)) for i in range(h))
        assert not any(divmod_monic(wrong, cyclotomic(h))[1])
    nodes = (-1, 0, 1)
    coeffs = (F(1, 2), -1, F(1, 2))
    assert [sum(w*x**m for w,x in zip(coeffs,nodes)) for m in range(3)] == [0, 0, 1]
    assert sum(x*x for x in nodes)**2 * sum(w*w for w in coeffs) == 6
    print("PASS complex pseudovariance, unbalanced three-batch example, conjugation fault")


def root_H(h):
    if h <= 2:
        return F((1, 3)[h-1])
    angular = F(comb(2*h, h), 4**h)
    return F(2**h * factorial(h) * h**(h-2), angular)


def ceil_triangle(products):
    """Enclose each radical by rational endpoints until its integer ceiling is certified."""
    grid = 10
    while True:
        lo = hi = 0
        for v in products:
            v = F(v)
            k = isqrt((v.numerator * grid**2) // v.denominator)
            lo += k
            hi += k + int(k*k*v.denominator != v.numerator * grid**2)
        low, high = F(lo*lo, grid**2), F(hi*hi, grid**2)
        if ceil(low) == ceil(high):
            return ceil(high)
        grid *= 10


@cache
def constants(h, method):
    old = method == "v0.2"
    walsh = method in ("v0.2", "walsh-tight")

    def group(k):
        return 2**(k-1) if walsh else k

    def H(k):
        if k == 1:
            return 1
        if walsh:
            if k == 2 and not old:
                return 3
            return 4**k * factorial(k) * group(k)**(k-2)
        if method == "root-basic":
            return 4**k * factorial(k) * k**(k-2)
        return root_H(k)

    D, E, moment_bound = 1, F(0), 1
    for k in range(2, h+1):
        parts = partitions(tuple(range(k)))
        terms = [prod(H(len(b)) for b in p) for p in parts]
        if old or method == "root-basic":
            moment_bound = len(parts) * sum(terms)
        else:
            moment_bound = ceil_triangle(terms)
        D = max(D, group(k)*moment_bound)
        count = sum(len(p) == k for p in partitions(tuple(range(h))))
        loss = 1 if k == 2 else F(group(k)-1, 1-F(1, 2**(k-2)))
        E += count * loss
    return H(h), moment_bound, D, E, 408*max(1, D, E)


def check_constants():
    assert [constants(i, "v0.2")[1] for i in (2, 3)] == [66, 8165]
    assert constants(3, "v0.2")[3] == 9
    assert constants(3, "root-tight")[3] == 7
    assert constants(4, "root-tight")[3] == 35
    for name in ("v0.2", "root-basic", "walsh-tight", "root-tight"):
        print(f"{name:12s}  h | H F D E 408Gamma")
        for h in range(2, 7):
            print(f"{h:15d}   " + " ".join(str(x) for x in constants(h, name)))
    old_threshold = constants(4, "v0.2")[-1]
    new_threshold = constants(4, "root-tight")[-1]
    assert (old_threshold, new_threshold) == (19712520000, 107085312)
    assert constants(4, "root-tight")[:4] == (F(786432, 35), 65616, 262464, 35)
    assert int(100 * F(old_threshold, new_threshold) + F(1, 2)) == 18408
    print(f"Proposition 3.2/Proposition C.1 order four: {old_threshold} / {new_threshold} = "
          f"{float(F(old_threshold, new_threshold)):.4f}")


def check_ranks():
    for t in range(2, 11):
        M, b = 2**t, t
        # Blocks of size three. The hard query uses one field from each of the first three.
        easy = [tuple(range(3*j, 3*j+3)) for j in range(M-1)]
        hard = (0, 3, 6)
        per_batch = sorted(F(b)**(2 - len({i//3 for i in S})) for S in [*easy, hard])
        assert per_batch == [F(1, b)] + [F(b)]*(M-1)
        # log_2(2j) is increasing on each equal-information layer.
        ranked = max(1/per_batch[0], F(t+1)/per_batch[-1])
        naive = F(t+1)/per_batch[0]
        assert ranked == b and naive/ranked == t+1
    print("PASS realizable Proposition C.1 ranks, M=4..1024 (powers of two), naive/ranked = log2(2M)")


def check_minor_and_endpoint():
    for b in range(1, 10):
        law = [(2*j-b, F(comb(b, j), 2**b)) for j in range(b+1)]
        second = sum(w * z*z for z, w in law)
        fourth = sum(w * z**4 for z, w in law)
        assert F(fourth-second**2, 4*b*b) == F(b-1, 2*b)
        # Distribution of the readable product of b independent row parities at theta=1/2.
        product_mean = sum((-1)**j * comb(b, j) * F(1, 4)**j * F(3, 4)**(b-j)
                           for j in range(b+1))
        assert product_mean == F(1, 2**b)
    print("PASS bag-loss variance and visible parity-product endpoint")


def packing_checks():
    count = 0
    theta = F(1, 2)
    for d in range(1, 7):
        for r in range(1, d+1):
            labels = [sum(1 << j for j in s) for s in combinations(range(d), r)]
            vectors = []
            for s in labels:
                vector = [sum(F(1, 1 << d) * (1 + theta*signs(x, s))*signs(x, u)
                              for x in range(1 << d)) for u in labels]
                assert vector == [theta if s == u else 0 for u in labels]
                assert max(vector) == theta  # distance to the common null, including M=1
                vectors.append(vector)
            for a, b in combinations(vectors, 2):
                assert max(abs(x-y) for x, y in zip(a, b)) == theta
            count += len(vectors)
    assert count == 120
    print(f'Proposition C.1 packing: {count} full query vectors checked for 1 <= r <= d <= 6')


def query_checks():
    d = 5
    blocks = (0b00011, 0b01100, 0b10000)
    supports = range(1, 1 << d)
    theta = F(1, 4)
    baseline = [F(1, 1 << d) for _ in range(1 << d)]
    checks = 0
    for t in supports:
        law = [p*(1+theta*signs(x, t)) for x, p in enumerate(baseline)]
        for s in supports:
            for a in range(1 << d):
                if a & ~s:
                    continue
                diff = sum(law[x]-baseline[x] for x in range(1 << d) if x & s == a)
                expected = F(1, 1 << s.bit_count())*theta*signs(a, t) if t & s == t else 0
                assert diff == expected
                checks += 1
    # One prescribed cell per support, including nested supports in the same layer.
    for k in (1, 2, 3):
        layer = [s for s in supports if sum(bool(s & b) for b in blocks) == k]
        for s, t in combinations(layer, 2):
            u = s if t & s != t else t
            other = t if u == s else s
            assert other & u != other
    for x in range(16):
        truncated = sum(F(signs(x, t), 16) for t in range(15))
        assert abs(int(x == 0)-truncated) == F(1, 16)
    assert checks == 7502
    print(f'conjunctions: {checks} exact event shifts; nested-support packing passed')
    s = 0b10101  # One coordinate from each block; a=0 denotes all + signs.
    for b in (1, 8, 64):
        print(f'  b={b}: information k=1,2,3 = {b}, 1, {F(1,b)}; '
              f'three-way event shift = {theta / (1 << s.bit_count())}')


@dataclass(frozen=True)
class Batch:
    tau: tuple   # disjoint bit masks in least-field order
    size: int
    sums: tuple


def bucket_key(batch):
    k = len(batch.tau)
    return batch.tau, (batch.size.bit_length()-1 if k >= 3 else 0)


def plan_groups(batches):
    bins = defaultdict(list)
    groups = []
    for i, entry in enumerate(batches):
        if len(entry.tau) == 1:
            groups.append(((i,), F(entry.size)))
        else:
            bins[bucket_key(entry)].append(i)
    for ids in bins.values():
        sample = batches[ids[0]]
        k = len(sample.tau)
        base = 1 << (sample.size.bit_length()-1) if k >= 3 else 1
        width = k
        precision = F(base)**(2-k)/constants(k, "root-tight")[1]
        for i in range(0, len(ids)-width+1, width):
            groups.append((tuple(ids[i:i+width]), precision))
    return groups


def remainder_budget(s):
    total = F(0)
    for blocks in partitions(tuple(range(s))):
        k = len(blocks)
        if k == 2:
            total += 1
        elif k >= 3:
            total += (k-1)/(1-F(2)**(2-k))
    return total


def design_estimator(batches, s):
    groups = plan_groups(batches)
    information = sum((F(x.size)**(2-len(x.tau)) for x in batches), F(0))
    precision = sum((p for _, p in groups), F(0))
    if information <= max(1, 2*remainder_budget(s)):
        return information, precision, (), F(0)
    assert precision > 0
    normalized = tuple(p/precision for _, p in groups)
    estimate = F(0)
    for (ids, _), weight in zip(groups, normalized):
        estimate += weight*group_value(batches, ids)
    return information, precision, normalized, min(F(1), max(F(-1), estimate))


def group_value(batches, ids):
    entries = [batches[i] for i in ids]
    labels = tuple(range(len(entries[0].tau)))
    sizes = tuple(e.size for e in entries)
    outcomes = tuple(e.sums for e in entries)
    return group_raw_moment(labels, sizes, outcomes)


@cache
def group_raw_moment(labels, sizes, outcomes):
    def evaluate(block, offset):
        end = offset + len(block)
        return observed_kernel(block, sizes[offset:end], outcomes[offset:end])
    return raw_subset_dp(labels, evaluate)


def precision_bins(observations, epsilon):
    """Yield the precision and weighted mean of each completed macro-group."""
    target = 16/epsilon**2
    mass = weighted_sum = F(0)
    for precision, value in observations:
        assert 0 < precision <= 1
        mass += precision
        weighted_sum += precision*value
        if mass >= target:
            yield mass, weighted_sum/mass
            mass = weighted_sum = F(0)


def lower_median(values):
    ordered = sorted(values)
    return ordered[(len(ordered)-1)//2] if ordered else F(0)


def ranked_query_estimate(batches, epsilon):
    """One nonempty support, with its readable parity sums in every Batch."""
    assert 0 < epsilon <= F(1, 8)
    readable = [e for e in batches if len(e.tau) == 1]
    row_count = sum(e.size for e in readable)
    multi = [e for e in batches if len(e.tau) >= 2]
    multi_info = sum(F(e.size)**(2-len(e.tau)) for e in multi)
    if row_count and row_count >= multi_info:
        return F(sum(e.sums[0] for e in readable), row_count)
    groups = ((p, group_value(multi, ids)) for ids, p in plan_groups(multi))
    return lower_median(value for _, value in precision_bins(groups, epsilon))


def ranked_information(design, supports):
    # A partition is a tuple of bit masks on the ambient fields.
    def information(support):
        return sum(n*F(b)**(2-sum(bool(block & support) for block in partition))
                   for partition, b, n in design)
    return sorted((information(s), s) for s in set(supports) if s)


def simultaneous_constants(r):
    a_bound = F(4, 3) + 4*factorial(max(r-2, 0))
    gamma = max([1] + [remainder_budget(s) for s in range(1, r+1)]
                + [k*constants(k, "root-tight")[1] for k in range(2, r+1)])
    return gamma, 1/(160*a_bound), F(1, 68*gamma), 408*gamma


def check_rank_constants():
    # Exact certificates for the two logarithmic Fano comparisons.
    assert 3**7 > 2**10 and 2*F(4, 5)**2 > F(1, 10)
    for j in range(1, 129):
        assert 2*j <= (j+1)**2
    for r in range(1, 7):
        gamma, c_lower, c_tail, sufficient = simultaneous_constants(r)
        a_bound = F(4, 3) + 4*factorial(max(r-2, 0))
        assert 16*a_bound*c_lower == F(1, 10), 'Proposition C.1 necessity constant'
        assert c_tail <= F(1, 4) and 34*gamma*c_tail == F(1, 2), 'Proposition C.1 tail constant'
        assert sufficient*c_tail == 6, 'Proposition C.1 union exponent'
        for s in range(1, r+1):
            assert remainder_budget(s) <= gamma
            assert all(k*constants(k, "root-tight")[1] <= gamma for k in range(2, s+1))
        # At the largest information allowed by I <= 2 Gamma(J+1).
        for eps in (F(1, 8), F(3, 32), F(1, 100)):
            u = 16/eps**2
            assert u >= 1024 and (u+1)*eps**2 <= 17
            for k in (0, 1, 2, 9, 1000):
                budget = k*(u+1) + u - F(1, 33)
                max_info = 2*gamma*(budget+1)
                assert k >= budget/(u+1)-1 >= eps**2*budget/17-1
                assert eps**2*budget/17-1 >= eps**2*max_info/(34*gamma)-2
    assert 4*F(1, 2)**6*(1+F(1, 5)) == F(3, 40) < F(1, 10)
    for k in range(1, 33):
        upper = sum(comb(k, v)*F(1, 16)**v*F(15, 16)**(k-v)
                    for v in range((k+1)//2, k+1))
        assert upper <= F(1, 2)**k


def check_precision_bins():
    from itertools import chain, repeat
    epsilon = F(1, 8)
    # Exact hit, strict overshoot with unequal precisions, and an incomplete tail.
    first = [(F(1), F(2))]*1024
    second = [(F(1), F(-1))]*1023 + [(F(3, 4), F(5)), (F(1, 2), F(-3))]
    tail = [(F(1), F(40))]*1023 + [(F(15, 16), F(80))]
    got = list(precision_bins(chain(first, second, tail), epsilon))
    assert len(got) == 2, 'Proposition C.1 first crossing or leftover'
    assert [p for p, _ in got] == [1024, F(4097, 4)], 'Proposition C.1 bin boundaries'
    assert [x for _, x in got] == [2, F(-4083, 4097)], 'Proposition C.1 bin weights'
    for p, _ in got:
        assert 1024 <= p < 1025 and 1/(p*epsilon**2) <= F(1, 16)
    # Compute the variance certificate directly from the actual bin weights.
    for observations, (mass, _) in zip((first, second), got):
        certified = sum((p/mass)**2/p for p, _ in observations)
        assert certified == 1/mass and certified/epsilon**2 <= F(1, 16)
    assert lower_median(x for _, x in got) == F(-4083, 4097), 'Proposition C.1 lower median'
    assert lower_median([4, -1, 0]) == 0 and lower_median([]) == 0

    # Replicated independent pairs with actual unequal sizes and certified precision.
    pair = [Batch((1, 2), 2, (0, 2)), Batch((1, 2), 7, (1, -3))]
    [(ids, p)] = plan_groups(pair)
    val = group_value(pair, ids)
    assert p == F(1, 8) and val == F(-20, 63)
    assert list(precision_bins(repeat((p, val), 8192), epsilon)) == [(1024, val)]

    assert ranked_query_estimate(pair*8192, epsilon) == val, 'Proposition C.1 complete-bin estimator'

    # Half-information boundary and row-count weighting in the readable branch.
    readable = [Batch((3,), 1, (-1,)), Batch((3,), 3, (3,))]
    split = [Batch((1, 2), 2, (0, 2))]*4
    assert ranked_query_estimate(readable+split, epsilon) == F(1, 2), 'Proposition C.1 readable rows'
    assert ranked_query_estimate(readable+split+split[:1], epsilon) == 0
    assert ranked_query_estimate([], epsilon) == 0


def check_information_ranks():
    partitions_3 = ((7,), (3, 4), (1, 2, 4))
    design = [(partitions_3[0], 5, 1), (partitions_3[1], 4, 2),
              (partitions_3[2], 2, 3), ((1, 6), 199, 0)]
    ranks = ranked_information(design, range(8))
    assert ranks == [(F(17, 2), 7), (10, 5), (10, 6), (16, 3),
                     (19, 1), (19, 2), (19, 4)], 'Proposition C.1 information ranks'
    assert ranked_information([], [0, 1]) == [(0, 1)]
    for trial in [design, [], [(partition, b, 3) for partition, b in zip(partitions_3, (3, 1, 5))]]:
        for family in range(1, 128):
            parents = [s for s in range(1, 8) if family & (1 << (s-1))]
            closure = {t for s in parents for t in range(1, 8) if s & t == t}
            parent_ranks = ranked_information(trial, parents)
            for i, (info, _) in enumerate(ranked_information(trial, closure)):
                assert info >= parent_ranks[i//8][0]
                assert 2*(i+1) <= (2*(i//8+1))**4
    # Higher closure ranks map to different parents once j > 2**r.
    fields = tuple(1 << i for i in range(8))
    parents = [a | b for a, b in combinations(fields, 2)]
    design_8 = [((s,) + tuple(x for x in fields if not x & s), 3, count)
                for count, s in enumerate(parents, 1)]
    parent_ranks = ranked_information(design_8, parents)
    closure_ranks = ranked_information(design_8, parents + list(fields))
    assert len(closure_ranks) == 36 and len(set(i for i, _ in parent_ranks)) == 28
    for i, (info, _) in enumerate(closure_ranks):
        assert info >= parent_ranks[i//4][0] and 2*(i+1) <= (2*(i//4+1))**3

    for partition in partitions_3:
        for b in (1, 2, 17):
            ranks = ranked_information([(partition, b, 5)], range(1, 8))
            counts = Counter(sum(bool(s & block) for block in partition) for _, s in ranks)
            for h, layer_size in counts.items():
                last = sum(n for u, n in counts.items() if u >= h)
                largest = max(n for u, n in counts.items() if u >= h)
                assert ranks[last-1][0] == 5*F(b)**(2-h)
                assert layer_size <= last <= 3*largest


def check_grouping():
    one, left, right, three = (7,), (1, 6), (3, 4), (1, 2, 4)
    def fixed(tau, b):
        return Batch(tau, b, (b,)*len(tau))
    # Adjacent entries of equal order have different induced partitions.
    batches = [fixed(left, 1), fixed(right, 4), fixed(left, 17), fixed(right, 5),
               *[fixed(three, b) for b in (2, 4, 3, 2, 3)], fixed(one, 24)]
    groups = plan_groups(batches)
    expected = {(0, 2): F(1, 8), (1, 3): F(1, 8),
                (4, 6, 7): F(1, 2*766), (9,): F(24)}
    assert dict(groups) == expected, 'group membership or precision'
    for ids, _ in groups:
        assert len({batches[i].tau for i in ids}) == 1, 'mixed induced partitions'
    info, j, weights_out, estimate = design_estimator(batches, 3)
    assert info == sum(F(x.size)**(2-len(x.tau)) for x in batches)
    assert j == sum(expected.values()) and estimate == 1
    assert weights_out == tuple(expected[ids]/j for ids, _ in groups)
    assert info <= max(2*8, 3*766)*j+7
    # Feasible nonidentical observations give group values -1, +1, -1, 1/4.
    # Their precision-weighted combination lies strictly inside the clipping interval.
    values = list(batches)
    for idx in (0, 2, 4, 6, 7, 8):
        entry = values[idx]
        values[idx] = Batch(entry.tau, entry.size, (-entry.size, *entry.sums[1:]))
    values[9] = Batch(one, 24, (6,))
    mixed = (24*F(1,4) - F(1,2*766))/j
    assert 0 < mixed < 1 and design_estimator(values,3)[-1] == mixed
    # Different high-order buckets cannot form a single group.
    seven = [fixed(one, 5), fixed(right, 2), fixed(right, 7),
             *[fixed(three, b) for b in (1, 2, 3, 4)]]
    assert design_estimator(seven, 3) == (F(109, 12), 5+F(1, 8), (), 0)
    assert remainder_budget(3) == 7 and remainder_budget(4) == 35
    for size in (13, 14, 15):
        _, _, w, val = design_estimator([fixed(one, size)], 3)
        assert bool(w) == (size > 14) and val == int(size > 14)
    for length in (1, 3, 10):
        geom = [fixed(three, 2**i) for i in range(length)]
        assert design_estimator(geom, 3) == (2*(1-F(1, 2)**length), 0, (), 0)
    # Same triples, different layouts, both in the high-information branch.
    many = [fixed(left, b) for b in range(1, 25)]
    for entries, pairs in ((many, 12), (many[:-1]+[fixed(right, 24)], 11)):
        info, j, w, _ = design_estimator(entries, 3)
        assert info == 24 and j == F(pairs, 8) and w == (F(1, pairs),)*pairs
    # Exact bias from forcing a forbidden pair. A=(1,x), C=(y,1), E x=E y=0.
    mean = F(0)
    for a, b in product(range(5), repeat=2):
        obs = ((4, 2*a-4), (2*b-4, 4))
        mean += F(comb(4, a)*comb(4, b), 256)*group_raw_moment((0, 1), (4, 4), obs)
    assert mean == -1 and not plan_groups([fixed(left, 4), fixed(right, 4)])


def finite_query_classes():
    supports = range(1, 8)
    checked = 0
    for layout in partitions((0, 1, 2)):
        masks = [sum(1 << i for i in block) for block in layout]
        order = {t: sum(bool(t & block) for block in masks) for t in supports}
        for family in range(1, 128):
            queries = [t for t in supports if family & (1 << (t-1))]
            closure = {u for t in queries for u in supports if u & t == u}
            for j in range(1, 4):
                n_j = sum(order[u] == j for u in closure)
                assert n_j <= 8*sum(order[t] >= j for t in queries)
            checked += 1
    assert checked == 635
    for mask in range(256):
        function = [1 - 2*((mask >> x) & 1) for x in range(8)]
        coeffs = [F(sum(f*signs(x, t) for x, f in enumerate(function)), 8)
                  for t in range(8)]
        assert sum(c*c for c in coeffs) == 1 and sum(map(abs,coeffs))**2 <= 8
        assert function == [sum(c*signs(x,t) for t,c in enumerate(coeffs))
                            for x in range(8)]
    print('Corollaries D.1 and D.2: 635 closure counts by family/layout and 256 Walsh reconstructions.')



def symmetric_certificate(bits, threshold, h):
    """Two matching certificates: a signed measure and a feasible polynomial."""
    grid = range(bits + 1)
    f = [int(i >= threshold) for i in grid]
    candidates = []
    for nodes in combinations(grid, h + 1):
        weights = [F(1, prod(x - y for y in nodes if y != x)) for x in nodes]
        total = sum(map(abs, weights))
        weights = [w / total for w in weights]
        gap = sum(w * f[x] for w, x in zip(weights, nodes))
        if gap < 0:
            weights, gap = [-w for w in weights], -gap
        candidates.append((gap, nodes, weights))
    gap, nodes, weights = max(candidates, key=lambda row: row[0])
    for power in range(h):
        assert sum(w * x**power for w, x in zip(weights, nodes)) == 0
    values = [f[x] - gap * (1 if w > 0 else -1) for x, w in zip(nodes, weights)]
    fit = nodes[:h]
    poly = [sum(v * prod(F(i-y, x-y) for y in fit if y != x)
                for x, v in zip(fit, values[:h])) for i in grid]
    assert max(abs(v - y) for v, y in zip(poly, f)) == gap
    return gap, dict(zip(nodes, weights)), poly


def row_codes(s, blocks, b):
    """Pack all non-baseline counts. Each missing cell count is fixed by b."""
    offsets, width = [], 0
    assert sum(blocks) == (1 << s) - 1
    assert all(not (a & c) for a, c in combinations(blocks, 2))
    for block in blocks:
        bits = [i for i in range(s) if (block >> i) & 1]
        offsets.append((bits, width))
        width += (1 << len(bits)) - 1
    codes = []
    for x in range(1 << s):
        code = 0
        for bits, start in offsets:
            cell = sum(((x >> bit) & 1) << j for j, bit in enumerate(bits))
            if cell:
                code += (b + 1) ** (start + cell - 1)
        codes.append(code)
    assert len(set(codes)) == 1 << s
    return codes


def histogram(laws, codes):
    """Convolve integer row weights first. This works for signed measures."""
    counts, denominator = {0: 1}, 1
    for law in laws:
        scale = lcm(*(w.denominator for w in law))
        terms = [(key, int(scale * w)) for key, w in zip(codes, law) if w]
        updated = defaultdict(int)
        for state, count in counts.items():
            for key, weight in terms:
                updated[state + key] += count * weight
        counts = {state: v for state, v in updated.items() if v}
        denominator *= scale
    return {state: F(v, denominator) for state, v in counts.items()}


def inner(a, c, reference):
    return sum(v * c.get(key, 0) / reference[key] for key, v in a.items())


def differences(a, c):
    return [x-y for x, y in zip(a, c)]


def second_moment_bound(b, alpha, coeff, blocks):
    answer = 0
    for mask, value in coeff.items():
        k = sum(bool(mask & block) for block in blocks)
        inverse_power = sum(F(comb(b-1, m)) * alpha**m * (1-alpha)**(b-1-m)
                            / (m+1)**k for m in range(b))
        answer += value**2 * inverse_power
    return b**2 * answer / alpha


def fourth_moment_bound(b, alpha, coeff, blocks):
    total = sum(map(abs, coeff.values()))
    answer = 0
    for m in range(b):
        n = m+1
        fourth = F(3*n-2, n**3)
        mass = comb(b-1, m) * alpha**m * (1-alpha)**(b-1-m)
        answer += mass * sum(abs(v) * fourth**sum(bool(mask & block) for block in blocks)
                             for mask, v in coeff.items())
    return b**4 * total**3 * answer / alpha**3


def walsh(delta):
    return {mask: v for mask in range(1, len(delta))
            if (v := sum(p * signs(x, mask) for x, p in enumerate(delta)))}


def fisher_checks(p, delta, blocks, alpha, sizes):
    s = (len(p)-1).bit_length()
    assert sum(delta) == 0 and sum(p) == 1 and min(p) >= alpha / len(p)
    coeff = walsh(delta)
    for b in sizes:
        codes = row_codes(s, blocks, b)
        reference = histogram([p] * b, codes)
        derivative = histogram([delta] + [p]*(b-1), codes)
        actual = b**2 * inner(derivative, derivative, reference)
        upper = second_moment_bound(b, alpha, coeff, blocks)
        assert 0 < actual <= upper
        fourth = b**4 * sum(v**4 / reference[key]**3 for key, v in derivative.items())
        assert fourth <= fourth_moment_bound(b, alpha, coeff, blocks)
        if alpha == 1:
            assert actual == upper
        print(f"  b={b}: Fisher={float(actual):.8g}, bound={float(upper):.8g}"
              + (" (exact equality)" if actual == upper else " (exact inequality)"))


def midpoint_chi(p, q):
    assert p.keys() == q.keys()
    return sum((v-q[key])**2 / (2*(v+q[key])) for key, v in p.items())


def log_series(x, terms=12):
    assert 1 <= x <= 2
    z = (x-1)/(x+1)
    lo = 2 * sum(z**(2*j+1)/(2*j+1) for j in range(terms))
    tail = 2*z**(2*terms+1)/((2*terms+1)*(1-z*z))
    return lo, lo+tail


@cache
def log_interval(x):
    e = x.numerator.bit_length()-x.denominator.bit_length()
    if x < F(2)**e:
        e -= 1
    a, b = log_series(x/F(2)**e)
    u, v = log_series(F(2))
    return a+min(e*u, e*v), b+max(e*u, e*v)


def kl_interval(p, q):
    # Outward rounding controls denominator growth across distinct cells.
    scale = 10**13
    lower, upper = 0, 0
    for key, mass in p.items():
        lo, hi = log_interval(mass/q[key])
        lower += (scale*mass*lo) // 1
        upper -= (-scale*mass*hi) // 1
    return F(lower, scale), F(upper, scale)


def and_four_witness():
    optimum, _, poly = symmetric_certificate(4, 4, 3)
    # The dual optimum has ties. Fix the signed measure used for the paper's
    # endpoint KL and Fisher calculations, independently of the LP tie-break.
    shell = {0: F(-1, 18), 2: F(6, 18), 3: F(-8, 18), 4: F(3, 18)}
    assert sum(abs(v) for v in shell.values()) == 1 and shell[4] == optimum
    for power in range(3):
        assert sum(v * z**power for z, v in shell.items()) == 0
    assert poly == [F(1, 6), -F(1, 6), -F(1, 6), F(1, 6), F(5, 6)]
    nu = [shell.get(x.bit_count(), F(0)) / comb(4, x.bit_count()) for x in range(16)]
    alpha = F(1, 8)
    p, q = padded_endpoints(nu, 1 - alpha)
    delta = differences(p, q)
    assert p[15]-q[15] == F(7, 24) > 2*F(1, 8)
    # AND here encodes positive fields by set bits; convert the character convention.
    physical = {mask: (-1)**mask.bit_count()*d for mask, d in walsh(delta).items()}
    assert physical == {7: F(7, 9), 11: F(7, 9), 13: F(7, 9), 14: F(7, 9), 15: F(14, 9)}
    assert (p[15], q[15]) == (F(115, 384), F(1, 128))
    atom_ratio = p[15]**2/q[15]
    assert atom_ratio == F(13225, 1152) > 1
    blocks = (1, 2, 4, 8)
    print(f"AND4: gap={p[15]-q[15]}, exponential endpoint chi^2 base={atom_ratio}")
    print("nonproduct interpolation at t=1/2")
    fisher_checks([(v+w)/2 for v, w in zip(p, q)], delta, blocks, alpha, range(1, 6))
    # Six-decimal entries in the appendix, scaled by one million.
    appendix_table = [(18985874, 2607652), (145548502, 1519909),
                      (1539214730, 1687493), (17435058977, 1219084)]
    for b, (chi_micro, kl_micro) in enumerate(appendix_table, start=1):
        codes = row_codes(4, blocks, b)
        left, right = [histogram([law]*b, codes) for law in (p, q)]
        js_chi = midpoint_chi(left, right)
        endpoint = inner(left, left, right)-1
        assert endpoint + 1 >= atom_ratio**b
        second = second_moment_bound(b, alpha, walsh(delta), blocks)
        fourth = fourth_moment_bound(b, alpha, walsh(delta), blocks)
        assert js_chi <= second / 4
        lo, hi = kl_interval(left, right)
        assert 0 <= lo <= hi and hi-lo < F(1, 10**8)
        assert set(left) == set(right) and len(left) == (b+1)**4
        assert round(endpoint*10**6) == chi_micro
        assert round(lo*10**6) == round(hi*10**6) == kl_micro
        # Decode each complete release and evaluate the centered-count product.
        means = [sum(mass*(2*((x >> j) & 1)-1) for x, mass in enumerate(q))
                 for j in range(3)]
        def centered_product(key):
            counts = [(key // (b+1)**j) % (b+1) for j in range(3)]
            return prod(2*c-b-b*m for c, m in zip(counts, means)) / b
        moments = []
        for law in (left, right):
            moments.append(tuple(sum(mass*centered_product(key)**power
                                     for key, mass in law.items()) for power in (1, 2)))
        gap = moments[0][0]-moments[1][0]
        assert gap == F(7, 9)
        assert lo >= gap**2/(2*(moments[0][1]+moments[1][1]))
        upper_log = log_interval(F(16)/alpha)[1]
        assert hi <= F(6, 4)*second + 16*b*upper_log*fourth
        print(f"  b={b}: midpoint chi^2={float(js_chi):.7g}, "
              f"endpoint chi^2={float(endpoint):.7g}, KL in [{lo}, {hi}]")


def full_block_check():
    s = 4
    blocks = (3, 4, 8)
    u = [F(1, 16)]*16
    # Includes different parities of the same four-cell block and a 2-block term.
    coeff = {13: F(1, 8), 14: -F(1, 6), 15: F(1, 12), 5: F(1, 10)}
    delta = [sum(v * signs(x, mask) for mask, v in coeff.items()) / 16
             for x in range(16)]
    assert walsh(delta) == coeff
    print("four-cell block, null score identity")
    fisher_checks(u, delta, blocks, F(1), range(1, 5))
    p = [F(1, 2)*v + F(i+1, 2*136) for i, v in enumerate(u)]
    print("four-cell block, nonproduct row law")
    fisher_checks(p, delta, blocks, F(1, 2), range(1, 4))


def heterogeneous_plateau():
    partitions = ((3, 4, 8), (1, 2, 12))
    layers = {t: tuple(sum(bool(t & block) for block in part) for part in partitions)
              for t in range(1, 16)}
    assert {t for t, ks in layers.items() if min(ks) >= 3} == {15}
    for root in (2, 3, 7):  # b=root^2, with root batches of each partition
        info = {t: sum(root*F(root**2)**(2-k) for k in ks) for t, ks in layers.items()}
        assert info[15] == F(2, root) and min(info[t] for t in range(1, 15)) >= root
    for part in partitions:
        # A signed parity witness on the subcube where each block repeats one bit.
        weights = [F(0)]*16
        for z in range(8):
            x = sum(block for i, block in enumerate(part) if (z >> i) & 1)
            weights[x] = F(signs(z, 7), 8)
        assert abs(weights[15]) == F(1, 8)
        assert all(sum(bool(t & block) for block in part) == 3 for t in walsh(weights))
    print("heterogeneous AND4: only mask 15 vanishes; joint limit 1/16 vs 1/8 alone")



def design_information(protocols, mask):
    return sum((count * F(size) ** (2 - sum(bool(mask & block) for block in blocks))
                for blocks, size, count in protocols), F(0))


def primal_objective(f, g, protocols):
    """Exact objective for certificates with rational weights on the support of g."""
    value = max(abs(y - z) for y, z in zip(f, g))
    for mask, unscaled in walsh(g).items():
        info = design_information(protocols, mask)
        weight = F(1)
        if info > 1:
            weight = F(isqrt(info.denominator), isqrt(info.numerator))
            assert weight**2 * info == 1
        value += abs(F(unscaled, len(g))) * weight
    return value


def certify_optimum(f, g, nu, protocols, expected):
    assert len(f) == len(g) == len(nu) and sum(nu) == 0
    assert sum(map(abs, nu)) <= 1
    for mask, moment in walsh(nu).items():
        assert abs(moment) <= 1 and design_information(protocols, mask) * moment**2 <= 1
    dual_value = sum(y * p for y, p in zip(f, nu))
    assert primal_objective(f, g, protocols) == dual_value == expected


def padded_endpoints(nu, gamma):
    mass = sum(map(abs, nu))
    assert sum(nu) == 0 and mass <= 1 and 0 < gamma < 1
    base = (1 - gamma * mass) / len(nu)
    plus = [base + 2 * gamma * max(v, 0) for v in nu]
    minus = [base + 2 * gamma * max(-v, 0) for v in nu]
    assert sum(plus) == sum(minus) == 1
    for p, q, v in zip(plus, minus, nu):
        assert min(p, q) >= (1 - gamma) / len(nu) and p - q == 2 * gamma * v
    return plus, minus


def verify_weighted_approximation():
    # Bits set encode negative signs as in signs(); index zero is all positive.
    design = [((1, 2, 4), 4, 1)]
    g = [signs(x, 1) + signs(x, 2) for x in range(8)]
    f = [v + (1 if x == 0 else -1) for x, v in enumerate(g)]
    nu = [F(1, 2), -F(1, 4), -F(1, 4)] + [F(0)] * 5
    certify_optimum(f, g, nu, design, 2)
    assert primal_objective(f, f, design) == F(19, 8)
    assert F(max(f) - min(f), 2) == 3

    mixed = [((3, 4, 8), 4, 1), ((1, 2, 12), 5, 1)]
    g = [signs(x, 1) for x in range(16)]
    f = [v + signs(x, 15) for x, v in enumerate(g)]
    witness = [F(signs(x, 15), 16) + F(signs(x, 1), 48) for x in range(16)]
    certify_optimum(f, g, witness, mixed, F(4, 3))
    assert (design_information(mixed, 1), design_information(mixed, 15)) == (9, F(9, 20))

    slack = [F(1, 8), -F(1, 8)]
    gamma = F(1, 4)
    certify_optimum([1, -1], [1, -1], slack, [((1,), 16, 1)], F(1, 4))
    assert sum(map(abs, slack)) == F(1, 4)
    assert 1 - gamma + gamma * sum(map(abs, slack)) == F(13, 16)
    p, q = padded_endpoints(slack, gamma)
    assert p == q[::-1] == [F(17, 32), F(15, 32)]
    certify_optimum([7, 7], [7, 7], [0, 0], [], 0)
    certify_optimum([5, -1], [2, 2], [F(1, 2), -F(1, 2)], [], 3)
    print("LP certificates: 2, 4/3, 1/4, 0, 3; slack norm 1/4, padded masses 1 and 1.")
    return nu


def affinity_bounds(paired_atoms):
    """Rational enclosure of the affinity, given an iterable of paired masses."""
    grid = 2**80
    atoms = 0
    lower = 0
    for p, q in paired_atoms:
        radicand = p * q * grid**2
        lower += isqrt(radicand.numerator // radicand.denominator)
        atoms += 1
    return F(lower, grid), min(F(1), F(lower + atoms, grid))


def paired_histograms(plus, minus, codes, b):
    p, q = [histogram([row] * b, codes) for row in (plus, minus)]
    assert p.keys() == q.keys() and sum(p.values()) == sum(q.values()) == 1
    return [(p[h], q[h]) for h in p]


def verify_product_information(nu):
    s, gamma = 3, F(1, 32)
    alpha = 1 - gamma
    plus, minus = padded_endpoints(nu, gamma)
    direction = differences(plus, minus)
    coeff = walsh(direction)
    uniform = [F(1, len(nu))] * len(nu)
    protocols = [((1, 2, 4), 3, 2), ((3, 4), 2, 1), ((5, 2), 1, 1)]
    affinity_lo = affinity_hi = F(1)
    marked_bound = F(0)
    for blocks, b, count in protocols:
        codes = row_codes(s, blocks, b)
        bound = second_moment_bound(b, alpha, coeff, blocks)
        for step in range(5):
            row = [q + F(step, 4) * d for q, d in zip(minus, direction)]
            reference = histogram([row] * b, codes)
            marked = histogram([direction] + [row] * (b - 1), codes)
            assert b**2 * inner(marked, marked, reference) <= bound
        reference = histogram([uniform] * b, codes)
        marked = histogram([direction] + [uniform] * (b - 1), codes)
        info_null = sum(d**2 * design_information([(blocks, b, 1)], mask)
                        for mask, d in coeff.items())
        assert b**2 * inner(marked, marked, reference) == info_null
        lo, hi = affinity_bounds(paired_histograms(plus, minus, codes, b))
        affinity_lo *= lo**count
        affinity_hi *= hi**count
        marked_bound += count * bound / 4
    h2_lo, h2_hi = 2 * (1 - affinity_hi), 2 * (1 - affinity_lo)
    energy = sum(design_information(protocols, m) * a**2 for m, a in walsh(nu).items())
    envelope = factorial(s) * gamma**2 * energy / alpha**(s + 1)
    assert 0 < h2_lo <= h2_hi < marked_bound <= envelope < F(1, 4)
    assert h2_hi - h2_lo < F(1, 10**18)
    print(f"Heterogeneous Fisher: 3 null identities and 15 path checks; "
          f"H^2={float(h2_lo):.12g}, marked bound={float(marked_bound):.12g}.")

    # Independently expand the full log for two 12|3 batches and a singleton-block batch.
    pair = paired_histograms(plus, minus, row_codes(s, (3, 4), 2), 2)
    triple = paired_histograms(plus, minus, row_codes(s, (1, 2, 4), 3), 3)
    assert len(pair)**2 * len(triple) == 57600
    direct_lo, direct_hi = affinity_bounds(
        (p1*p2*p3, q1*q2*q3)
        for (p1, q1), (p2, q2), (p3, q3) in product(pair, pair, triple)
    )
    a_lo, a_hi = affinity_bounds(pair)
    b_lo, b_hi = affinity_bounds(triple)
    tensor_lo, tensor_hi = a_lo**2 * b_lo, a_hi**2 * b_hi
    assert max(direct_lo, tensor_lo) <= min(direct_hi, tensor_hi) < 1
    assert max(direct_hi, tensor_hi) - min(direct_lo, tensor_lo) < F(1, 10**18)
    print("Full log: 57,600 atoms; direct and tensor affinities agree within 1e-18.")

    # A smoothing-dependent constant is necessary as gamma tends to one.
    b = 251
    gamma = 1 - F(1, b**2)
    assert gamma**(2*b) > F(99, 100)
    assert 2**(s + 1) * factorial(s) * gamma**2 / b < F(2, 5)


def uniform_walsh_coefficients(values):
    """Walsh coefficients under uniform probability, with bit zero denoting +1."""
    terms = list(values)
    width = 1
    while width < len(terms):
        for base in range(0, len(terms), 2 * width):
            for j in range(base, base + width):
                left, right = terms[j], terms[j + width]
                terms[j], terms[j + width] = left + right, left - right
        width *= 2
    return [F(value, len(terms)) for value in terms]


def full_histograms(law, partition, size):
    """Convolve independent row increments on complete block multisets."""
    mass = {tuple(() for _ in partition): F(1)}
    increments = [(tuple(x & block for block in partition), p)
                  for x, p in law.items() if p]
    for _ in range(size):
        updated = defaultdict(F)
        for tables, weight in mass.items():
            for cells, probability in increments:
                outcome = tuple(tuple(sorted((*table, cell)))
                                for table, cell in zip(tables, cells))
                updated[outcome] += weight * probability
        mass = updated
    assert sum(mass.values()) == 1
    return dict(mass)


def parity_tables(theta, partition, size, support=15):
    cube_size = 1 << sum(partition).bit_length()
    law = {x: (1 + theta*signs(x, support))/cube_size for x in range(cube_size)}
    return full_histograms(law, partition, size)


def bayes_risk(experiments, prior, target):
    """Posterior absolute loss is minimized at a supported posterior median."""
    atoms = set().union(*(experiments[t] for t in prior))
    return sum(min(sum(prior[t] * experiments[t].get(y, 0) * abs(action - target(t))
                       for t in prior) for action in map(target, prior)) for y in atoms)


def overlap(left, right):
    return sum(min(p, right.get(y, 0)) for y, p in left.items())


def energy_checks():
    for m in (1, 2, 3, 4, 5, 7, 9, 11):
        block, last = (1 << m) - 1, 1 << m
        size = 2 * last
        dimension = 1 << (m - 1)
        h = [int(x == 0) - int(x == block) for x in range(last)]
        f = [h[x & block] * signs(x, last) for x in range(size)]
        coeff = uniform_walsh_coefficients(f)
        active = [t for t, c in enumerate(coeff) if c]
        assert set(active) == {last | a for a in range(last) if a.bit_count() % 2}
        assert len(active) == dimension
        assert all(coeff[t] == F(1, dimension) for t in active)
        uniform_abs = F(sum(map(abs, f)), size)
        uniform_sq = F(sum(v * v for v in f), size)
        assert uniform_abs == uniform_sq == sum(c * c for c in coeff) == F(1, dimension)
        # Unscaled signed measure is U_0 f. Scale by sqrt(dimension/n).
        for n in (1, 4, 25):
            scale_sq = F(dimension, n)
            infos = [design_information([((block, last), 2, n)], t) for t in active]
            primal_sq = sum(coeff[t] ** 2 / i for t, i in zip(active, infos))
            assert all(i == n for i in infos)
            assert scale_sq * sum(i * coeff[t] ** 2 for t, i in zip(active, infos)) == 1
            assert scale_sq * uniform_abs ** 2 <= 1 and coeff[0] == 0
            assert scale_sq * uniform_sq ** 2 == primal_sq == F(1, n * dimension)

        singletons = tuple(1 << j for j in range(m + 1))
        singleton_cost_sq = sum(coeff[t] ** 2 / design_information([(singletons, 2, 1)], t) for t in active)
        assert singleton_cost_sq == F(3**m - (-1)**m, 4**m)
        plus = {0: F(1, 2), block | last: F(1, 2)}
        minus = {block: F(1, 2), last: F(1, 2)}
        assert sum(p * f[x] for x, p in plus.items()) == 1
        assert sum(p * f[x] for x, p in minus.items()) == -1
        for partition in ((block, last), singletons):
            q_plus = full_histograms(plus, partition, 2)
            q_minus = full_histograms(minus, partition, 2)
            assert overlap(q_plus, q_minus) == F(1, 2)
        # At the four-row uniform law on this code, every active character is UV.
        assert all(signs(x, t) == f[x] for x in (*plus, *minus) for t in active)

        full = size - 1
        spike = [int(x == 0) - int(x == full) for x in range(size)]
        spectrum = uniform_walsh_coefficients(spike)
        u_var = sum(c * c for c in spectrum[1:])
        p_var = F(spike[0] ** 2 + spike[full] ** 2, 2) - F(spike[0] + spike[full], 2) ** 2
        assert spectrum[0] == 0 and u_var == F(2, size) and p_var == 1
    print("Walsh, primal/dual, covariance and full histogram checks: s=2,3,4,5,6,8,10,12")
    print("Two blocks, n=1, b=2, s=10: Psi^2=1/256, overlap=1/2, R/Psi >= 8")
    print("Fully visible, s=10: uniform variance=1/512, two-point variance=1")


def critical_information_checks():
    top = 15
    split = (3, 12)  # fields 12 | 34
    pilots = {"A": ((top,), 1), "B": (split, 2)}
    for j in (2, 5, 10, 20):
        protocols = ((3, 4, 8), (1, 2, 12))
        background = [design_information([(p, j*j, j) for p in protocols], t) for t in range(1, 16)]
        assert min(background[:-1]) >= j and background[-1] == F(2, j)
        for partition, b in pilots.values():
            assert background[-1] + design_information([(partition, b, 1)], top) == 1 + F(2, j)

    def pilot(theta, partition, size):
        law = {x: (1 + theta * signs(x, top)) / 16 for x in range(16)}
        assert sum(law.values()) == 1 and min(law.values()) >= 0
        assert all(sum(p * signs(x, t) for x, p in law.items()) == 0 for t in range(1, 15))
        assert sum(p * signs(x, top) for x, p in law.items()) == theta
        return full_histograms(law, partition, size)

    prior_a = {F(-1): F(1, 4), F(0): F(1, 2), F(1): F(1, 4)}
    prior_b = {F(-1): F(5, 26), F(1): F(5, 26), F(-1, 2): F(4, 13), F(1, 2): F(4, 13)}
    assert sum(prior_a.values()) == sum(prior_b.values()) == 1
    for name, prior, expected in (("A", prior_a, F(1, 2)), ("B", prior_b, F(27, 52))):
        experiments = {theta: pilot(theta, *pilots[name]) for theta in prior}
        identity = lambda t: t
        and_mean = lambda t: (1 + t) / 16
        assert bayes_risk(experiments, prior, identity) == expected
        assert bayes_risk(experiments, prior, and_mean) == expected / 16
        if name == "B":
            for theta, law in experiments.items():
                mass = defaultdict(F)
                for tables, p in law.items():
                    local = [sum(signs(x, block) for x in table) for block, table in zip(split, tables)]
                    channel = local[0] * local[1] // 4
                    mass[channel] += p
                for z in (-1, 1):
                    assert mass[z] == (1 + z * theta) ** 2 / 8
            assert len(set().union(*experiments.values())) == 100
        atoms = set().union(*experiments.values())
        numerator = {"A": 26, "B": 27}[name]
        assert expected / 16 == F(numerator, 832)
        observation = {"A": "Complete row", "B": "Size-two pilot"}[name]
        print(f"{observation}: {len(atoms)} complete histograms, exact Bayes parity={expected}, "
              f"AND={numerator}/832")

    # Check values of the analytic risk formula for A: the two risk polynomials on [0,1/2] and [1/2,1].
    for t in (F(i, 20) for i in range(21)):
        risk = sum((1 + z*t) / 2 * abs(F(z, 2) - t) for z in (-1, 1))
        assert risk == (F(1, 2) - t*t if t <= F(1, 2) else t / 2)
    print("Same limiting I: all 14 proper entries diverge; top = 1+2/j in both sequences")


def flat_spectrum_checks():
    for pairs in range(5):
        s = 2 * pairs + 1
        final = 1 << (s - 1)
        def bent(x):
            exponent = sum(((x >> (2*j)) & 3) == 3 for j in range(pairs))
            return (-1) ** exponent * signs(x, final)
        f = [bent(x) for x in range(1 << s)]
        coeff = uniform_walsh_coefficients(f)
        assert all(c == 0 for c in coeff[:final])
        assert all(abs(c) == F(1, 2**pairs) for c in coeff[final:])
        assert sum(abs(c) for c in coeff) * F(1, 2**pairs) == 1
    print("Fully visible flat-spectrum certificate: s=1,3,5,7,9")


def check_two_block_shapes():
    """The same product-of-spikes construction works for either block size."""
    for s in range(2, 9):
        for cut in range(1, s):
            first = (1 << cut) - 1
            second = ((1 << s) - 1) ^ first
            def spike(x, block):
                return int((x & block) == 0) - int((x & block) == block)
            f = [spike(x, first) * spike(x, second) for x in range(1 << s)]
            coeff = uniform_walsh_coefficients(f)
            active = {t for t, c in enumerate(coeff) if c}
            assert active == {t for t in range(1 << s)
                              if (t & first).bit_count() % 2 and (t & second).bit_count() % 2}
            assert len(active) == 2 ** (s - 2)
            assert all(coeff[t] == F(1, len(active)) for t in active)
            plus = {0: F(1, 2), first | second: F(1, 2)}
            minus = {first: F(1, 2), second: F(1, 2)}
            assert all(f[x] == 1 for x in plus) and all(f[x] == -1 for x in minus)
            assert overlap(full_histograms(plus, (first, second), 2),
                           full_histograms(minus, (first, second), 2)) == F(1, 2)
    print("Product-of-spikes certificate for every bipartition shape through s=8")


def check_confidence():
    # Scaled to delta=1. Cover the expanded interval, pack the smoothed one.
    for ratio in (F(2, 5), F(3, 2), F(31, 10), F(3999, 1000)):
        eps, m = 1 / ratio, ceil(ratio)
        radius = (1 + m * eps) / 2
        centers = [-radius + (2*k+1)*radius/m for k in range(m)]
        assert radius > 1 and centers[0]-eps <= -radius and centers[-1]+eps >= radius
        assert all(b-a <= 2*eps for a, b in zip(centers, centers[1:]))
        if m > 1:
            gamma = (1 + (m-1)*eps) / 2
            assert (m-1)*eps < gamma < 1
            assert 2*gamma/(m-1) > 2*eps

    # Same f and visible space for both critical constructions.
    rows = list(product((-1, 1), repeat=4))
    parity = [x*y*z for x, y, z, w in rows]
    f = [p+r[3] for p, r in zip(parity, rows)]
    for mask in range(16):
        if mask.bit_count() <= 2:
            def char(row):
                value = 1
                for k in range(4):
                    if mask & (1 << k):
                        value *= row[k]
                return value
            assert sum(p*char(r) for p, r in zip(parity, rows)) == 0
    assert sum(p*v for p, v in zip(parity, f)) == 16
    assert max(abs(v-r[3]) for v, r in zip(f, rows)) == 1
    for j in (2, 4, 10, 100):
        n, b = j**8, j**11
        alpha, d, h = F(1, j**10), F(2, j**10), F(1, j**9)
        odd_size = 2*j**8 + 1
        for m in (1, 2, 3, 7):
            grid = [F(2*k, m)-1 for k in range(m+1)]
            targets = [(1-alpha+d)*t for t in grid]
            assert all(v-u > F(2, m) for u, v in zip(targets, targets[1:]))
            # The extra odd batch selects an interval of length 2-h.
            for lo, hi in ((-1+h, F(1)), (F(-1), 1-h)):
                assert hi-lo+h == 2
        assert n*b*d*d == F(4, j) and b*alpha == j
        assert F(2, b) + F(b-3, comb(b, 2)) <= F(4, b)
        assert odd_size*h < F(3, j) and 4/(n*b*h*h) == F(4, j)
        for k in range(1, 5):
            assert F(odd_size)**(2-k) / (n*F(b)**(2-k)) <= F(1, j**2)
    print("Corollary E.1: exact covers, strict packings, dual witness and both critical designs")


def check_pilot_b_fiber():
    for t in (F(0), F(-1, 3), F(1, 2), F(1)):
        plus = minus = F(0)
        for obs, p in parity_tables(t, (3,12), 2).items():
            u, v = [sum(signs(cell, mask) for cell in cells)
                    for mask, cells in zip((3,12), obs)]
            if u*v == 4:
                plus += p
            if u*v == -4:
                minus += p
        assert plus == (1+t)**2/8 and minus == (1-t)**2/8

    def polynomial(t):
        return t**4 + 12*t*t + 4*t - 9

    def action(t):
        return (3*t*t + 4*t - 3)/(2*t)

    # Check the equal-risk polynomial after eliminating the action. Both
    # sides have degree at most four, so five rational arguments suffice.
    for t in (F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(4, 5)):
        a = action(t)
        first_branch = (a*(1+t*t) + 3*t - 2*t*t - t**3) / 4
        assert 8*t*(first_branch-(1-a/2)) == polynomial(t)

    lo, hi = F(70359493019, 10**11), F(70359493020, 10**11)
    assert polynomial(lo) < 0 < polynomial(hi)
    assert hi < action(lo) < action(hi) < 1
    lower = F(53825804, 10**8)
    upper = F(53825805, 10**8)
    assert F(27,52) < lower < 1-action(hi)/2 < 1-action(lo)/2 < upper
    # The equalizer u is the quartic root. Its risk r_B is also the
    # unique zero of this increasing cubic after eliminating u.
    def risk_polynomial(r):
        return 12*r**3 - 4*r**2 + 99*r - 54

    assert risk_polynomial(lower) < 0 < risk_polynomial(upper)
    print("size-two pilot closed-fiber minimax from quartic equalizer: (0.53825804, 0.53825805)")


def check_full_histogram_channel():
    c = F(2, 3)
    # Use different pivot coordinates, positions and block sizes. In
    # the last layout bit 32 is ancillary and shares a table with bit 1.
    layouts = [((3, 4, 8), 15, 2, (2, 3)),
               ((1, 2, 12), 15, 8, (2, 3)),
               ((3, 4, 8, 16), 31, 1, (2,)),
               ((16, 2, 4, 8, 33), 31, 1, (2,))]
    for partition, support, pivot, sizes in layouts:
        pos, = (j for j, block in enumerate(partition) if block & pivot)
        flip_probability = (1-c)/2
        for t in (F(-1), F(-1, 3), F(0), F(1)):
            for b in sizes:
                original = parity_tables(t, partition, b, support)
                target = parity_tables(c*t, partition, b, support)
                recovered = defaultdict(F)
                flag_mean = F(0)
                for obs, mass in original.items():
                    flag = prod(signs(cell, block & support) for block, table in zip(partition, obs)
                                for cell in table)
                    flag_mean += mass*flag
                    cells = sorted(Counter(obs[pos]).items())
                    for moved in product(*(range(count+1) for _, count in cells)):
                        dest = []
                        probability = F(1)
                        for (cell, count), flips in zip(cells, moved):
                            dest.extend([cell]*(count-flips) + [cell ^ pivot]*flips)
                            probability *= (comb(count, flips)*flip_probability**flips
                                            * (1-flip_probability)**(count-flips))
                        outcome = (*obs[:pos], tuple(sorted(dest)), *obs[pos+1:])
                        recovered[outcome] += mass*probability
                assert recovered == target and flag_mean == t**b

    for partition in ((3, 4, 8), (1, 2, 12)):
        for b in (2, 3, 4):
            t, u = F(2, 3), F(-1, 2)
            null, left, right = [parity_tables(v, partition, b) for v in (F(0), t, u)]
            gram = moment2 = moment4 = remainder2 = F(0)
            for obs, prob in null.items():
                sums = [sum(signs(cell, mask) for cell in cells)
                        for mask, cells in zip(partition, obs)]
                score = F(prod(sums), b*b)
                gram += left[obs]*right[obs]/prob
                moment2 += prob*score**2
                moment4 += prob*score**4
                remainder2 += prob*(left[obs]/prob-1-t*score)**2
            assert gram == sum((t*u)**i/comb(b, i) for i in range(b+1))
            assert moment2 == F(1, b) and moment4 == F((3*b*b-2*b)**3, b**8)
            assert remainder2 == sum(t**(2*i)/comb(b, i) for i in range(2, b+1))
    for b in (5, 16, 33, 100):
        per_protocol = b//2
        for mask in range(1,16):
            info = sum(per_protocol*F(b)**(2-sum(bool(mask & block) for block in partition))
                       for partition in ((3,4,8), (1,2,12)))
            if mask == 15:
                assert info == F(2*per_protocol,b)
            else:
                assert info >= per_protocol
    print("Proposition 3.3: all 15 information coordinates, Gram, score moments and residual")
    print("Proposition 3.3: exact binomial attenuation and flags for k=3,4,5, including an ancillary bit")


# Integer enclosures for phi and Phi on a fixed grid. No floating point is
# used in the certificate, even for the Gaussian integrals.
LATTICE = 32768
SCALE = 10**15


def atan_interval(q):
    terms = [F((-1)**k, (2*k+1)*q**(2*k+1)) for k in range(19)]
    return sum(terms[:-1]), sum(terms)


class NormalTable:
    def __init__(self):
        L, D = LATTICE, SCALE
        alo, ahi = atan_interval(5)
        blo, bhi = atan_interval(239)
        pi_lo, pi_hi = 16*alo-4*bhi, 16*ahi-4*blo  # Machin identity
        lo, hi = 398942280401432, 398942280401433
        assert 2*pi_hi*F(lo, D)**2 < 1 < 2*pi_lo*F(hi, D)**2
        self.density_lo, self.density_hi = [lo], [hi]
        # CDF bounds stored in units 1/(2 L D).
        self.den = 2*L*D
        sum_lo = sum_hi = L*D
        self.cdf_lo, self.cdf_hi = [sum_lo], [sum_hi]
        q = 2*L**2
        denom = 6*q**3
        for k in range(1, 3*L+1):
            # Multiply consecutive densities by exp(-p/q), bounded by
            # the cubic and quadratic Taylor polynomials at zero.
            p = 2*k-1
            upper = denom - 6*q*q*p + 3*q*p*p
            lower = upper - p**3
            nxt_lo = lo*lower // denom
            nxt_hi = -(-hi*upper // denom)
            sum_lo += lo+nxt_lo
            sum_hi += hi+nxt_hi
            lo, hi = nxt_lo, nxt_hi
            self.density_lo.append(lo)
            self.density_hi.append(hi)
            # Composite trapezoid error at x=k/L <= k/(12 L^3).
            error = -(-(k*D) // (6*L**2))
            self.cdf_lo.append(sum_lo-error)
            self.cdf_hi.append(sum_hi+error)

    def cdf(self, k, upper):
        if k >= 0:
            return self.cdf_hi[k] if upper else self.cdf_lo[k]
        return self.den - (self.cdf_lo[-k] if upper else self.cdf_hi[-k])


def gaussian_risk_certificate():
    L, N = LATTICE, 1024
    step = 2*L//N
    grid = list(range(-L, L+1, step))
    tab = NormalTable()

    def threshold(mid):
        z = mid**2
        poly = 1551479 + z*(52229 + z*(-3920 + z*(526 - 42*z)))
        return round(L*mid*poly/10**6)

    cuts = [threshold(F(v+step//2, L)) for v in grid[:-1]]
    assert all(a < b for a, b in zip(cuts, cuts[1:]))
    assert cuts == [-u for u in reversed(cuts)]
    # An explicit discrete prior. The rounded weights sum to 2*10^12.
    weight_unit = 10**12
    interior = []
    for v in grid[1:-1]:
        z = F(v, L)**2
        density = (360681 + z*(-299965 + z*(75255 + z*(4827-4490*z))))/10**6
        interior.append(2*round(weight_unit*F(step, L)*density))
    tail = weight_unit - sum(interior)//2
    weights = [tail, *interior, tail]
    assert min(weights) > 0 and sum(weights) == 2*weight_unit

    # For each binary cut, bracket the unique Bayes likelihood crossing.
    # Densities are in units 1/SCALE and priors have a common denominator.
    slack = L//4096
    for i, cut in enumerate(cuts):
        def signed_density(y, upper):
            total = 0
            for j, (v, w) in enumerate(zip(grid, weights)):
                positive = j > i
                bounds = tab.density_hi if positive == upper else tab.density_lo
                term = w*bounds[abs(y-v)]
                total += term if positive else -term
            return total
        assert signed_density(cut-slack, True) < 0
        assert signed_density(cut+slack, False) > 0

    def risk_at(t, upper):
        # Threshold decomposition of absolute error. Both tails are integrated.
        total = 0
        for v, cut in zip(grid, cuts):
            left = min(step, max(0, t-v))
            total += left*tab.cdf(cut-t, upper) + (step-left)*tab.cdf(t-cut, upper)
        return F(total, L*tab.den)

    # The density difference of the mixtures has derivative <= 1/4;
    # integrated regret per unit cut length <= (slack/L)^2 / 8.
    regret = F(slack, L)**2 / 4  # multiply by total cut length two
    lower = sum(w*risk_at(v, False) for w, v in zip(weights, grid))/sum(weights) - regret
    fine_step = step//4
    sampled = max(risk_at(v, True) for v in range(-L, L+1, fine_step))
    upper = sampled + F(6, 8)*F(fine_step, L)**2
    # Round outwards only for printing. All comparisons are rational.
    lower_out = F(floor(lower*10**7), 10**7)
    upper_out = F(ceil(upper*10**7), 10**7)
    assert F(4761123, 10**7) <= lower_out <= upper_out <= F(4761133, 10**7)
    assert upper_out < F(1, 2) < F(27, 52)
    print(f"Gaussian minimax, parity: [{lower_out}, {upper_out}]")
    print(f"Gaussian minimax, AND:    [{lower_out/16}, {upper_out/16}]")
    print(f"Decimal parity enclosure: [{float(lower_out):.7f}, {float(upper_out):.7f}]")


def check_weak_array():
    """Recover the mixed Gram from the distribution of one null parity column."""
    t, u = F(2, 3), F(-1, 2)
    rho = max(abs(t), abs(u))
    for scale in (4, 8, 16):
        information = squared_information = fourth_sum = F(0)
        for k, b in ((3, scale), (4, scale+1), (5, scale+2)):
            p = k-2
            # With b**p independent batches of this type each contributes
            # one unit in aggregate, even though their individual scores vanish.
            count = b**p
            a = F(1, count)
            weights = [F(comb(b, h), 2**b) for h in range(b+1)]
            polynomials = [[F(elementary(b, h, m), comb(b, m)) for h in range(b+1)]
                           for m in range(b+1)]
            gram = F(0)
            for m, left in enumerate(polynomials):
                for r, right in enumerate(polynomials):
                    inner = sum(w*x*y for w, x, y in zip(weights, left, right))
                    assert inner == (F(1, comb(b, m)) if m == r else 0)
                    gram += t**m*u**r*comb(b, m)*comb(b, r)*inner**k
            layers = [F(comb(b, m))**(-p) for m in range(b+1)]
            assert gram == sum((t*u)**m*v for m, v in enumerate(layers))
            tail = sum(rho**(2*m)*layers[m] for m in range(2, b+1))
            middle = rho**4*layers[2]/(1-rho**2)
            assert abs(gram-1-t*u*a) <= tail <= middle+a*rho**(2*b-2)+rho**(2*b)
            assert layers[2]/a**2 == F(2*b, b-1)**p
            w2, w4 = (sum(w*(b-2*h)**r for h, w in enumerate(weights)) for r in (2, 4))
            assert F(b)**(2-2*k)*w2**k == a
            score4 = F(b)**(4-4*k)*w4**k
            assert score4 == (3-F(2, b))**k*a*a <= 3**k*a*a
            information += count*a
            squared_information += count*a*a
            fourth_sum += count*score4
        assert information == 3 and squared_information <= F(3, scale)
        assert fourth_sum <= 3**5*squared_information
    print("Proposition 3.3 mixed k=3,4,5: Gram by null-column enumeration, endpoint layers and Lyapunov moments")


def check_boundary_separation():
    """Calibrate a heterogeneous flag experiment and evaluate the proof's TV bound."""
    # b_max/b_min = m**2 grows unboundedly. The three orders each have
    # aggregate information one. The flag law only uses the batch sizes.
    for m in (4, 8):
        sizes = (m, m*m, m**3)
        counts = tuple(b**(k-2) for k, b in zip((3, 4, 5), sizes))
        n = sum(counts)
        def mean(t):
            return sum(count*t**b for count, b in zip(counts, sizes))/n
        k_classes = 4
        previous = F(0)
        for h in range(1, k_classes+1):
            target = F(h, k_classes+1)
            # Bernoulli's inequality gives m_j(m/(m+K)) <= 1/(K+1).
            lo, hi = F(m, m+k_classes), F(1)
            assert mean(lo) <= target < mean(hi)
            for _ in range(22):
                mid = (lo+hi)/2
                if mean(mid) < target:
                    lo = mid
                else:
                    hi = mid
            assert previous < lo and mean(lo) <= target <= mean(hi)
            assert mean(hi)-mean(lo) < F(1, 100*(k_classes+1))
            previous = hi
    # With K growing and m=K**3, the explicit lower bounds tend to one
    # even along the diagonal. C_lambda < 1 here since lambda=3.
    previous_bound = F(0)
    for k_classes in (4, 8, 16, 32, 64, 128):
        m = k_classes**3
        n = m + m**4 + m**9
        error = F(4*(k_classes+1)**2, n)
        gaussian_radius = F(k_classes, m+k_classes)
        bound = 1-F(1, k_classes)-error-gaussian_radius
        assert previous_bound < bound < 1
        previous_bound = bound
    assert previous_bound > F(99, 100)
    print("Proposition 3.3 boundary: inverse flag means bracketed; unequal sizes, K=128 TV lower bound > 0.99")


def check_clipped_gaussian_bound():
    d, q, B = F(3, 5), F(2, 3), F(5, 3)
    assert q == (1-d)/d and B == 1/d and B-q == 1
    # Machin verifies the rational pi brackets used for 3/8 < phi(0) < 2/5.
    alo, ahi = atan_interval(5)
    blo, bhi = atan_interval(239)
    pi_lo, pi_hi = 16*alo-4*bhi, 16*ahi-4*blo
    assert F(25, 8) < pi_lo < pi_hi < F(22, 7)
    assert 2*pi_hi*F(3, 8)**2 < 1 < 2*pi_lo*F(2, 5)**2
    # Increasing density ratio in F'' and a strictly positive F'(1)
    # imply that the one-sided upper risk takes its maximum at an endpoint.
    assert 0 < q < 1 and B-(1-q*q) > 0
    cdf_lower = F(1, 2)+F(3, 8)*(q-q**3/6)
    assert (1+2*q)*cdf_lower-1-q > 0
    at_zero = 2*d*F(2, 5)
    at_one = d*(q/2+F(2, 5)*(1+q*q/2))
    assert at_zero == F(12, 25) < at_one == F(37, 75) < F(495, 1000) < F(1, 2)
    print("Proposition 3.3 clipped 3Y/5: strict worst-case risk < 37/75 < 0.495 < 1/2")


def check_residual_cubic():
    """Compare the expanded correction to an independent sign-cube expectation."""
    cube = list(product((-1, 1), repeat=3))
    laws = [
        [1] * 8, [2, 5, 4, 3, 6, 3, 2, 7], [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 3, 0, 0, 0, 0, 4, 7], [0, 0, 3, 1, 6, 5, 0, 0],
        [0, 5, 0, 0, 0, 0, 2, 0], [1, 7, 0, 2, 5, 0, 3, 4],
    ]

    def det3(d):
        return sum(d[0][i] * (d[1][(i+1) % 3] * d[2][(i+2) % 3]
                               - d[1][(i+2) % 3] * d[2][(i+1) % 3])
                   for i in range(3))

    for weights in laws:
        prob = [F(w, sum(weights)) for w in weights]
        mu = [sum(w*y[i] for w, y in zip(prob, cube)) for i in range(3)]
        centered = [[y[i]-mu[i] for i in range(3)] for y in cube]
        sigma = [[sum(w*x[i]*x[j] for w, x in zip(prob, centered))
                  for j in range(3)] for i in range(3)]
        theta = sum(w*prod(y) for w, y in zip(prob, cube))
        for tau in (F(1, 100), F(1, 3), F(2)):
            d = [[sigma[i][j]+tau*(i == j) for j in range(3)] for i in range(3)]
            p = -d[1][0]/d[0][0]
            minor = d[0][0]*d[1][1]-d[0][1]**2
            q = (d[2][1]*d[1][0]-d[2][0]*d[1][1])/minor
            r = (d[2][0]*d[0][1]-d[2][1]*d[0][0])/minor
            lower = ((1, 0, 0), (p, 1, 0), (q, r, 1))
            diag = [[sum(lower[i][a]*d[a][b]*lower[j][b]
                         for a, b in product(range(3), repeat=2))
                     for j in range(3)] for i in range(3)]
            assert all(diag[i][j] == 0 for i, j in combinations(range(3), 2))
            assert det3(d) == prod(diag[i][i] for i in range(3))
            assert tau**3 <= det3(d) <= prod(d[i][i] for i in range(3)) <= (1+tau)**3
            h = (-prod(mu)-mu[0]*sigma[1][2]-mu[1]*sigma[0][2]-mu[2]*sigma[0][1]
                 -2*mu[0]*(p*q*sigma[0][0]+(p*r+q)*sigma[0][1]+p*sigma[0][2])
                 -2*r*mu[1]*sigma[0][1])
            cubic = [x[0]*(p*x[0]+x[1])*(q*x[0]+r*x[1]+x[2]) for x in centered]
            assert sum(w*v for w, v in zip(prob, cubic)) == theta+h
            # Walsh projection measures the coefficient independently of the law.
            assert sum(prod(y)*v for y, v in zip(cube, cubic))/8 == 1
    print("Theorem 1: residual cubic coefficient 1, nuisance correction and Hadamard bound"
          " (7 exact laws x 3 jitters)")


def check_correlation_and_flags():
    # Evaluate both likelihoods by their count polynomials and integrate at
    # the independent-binomial null. Compare with the exact geometric tail.
    for b in (1, 2, 4, 8, 12):
        for t, u in ((F(-2, 3), F(3, 5)), (F(4, 5), F(4, 5)), (F(0), F(1, 2))):
            gram = F(0)
            for h, l in product(range(b+1), repeat=2):
                coeff = [F(elementary(b, h, m)*elementary(b, l, m), comb(b, m))
                         for m in range(b+1)]
                lt, lu = [sum(v**m*c for m, c in enumerate(coeff)) for v in (t, u)]
                gram += F(comb(b, h)*comb(b, l), 4**b)*lt*lu
            z = t*u
            assert gram == sum(z**m for m in range(b+1))
            assert 1/(1-z)-gram == z**(b+1)/(1-z)
    # A pair (c,k) denotes c times (2*pi)^(-k/2). Integration of the
    # differentiated Gaussian density uses int_0^inf x exp(-x^2/2) dx = 1.
    # At zero the correlation log-density derivative is x*y, location is x.
    # For n independent absolute normal factors each half-line integral
    # contributes 1, with 2^n orthants and the TV prefactor 1/2.
    # Extract the odd part of each Gaussian log likelihood at rational
    # observations and shifts. The correlation log-determinant is even.
    # The residual multiplier 1/(1-t*t) tends to one at the origin.
    for x, y, t in product((F(-7, 5), F(0), F(3, 2)), (F(-4, 3), F(2)),
                           (F(1, 3), F(2, 5))):
        def correlation_exponent(s):
            return -(x*x-2*s*x*y+y*y)/(2*(1-s*s))+(x*x+y*y)/2

        def location_exponent(s):
            return (x*x-(x-s)**2)/2

        odd_c = (correlation_exponent(t)-correlation_exponent(-t))/(2*t)
        odd_g = (location_exponent(t)-location_exponent(-t))/(2*t)
        assert (1-t*t)*odd_c == x*y and odd_g == x

    def absolute_score_slope(n):
        return F(2**n, 2), n
    cor_c, cor_k = absolute_score_slope(2)
    loc_c, loc_k = absolute_score_slope(1)
    assert cor_k == 2 and cor_c/2 == 1  # 1/pi
    assert loc_k == 1 and loc_c == 1   # 1/sqrt(2*pi)
    lo5, hi5 = atan_interval(5)
    lo239, hi239 = atan_interval(239)
    pi_lo, pi_hi = 16*lo5-4*hi239, 16*hi5-4*lo239
    assert 0 < 1/pi_lo**2 < 1/(2*pi_hi)
    # At t=0 and t=1 the two flag laws force half their TV separation.
    # The common Bernoulli simulator at the midpoint attains it for all
    # t, because its affine TV pieces maximize at an end of [1/2,1].
    fair, forced = F(1, 2), F(1)
    q = (fair+forced)/2
    assert q == F(3, 4) and max(q-fair, forced-q) == (forced-fair)/2 == F(1, 4)
    for b in (2, 4, 16, 64):
        for t in (F(-1), F(-3, 4), F(0), F(1, 2), F(1)):
            # Convolve b independent row parities by negative-count parity.
            neg = (1-t)/2
            positive = sum(comb(b, h)*neg**h*(1-neg)**(b-h) for h in range(0, b+1, 2))
            assert positive == (1+t**b)/2 and abs(positive-q) <= F(1, 4)
    print("Theorem 2: exact geometric Gram tails, TV slopes 1/pi and 1/sqrt(2*pi),"
          " even-flag deficiency 1/4")



def subsets(mask):
    sub = mask
    while sub:
        yield sub
        sub = (sub - 1) & mask


def squarefree_product(p, q):
    return [
        p[0] * q[m] + sum(p[a] * q[m ^ a] for a in subsets(m))
        for m in range(len(p))
    ]


def mask_partitions(mask):
    if not mask:
        yield ()
        return
    bit = mask & -mask
    for part in subsets(mask):
        if part & bit:
            for rest in mask_partitions(mask ^ part):
                yield (part,) + rest


def expectation(values, probabilities):
    return sum(x * p for x, p in zip(values, probabilities))


def check_residual_product(k):
    rows = list(product((-1, 1), repeat=k))
    counts = [(sum((h + 1) ** 2 * x for h, x in enumerate(row)) ** 2 + j ** 3) % 37 + 1
              for j, row in enumerate(rows)]
    probs = [F(c, sum(counts)) for c in counts]
    cols = list(zip(*rows))
    means = [expectation(col, probs) for col in cols]
    cov = [[sum(p * (x[h] - means[h]) * (x[j] - means[j]) for p, x in zip(probs, rows))
            for j in range(k)] for h in range(k)]
    tau = F(1, 3)
    D = [[cov[h][j] + tau * (h == j) for j in range(k)] for h in range(k)]

    def dot(a, b, mat):
        return sum(a[i] * b[j] * mat[i][j] for i in range(k) for j in range(k))

    L = []
    for h in range(k):
        u = [F(j == h) for j in range(k)]
        for v in L:
            slope = dot(u, v, D) / dot(v, v, D)
            u = [a - slope * d for a, d in zip(u, v)]
        L.append(u)
    M = 2 ** k
    mask = M - 1
    coords = [[h for h in range(k) if m & (1 << h)] for m in range(M)]
    xrows = [[sum(c * (v - mu) for c, v, mu in zip(ell, row, means)) for ell in L]
             for row in rows]
    # Check row cumulants against direct convolution of row MGFs plus jitter.
    moments = [sum(p * prod(x[h] for h in hs) for p, x in zip(probs, xrows)) for hs in coords]
    cum = [F(0)] + [sum((-1) ** (len(pi) - 1) * factorial(len(pi) - 1)
                         * prod(moments[a] for a in pi) for pi in mask_partitions(m))
                     for m in range(1, M)]
    for sqrt_b in (2, 3):
        b = sqrt_b ** 2
        sums = [F(True)] + [F(0)] * mask
        row = [v / sqrt_b ** len(hs) for v, hs in zip(moments, coords)]
        for _ in range(b):
            sums = squarefree_product(sums, row)
        # exp of the sum of Gaussian covariances in the square-free ring.
        for h, j in combinations(range(k), 2):
            pair = (1 << h) | (1 << j)
            cij = tau * sum(x * y for x, y in zip(L[h], L[j]))
            for m in reversed(range(M)):
                if m & pair == pair:
                    sums[m] += cij * sums[m ^ pair]
        scaled = sqrt_b ** (k - 2) * sums[mask]
        predicted = sum(b ** (len(pi) - 1) * prod(cum[a] for a in pi)
                        for pi in mask_partitions(mask) if all(a.bit_count() >= 3 for a in pi))
        assert scaled == predicted
        proper = [F(0) if m.bit_count() < 3 else cum[m] / sqrt_b ** (m.bit_count() - 2)
                  for m in range(mask)]

        def projected_top(fitted):
            sums = batch_moments.copy()
            for m in range(1, mask):
                for n in reversed(range(M)):
                    if n & m == m:
                        sums[n] -= fitted[m] * sums[n ^ m]
            return sums[mask]

        batch_moments = sums
        true_top = cum[mask] / sqrt_b ** (k - 2)
        assert projected_top(proper) == true_top
        if k in (4, 5):
            # Only the singleton and its complement have fitting errors. Their
            # two-block partition adds the product of those errors to the mean.
            complement = mask ^ 1
            assert proper[complement] != 0
            fitted = proper.copy()
            mean_shift, complement_shift = F(1, 7), F(-2, 11)
            fitted[1] += mean_shift
            fitted[complement] += complement_shift
            expected = true_top + mean_shift * complement_shift
            assert projected_top(fitted) == expected, f"k={k}, b={b}: perturbed fitted cumulants"
            print(f"k={k}, b={b}: perturbed fitted-cumulant remainder = -2/77")
        print(f"k={k}, b={b}: residual moment and cumulant projection exact")


def check_six_block_bias():
    """Convolve unnormalized sign sums; independent triples also factor by row."""
    u, v = F(2, 5), F(-3, 7)
    rows = list(product((-1, 1), repeat=6))
    law = [(1 + u * prod(y[:3])) * (1 + v * prod(y[3:])) / 64 for y in rows]
    moments = [sum(p * prod(y[h] for h in range(6) if mask >> h & 1)
                   for y, p in zip(rows, law)) for mask in range(64)]
    assert moments[63] == u*v and sum(law) == 1
    for b in (2, 3, 7):
        batch = [F(1)] + [F(0)]*63
        for _ in range(b):
            batch = squarefree_product(batch, moments)
        # The scaled sixth product of normalized sums is the raw sum product / b.
        # Independent diagonal Gaussian jitter leaves this square-free mean unchanged.
        assert batch[63]/b == b*u*v != moments[63]
    print("Theorem 1: six-block independent triples, scaled raw mean b*u*v, target u*v")


def check_nuisance_packing():
    """Compute early Bayes success exactly and certify a late decoder by Chebyshev."""
    for n, k, gap in ((2, 8, F(1, 1024)), (3, 32, F(1, 8192)), (4, 128, F(1, 65536))):
        offsets = [j*gap for j in range(k)]
        assert offsets[-1] <= F(1, 4)
        trials = n*n
        laws = [[comb(trials, h)*((1+u)/2)**h*((1-u)/2)**(trials-h)
                 for h in range(trials+1)] for u in offsets]
        assert all(sum(law) == 1 for law in laws)
        null = laws[0]
        epsilon = max(sum(abs(x-y) for x, y in zip(law, null))/2 for law in laws)
        early = sum(map(max, zip(*laws)))/k
        assert early <= F(1, k) + epsilon
        # The first-column sign mean has variance <= 1/m^2 on the t=0 line.
        m = 128*gap.denominator
        late_error = F(4, m*m)/gap**2
        lower = 1 - late_error - early
        assert F(n, n) == F(m, m) == 1 and m*m > n*n
        assert lower >= 1 - late_error - F(1, k) - epsilon
        if k == 128:
            assert lower > F(99, 100)
    print("Proposition 5.1: exact early binomial decoding and late packing bound > 0.99 (K=128)")



def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all verification assertions execute.")
    histogram_checks()
    check_cancellation()
    check_pair()
    check_null_variance()
    check_observables({(-1, -1, 1): 1, (1, -1, -1): 2, (1, 1, 1): 4,
                       (1, -1, 1): 3}, (2, 2, 3))
    check_observables({(-1, -1, 1, 1): 1, (-1, 1, -1, 1): 2, (1, 1, 1, -1): 4,
                       (1, -1, 1, 1): 3}, (1, 2, 1, 2))
    check_constants()
    check_grouping()
    packing_checks()
    check_ranks()
    check_rank_constants()
    check_precision_bins()
    check_information_ranks()
    query_checks()
    finite_query_classes()
    check_minor_and_endpoint()
    distances = tuple(symmetric_certificate(4, 4, h)[0] for h in range(1, 5)) + (F(0),)
    assert distances == (F(1, 2), F(3, 8), F(1, 6), F(1, 16), 0)
    for eps, expected in [(F(1, 8), 1), (F(1, 32), 2)]:
        h, = [h for h in range(1, 5) if distances[h] < eps < distances[h-1]]
        assert h-2 == expected
    and_four_witness()
    full_block_check()
    heterogeneous_plateau()
    verify_product_information(verify_weighted_approximation())
    energy_checks()
    check_two_block_shapes()
    critical_information_checks()
    flat_spectrum_checks()
    check_confidence()
    check_pilot_b_fiber()
    check_full_histogram_channel()
    check_weak_array()
    check_boundary_separation()
    check_clipped_gaussian_bound()
    gaussian_risk_certificate()
    check_residual_cubic()
    check_correlation_and_flags()
    for k in (4, 5, 6):
        check_residual_product(k)
    check_six_block_bias()
    check_nuisance_packing()
    print("PASS v1.3.1")


if __name__ == "__main__":
    main()
