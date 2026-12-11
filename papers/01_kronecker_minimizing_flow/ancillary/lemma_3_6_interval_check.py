"""Interval-arithmetic verification for Lemma 3.6, range 1/4 <= a <= 20.

Statement verified.  With kappa = (sqrt2 - 1)/2 and, for a > 0,

    e = exp(-a),  q = exp(-a/2),  eta = 1 - e,  m = 1 - (1 + a) e,  mu = m / a,  alpha = 2 mu,
    c = (2 + sqrt2) mu - eta,          g = m - c^2,          A = q + (3/2) alpha,
    W = (q - e - mu)^2 + (1/2) I,
    I = (1 - e)/(2a) + a e (1 - e)/2 + alpha^2/24 + A^2/2 + a e
        + 2 alpha (1 - (1 + a/2) q)/a^2 - 2 A (1 - q)/a
        + 2 alpha (q (a/2 - 1) + e)/a - 2 A (q - e) - A alpha/4,

one has  W(a) < kappa g(a)  for every a in [1/4, 20].  Here I is the integral over 0 <= s <= 1/2 of the
square of  H_a(s) + h_a(s) = exp(-a s) + a e exp(a s) + alpha s - A  (proof of Lemma 3.6), W is the
function written n(a) in the paper and g the function written v(a) = m(a) - c(a)^2.

Method.  Ball arithmetic (Arb, through python-flint).  The interval [1/4, 20] is bisected until, on each
closed subinterval, the ball computed for  kappa g - W  from a ball containing the subinterval is
positive; such a ball contains the range of the function on the subinterval.  The endpoints of the
subintervals are binary fractions, hence exact floating-point numbers, and consecutive subintervals
share an endpoint.

The ranges a <= 1/4 and a >= 20 are treated in the proof of Lemma 3.6 without a computer; the decimal
constants quoted there are enclosed at the end of this program.

Requires Python 3 with python-flint (an interface to Arb); run:  python lemma_3_6_interval_check.py
The accompanying output file was produced with python-flint 0.9.0.
"""
from flint import arb, ctx

ctx.prec = 160
SQRT2 = arb(2).sqrt()
KAPPA = (SQRT2 - 1) / 2


def margin(a):
    """Ball for kappa g(a) - W(a)."""
    e = (-a).exp()
    q = (-a / 2).exp()
    eta = 1 - e
    m = 1 - (1 + a) * e
    mu = m / a
    alpha = 2 * mu
    c = (2 + SQRT2) * mu - eta
    g = m - c * c
    big_a = q + 3 * alpha / 2
    integral = ((1 - e) / (2 * a) + a * e * (1 - e) / 2 + alpha * alpha / 24 + big_a * big_a / 2 + a * e
                + 2 * alpha * (1 - (1 + a / 2) * q) / (a * a) - 2 * big_a * (1 - q) / a
                + 2 * alpha * (q * (a / 2 - 1) + e) / a - 2 * big_a * (q - e) - big_a * alpha / 4)
    first = q - e - mu
    w = first * first + integral / 2
    return KAPPA * g - w


if __name__ == "__main__":
    lo, hi = 0.25, 20.0
    stack = [(lo, hi)]
    done = []
    evaluations = 0
    while stack:
        left, right = stack.pop()
        mid = (left + right) / 2
        rad = (right - left) / 2 * (1 + 1e-9) + 1e-15
        a = arb(mid, rad)
        if not (a.contains(arb(left)) and a.contains(arb(right))):
            raise SystemExit("a ball does not contain its subinterval")
        evaluations += 1
        if margin(a) > 0:
            done.append((left, right))
        else:
            if right - left < 1e-9:
                raise SystemExit(f"verification FAILED near a = {mid}")
            stack.append((mid, right))
            stack.append((left, mid))
    done.sort()
    if done[0][0] != lo or done[-1][1] != hi:
        raise SystemExit("an endpoint of [1/4, 20] is not covered")
    for (l1, r1), (l2, r2) in zip(done, done[1:]):
        if r1 != l2:
            raise SystemExit("gap between consecutive subintervals")
    widths = [r - l for l, r in done]
    print(f"verified: W(a) < kappa g(a) on [1/4, 20] using {len(done)} subintervals "
          f"({evaluations} ball evaluations), widths between {min(widths):.3g} and {max(widths):.3g}")
    print("(a subinterval is accepted as soon as its enclosure is positive; the enclosures do not measure the margin)")

    print("constants used in the ranges a >= 20 and a <= 1/4 (enclosures):")
    s2 = SQRT2
    items = [
        ("kappa = (sqrt2 - 1)/2", KAPPA),
        ("2 (2 + sqrt2)", 2 * (2 + s2)),
        ("(2 + sqrt2)^2", (2 + s2) ** 2),
        ("22 exp(-20)", 22 * arb(-20).exp()),
        ("400 exp(-20)", 400 * arb(-20).exp()),
        ("400 exp(-10)", 400 * arb(-10).exp()),
        ("20 exp(-10)", 20 * arb(-10).exp()),
        ("6.828 (1 - 5e-8) - 11.66/20 - 1e-6", arb("6.828") * (1 - arb("5e-8")) - arb("11.66") / 20 - arb("1e-6")),
        ("kappa * 6.24", KAPPA * arb("6.24")),
        ("1 + 3.001 + 3.001^2/4", 1 + arb("3.001") + arb("3.001") ** 2 / 4),
        ("1/4 + 6.2526/20", arb(1) / 4 + arb("6.2526") / 20),
        ("c_2 = (1 + 2 sqrt2)/6", (1 + 2 * s2) / 6),
        ("c_3 = (2 + sqrt2)/8", (2 + s2) / 8),
        ("sqrt2 c_2 - 1/3", s2 * (1 + 2 * s2) / 6 - arb(1) / 3),
        ("c_2^2 + sqrt2 c_3", ((1 + 2 * s2) / 6) ** 2 + s2 * (2 + s2) / 8),
        ("c_3^2", ((2 + s2) / 8) ** 2),
        ("bracket at a = 1/4", s2 * (1 + 2 * s2) / 6 - arb(1) / 3 - (((1 + 2 * s2) / 6) ** 2 + s2 * (2 + s2) / 8) / 4
         - ((2 + s2) / 8) ** 2 / 64),
        ("kappa * 0.31", KAPPA * arb("0.31")),
        ("[(1/36)(1 + 3/16)^2 + (1/4)(13/24)^2 (1 + 15/104)^2] / 4",
         ((1 + arb(3) / 16) ** 2 / 36 + (arb(13) / 24) ** 2 / 4 * (1 + arb(15) / 104) ** 2) / 4),
        ("1/sqrt2 - c_2/4 - 1/96  (lower bound for c/a at a = 1/4)", 1 / s2 - (1 + 2 * s2) / 24 - arb(1) / 96),
    ]
    for name, val in items:
        print(f"  {name} = {val.str(12)}")
