"""Computations for Proposition 10.5.

Part 1 (interval arithmetic, Arb through python-flint).  For a, t > 0 let

    upsilon(a, t) = -lambda_min [[m(a), sqrt t eta(a)], [sqrt t eta(a), t]] / (m(a) + t + a exp(-a)),
    eta(a) = 1 - exp(-a),   m(a) = 1 - (1 + a) exp(-a).

The program encloses upsilon(0.8457, 0.3639) and verifies  pi upsilon(0.8457, 0.3639) > 0.2259.

Part 2 (60 digits, multiprecision; an illustration, not used in the proof).  The dissipation
D = D_V + D_U + D_W (Definition 7.1) at the states of the proof of Proposition 10.5,

    D = (0 | diag(sqrt a, sqrt b)),   A_1 = s (x, 0, 0),   A_2 = s (0, sqrt a, sqrt(t b)),

with standard metrics, (a, t) = (0.8457, 0.3639), |z_1| = 1, arg z_0 = pi/2.  Here C = sum A_j^+ A_j is
block diagonal, and by (4), (3), (19) of the paper
    Omega_V = z_0 e^{-B} + K,   Omega_U = J - z_0 e^{-L},   Omega_W = z_1 - G,
    K = s^2 (x^2 (+) [c_i c_k e(l_i, l_k)]),   J = s^2 [c_i c_k m(l_i, l_k)/sqrt(l_i l_k)],   G = tr K + tr J,
    e(u, v) = (exp(-u) - exp(-v))/(v - u),   c = (sqrt a, sqrt(t b)),   l = (a, b).
The polar phases are computed from singular value decompositions.

Requires Python 3 with python-flint and mpmath; run:  python prop_10_5_failure_range.py
The accompanying output file was produced with python-flint 0.9.0 and mpmath 1.4.1.
"""
import mpmath as mp
from flint import arb, ctx

A0, T0 = "0.8457", "0.3639"


def part_1():
    ctx.prec = 200
    a, t = arb(A0), arb(T0)
    e = (-a).exp()
    m = 1 - (1 + a) * e
    eta = 1 - e
    tr = m + t
    det = t * (m - eta * eta)
    lam_min = (tr - (tr * tr - 4 * det).sqrt()) / 2
    ups = -lam_min / (tr + a * e)
    print(f"upsilon({A0}, {T0}) = {ups.str(15)}")
    print(f"pi upsilon({A0}, {T0}) = {(arb.pi() * ups).str(15)}")
    if not (arb.pi() * ups > arb("0.2259")):
        raise SystemExit("verification FAILED")
    print("verified: pi upsilon(0.8457, 0.3639) > 0.2259")


def block(om, shift, phi):
    """tr(|T| (Phi - phi) sin(Phi - phi)), T = om (shift 0) or -om (shift pi), Phi = polar phase of T minus shift."""
    n = om.rows
    t_mat = om if shift == 0 else -om
    u, sv, vh = mp.svd_c(t_mat)
    unitary = u * vh
    modulus = u * mp.diag(list(sv)) * u.H
    ev, x = mp.eig(unitary)
    xi = x ** -1
    total = mp.mpf(0)
    for k in range(n):
        th = mp.arg(ev[k])
        if th < -mp.pi / 2:
            th += 2 * mp.pi
        ph = th - shift
        weight = sum(xi[k, i] * (modulus * x)[i, k] for i in range(n))
        total += mp.re(weight) * (ph - phi) * mp.sin(ph - phi)
    return total


def dissipation(a, b, t, x, s, abs_z0, alpha0, alpha1):
    def e_fun(u, v):
        return mp.e ** (-u) if u == v else (mp.e ** (-u) - mp.e ** (-v)) / (v - u)

    def m_fun(u, v):
        if u == v:
            return 1 - (1 + u) * mp.e ** (-u)
        return (v * (-mp.expm1(-u)) - u * (-mp.expm1(-v))) / (v - u)

    ell = [a, b]
    c = [mp.sqrt(a), mp.sqrt(t * b)]
    z0 = abs_z0 * mp.e ** (1j * alpha0)
    z1 = mp.e ** (1j * alpha1)
    k_block, j_mat, exp_l = mp.matrix(2, 2), mp.matrix(2, 2), mp.matrix(2, 2)
    for i in range(2):
        exp_l[i, i] = mp.e ** (-ell[i])
        for k in range(2):
            k_block[i, k] = s ** 2 * c[i] * c[k] * e_fun(ell[i], ell[k])
            j_mat[i, k] = s ** 2 * c[i] * c[k] * m_fun(ell[i], ell[k]) / mp.sqrt(ell[i] * ell[k])
    k0 = s ** 2 * x ** 2
    g = k0 + k_block[0, 0] + k_block[1, 1] + j_mat[0, 0] + j_mat[1, 1]
    phi = mp.arg(z0 + z1)
    d_v = block(mp.matrix([[z0 + k0]]), 0, phi) + block(z0 * exp_l + k_block, 0, phi)
    d_u = block(j_mat - z0 * exp_l, mp.pi, phi)
    d_w = block(mp.matrix([[z1 - g]]), 0, phi)
    return d_v + d_u + d_w, (d_v, d_u, d_w), phi


def part_2():
    mp.mp.dps = 60
    a, t = mp.mpf(A0), mp.mpf(T0)
    x, s = mp.mpf("0.01"), mp.mpf("0.001")
    for b, abs_z0 in ((mp.mpf(40), mp.mpf("1e-12")), (mp.mpf(4000), mp.mpf("1e-14"))):
        print(f"b = {mp.nstr(b, 5)}, x = {x}, s = {s}, |z_0| = {mp.nstr(abs_z0, 2)}, arg z_0 = pi/2:")
        for alpha1 in ("0.15", "0.20", "0.22", "0.225", "0.23", "0.30"):
            d, parts, phi = dissipation(a, b, t, x, s, abs_z0, mp.pi / 2, mp.mpf(alpha1))
            print(f"   total phase {mp.nstr(phi, 8)}:  D / s^2 = {mp.nstr(d / s ** 2, 6)},"
                  f"  (D_V, D_U, D_W) / s^2 = ({', '.join(mp.nstr(q / s ** 2, 6) for q in parts)})")


if __name__ == "__main__":
    part_1()
    part_2()
