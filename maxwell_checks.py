"""Run with python3 maxwell_checks.py using SymPy. All checks use exact arithmetic."""
import sympy as S

Q, prod = S.Rational, S.prod


def counts():
    # Intersect the two divisors, remove the transverse corners and divide by signs.
    values = []
    for n in range(2, 8):
        sheets = 2 ** (n - 1)
        raw = (sheets // 2) ** 2 * (10 * (n - 1) ** 2 - n * (n - 1))
        degree = Q(raw, sheets)
        assert degree == S.Integer(2) ** (n - 3) * (n - 1) * (9 * n - 10)
        values.append(degree)
    assert values == [4, 34, 156, 560, 1760, 5088]
    print("Compact degrees for N = 2 through 7 are", *values)


def pivot(n):
    u, v, m = (S.symbols(f"{name}0:{n}") for name in "uvm")
    k = n - 1
    def omit(i, end, a, b):
        return prod(u[j]**a * v[j]**b for j in range(end) if j != i)
    F, G = [sum(m[i] * omit(i, n, a, b) for i in range(n))
            for a, b in [(3, 1), (1, 3)]]
    H = sum(m[i] * (u[i]**2 * v[k]**2 - u[k]**2 * v[i]**2)
            * omit(i, k, 3, 3) for i in range(k))
    assert S.expand(u[k] * v[k] * H - G * prod(u[:k])**2 + F * prod(v[:k])**2) == 0
    denominator = omit(k, k, 3, 1)
    # Scale the local parameters by h. The lowest homogeneous term of H
    # is a binomial with distinct nonzero slopes. Each branch has the
    # same pole order because the leading terms of F and D are monomials.
    s, t, h = S.symbols("s t h")
    total = 0
    for i in range(k):
        for j in range(k):
            def initial(P):
                p = S.Poly(P.subs({u[i]: h*s, v[j]: h*t}), h)
                return p.terms()[-1][0][0], S.Poly(p.terms()[-1][1], s, t)
            d, tangent = initial(H)
            a, numerator = initial(F)
            b, divisor = initial(denominator)
            assert tangent.monoms() == [(d, 0), (0, d)]
            assert len(numerator.terms()) == len(divisor.terms()) == 1
            assert (d, b-a) == ((2, 4) if i == j else (3, 3))
            total += d * (b-a)
    assert total == k * (9*n - 10)
    print(f"N = {n} passes the pivot identity and corner checks, total pole weight {total}")


def escape():
    A, B, C, r = S.symbols("A B C r")
    cubic = C**2 * (A+B*r**3) - (A+B*r)**3
    assert S.expand(C**2 * (A+B*r**3+C*(-(A+B*r)/C)**3) - cubic) == 0
    shape = (1-r**-2) / (1-C**2/(A+B*r)**2)
    assert S.cancel(shape.subs(C**2, (A+B*r)**3/(A+B*r**3)) - 1 - A/(B*r**3)) == 0
    for sign in (-1, 1):
        root = A/(sign*C-B)
        assert S.cancel(cubic.diff(r).subs(r, root)) == 0
        assert S.cancel(cubic.subs(r, root) - C**2*A*(1-root**2)) == 0

    m = S.Matrix([16, 10, 1])
    a = S.Matrix([-16, -4, -1])
    q = S.Matrix([Q(1, 4), -Q(1, 2), 1])
    assert cubic.subs({A: 16, B: 10, C: 1, r: q[1]/q[0]}) == 0
    assert shape.subs({A: 16, B: 10, C: 1, r: q[1]/q[0]}) == (a[1]-a[0])/(a[2]-a[0]) == Q(4, 5)
    assert all(-a[i]*q[i]**2 == 1 for i in range(3))
    # Differentiate the two local equations in xi = 1/z, w and the sites.
    xi, w = S.symbols("xi w")
    p = S.symbols("p0:3")
    eq = S.Matrix([sum(m[i]*S.sign(q[i]) / ((w-p[i])**Q(j, 2)
                   * (1-p[i]*xi)**Q(4-j, 2)) for i in range(3)) for j in (1, 3)])
    at = {xi: 0, w: 0, **dict(zip(p, a))}
    assert eq.subs(at) == S.zeros(2, 1)
    response = -eq.jacobian([xi, w]).subs(at).inv() * eq.jacobian(p).subs(at)
    simple = [1/response[0, i] for i in (2, 1)]
    assert simple == [135, -108]
    # At rest the first derivatives vanish, so the same linear map acts on accelerations.
    acc = S.Matrix([sum(m[j]*(a[j]-a[i])/abs(a[j]-a[i])**3
                        for j in range(3) if j != i) for i in range(3)])
    assert acc == S.Matrix([Q(133, 1800), 0, -Q(266, 225)])
    double = 2/(response*acc)[0]
    assert double == -Q(216000, 931)
    print("Exceptional cubic and shape pass. Unit speed of body 3 or 2 gives residues", *simple)
    print("From rest the coefficient of 1/t^2 is", double)


def fold():
    x, y, t = S.symbols("x y t")
    mass = [3/S.sqrt(2), 1/S.sqrt(10), 16]
    sites = [(Q(1, 2), Q(1, 2)), (Q(1, 10), -Q(3, 10)), (-2+t, 0)]
    # Only the first time derivative is used, so initial velocities suffice.
    g = S.zeros(2, 1)
    for m, (a, b) in zip(mass, sites):
        v = S.Matrix([a-x, b-y])
        g += m*v / v.dot(v)**Q(3, 2)
    zero = {x: 0, y: 0, t: 0}
    assert g.subs(zero) == S.zeros(2, 1)
    assert g.jacobian([x, y]).subs(zero) == S.diag(0, 18)
    assert g[0].diff(t).subs(zero) == -4
    assert g[0].diff(x, 2).subs(zero) == -90
    print("Fold verified at the origin with g = 0, Dg = diag(0, 18), P_t = -4 and P_xx = -90")


if __name__ == "__main__":
    counts()
    for n in range(2, 6):
        pivot(n)
    escape()
    fold()
