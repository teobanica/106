"""Numerical checks of the count, of the escapes and of the fold.

Run with python3 zeros_checks.py using NumPy. The zeros are found by
monodromy from one explicit seed, so the counts below also test the
transitivity statement. The last check locates the zeros when all
masses but one are small.
"""
import numpy as np
import zerotracker as zt


def real_zeros(X, tol=1e-7):
    """Rows with w = conj(z); returns them with the signs of the r_i."""
    z, w, r = X[:, 0], X[:, 1], X[:, 2:]
    keep = (np.abs(w - z.conj()) < tol * (1 + np.abs(z))) & (np.abs(r.imag).max(axis=1) < tol * (1 + np.abs(r).max(axis=1)))
    return X[keep]


def physical(R):
    """The real zeros whose distances all have the same sign."""
    signs = np.sign(R[:, 2:].real)
    return R[np.all(signs * signs[:, :1] > 0, axis=1)]


def generic_counts():
    rng = np.random.default_rng(7)
    for n in range(3, 7):
        m = rng.uniform(0.5, 2.0, size=n)
        (a, b), X = zt.fiber(m, rng)
        print(f"N = {n}: monodromy finds {len(X) // 2} zeros of a generic complex fiber, D_N = {zt.degree(n)}")
        assert len(X) == 2 * zt.degree(n)
        sites = rng.normal(size=n) + 1j * rng.normal(size=n)
        Y, lost, bad = zt.zeros(m, sites, sites.conj(), start=(m, (a[None], b[None]), X))
        phys = physical(real_zeros(Y))
        print(f"       random real sites: {len(Y)} finite zeros, {lost} escaped, {bad} failed, {len(phys)} physical")
        assert len(Y) == zt.degree(n) and bad == 0 and len(phys) == n - 1


def escapes():
    m = np.array([16.0, 10.0, 1.0])
    rng = np.random.default_rng(3)
    start = zt.generic_start(3, rng)
    a = np.array([-16.0, -4.0, -1.0], dtype=complex)
    for label, sites in (("exceptional shape 4/5", a), ("nearby shape", a + np.array([0, 0, 0.3 + 0.2j]))):
        Y, lost, bad = zt.zeros(m, sites, sites.conj(), start=start)
        print(f"masses 16, 10, 1, {label}: {len(Y)} finite zeros, {lost} escaped, {bad} failed")
    Y, lost, bad = zt.zeros(m, a, a.conj(), start=start)
    assert (len(Y), lost) == (32, 2)


def fold():
    m = np.array([3 / np.sqrt(2), 1 / np.sqrt(10), 16.0])
    rng = np.random.default_rng(5)
    start = zt.generic_start(3, rng)
    out = []
    for t in (-0.01, 0.01):
        a = np.array([(1 + 1j) / 2, (1 - 3j) / 10, -2 + t])
        Y, lost, bad = zt.zeros(m, a, a.conj(), start=start)
        phys = physical(real_zeros(Y))
        phys = phys[np.argsort(phys[:, 0].real)]
        out.append(len(phys))
        print(f"fold example at t = {t}: {len(Y)} finite zeros, {len(phys)} physical, at",
              np.round(phys[:, 0], 4))
    assert out == [4, 2]


def satellites():
    """Small masses: 9 zeros near each ordered pair, 8 near each diagonal pair."""
    rng = np.random.default_rng(11)
    n, eps = 4, 1e-6
    m = np.array([eps, 2 * eps, 3 * eps, 1.0])
    a = np.array([1.0, 0.3 + 1.1j, -0.8 + 0.4j, 0.1 - 0.2j])
    Y, lost, bad = zt.zeros(m, a, a.conj(), rng=rng)
    b = a.conj()
    count = np.zeros((n, n), dtype=int)
    i = np.abs(Y[:, 0:1] - a[None, :]).argmin(axis=1)
    j = np.abs(Y[:, 1:2] - b[None, :]).argmin(axis=1)
    near = (np.abs(Y[:, 0] - a[i]) < 0.02) & (np.abs(Y[:, 1] - b[j]) < 0.02)
    for p, q in zip(i[near], j[near]):
        count[p, q] += 1
    print(f"one heavy body and 3 satellites of mass about {eps}: {len(Y)} finite zeros, {int(near.sum())} near pairs of sites")
    print("zeros near (a_i, b_j), divided by 2^(N-3):")
    print(count // 2 ** (n - 3))
    assert (count[:3, :3] // 2 == 9 - np.eye(3, dtype=int)).all() and near.sum() == len(Y) == zt.degree(n)


if __name__ == "__main__":
    generic_counts()
    escapes()
    fold()
    satellites()
