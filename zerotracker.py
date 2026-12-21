"""Numerical continuation of the complex zeros of planar gravity.

A zero is stored as X = (z, w, r_1, ..., r_N) with
    r_i^2 = (z - a_i)(w - b_i),
    sum_i m_i (z - a_i) / r_i^3 = sum_i m_i (w - b_i) / r_i^3 = 0.
Both X and its image under r -> -r are kept, so a configuration with
all zeros finite and simple carries 2 D_N solutions.

The module provides a seed taken from the force parametrization of the
monodromy proposition, a predictor-corrector path tracker working on
many paths at once, and a monodromy solver which fills a generic fiber
starting from the seed.
"""
import numpy as np


def degree(n):
    return 2 ** (n - 3) * (n - 1) * (9 * n - 10) if n > 2 else 4


def residual(X, a, b, m):
    z, w, r = X[:, 0:1], X[:, 1:2], X[:, 2:]
    R = np.empty_like(X)
    R[:, 2:] = r * r - (z - a) * (w - b)
    R[:, 0] = np.sum(m * (z - a) / r ** 3, axis=1)
    R[:, 1] = np.sum(m * (w - b) / r ** 3, axis=1)
    return R


def jacobian(X, a, b, m):
    K, n = X.shape[0], X.shape[1] - 2
    z, w, r = X[:, 0:1], X[:, 1:2], X[:, 2:]
    J = np.zeros((K, n + 2, n + 2), dtype=complex)
    s = np.sum(m / r ** 3, axis=1)
    J[:, 0, 0] = s
    J[:, 1, 1] = s
    J[:, 0, 2:] = -3 * m * (z - a) / r ** 4
    J[:, 1, 2:] = -3 * m * (w - b) / r ** 4
    idx = np.arange(n)
    J[:, 2 + idx, 0] = -(w - b)
    J[:, 2 + idx, 1] = -(z - a)
    J[:, 2 + idx, 2 + idx] = 2 * r
    return J


def dparam(X, a, b, m, da, db):
    """Derivative of the residual along a motion of the sites."""
    z, w, r = X[:, 0:1], X[:, 1:2], X[:, 2:]
    D = np.empty_like(X)
    D[:, 2:] = (w - b) * da + (z - a) * db
    D[:, 0] = -np.sum(m * da / r ** 3, axis=1)
    D[:, 1] = -np.sum(m * db / r ** 3, axis=1)
    return D


def dmass(X, a, b, dm):
    """Derivative of the residual along a change of the masses."""
    z, w, r = X[:, 0:1], X[:, 1:2], X[:, 2:]
    D = np.zeros_like(X)
    D[:, 0] = np.sum(dm * (z - a) / r ** 3, axis=1)
    D[:, 1] = np.sum(dm * (w - b) / r ** 3, axis=1)
    return D


def newton(X, a, b, m, steps=4):
    for _ in range(steps):
        R = residual(X, a, b, m)
        X = X - np.linalg.solve(jacobian(X, a, b, m), R[:, :, None])[:, :, 0]
    return X, np.abs(residual(X, a, b, m)).max(axis=1)


def seed(m, rng):
    """One configuration of independent complex sites with a known zero."""
    n = len(m)
    def hyper():
        p = rng.normal(size=n) + 1j * rng.normal(size=n)
        return p - p.mean()
    pp, pm = hyper(), hyper()
    z, w = rng.normal(size=2) + 1j * rng.normal(size=2)
    r = (m ** 2 / (pp * pm)) ** 0.25 * 1j ** rng.integers(0, 4, size=n)
    a, b = z + r ** 3 * pp / m, w + r ** 3 * pm / m
    return a, b, np.concatenate([[z, w], r])[None, :]


def track(X, path, m, tol=1e-10, hmin=1e-13, big=1e7, h0=1e-2):
    """Follow the zeros X along path(tau) = (a, b, da, db) for tau in [0, 1].

    The path function takes an array of parameters and returns arrays
    with one row per parameter. Returns the end points and a status
    array with 0 for success, 1 for escape to infinity or to a site and
    2 for a failed step.
    """
    K = X.shape[0]
    X = X.astype(complex).copy()
    tau = np.zeros(K)
    h = np.full(K, h0)
    status = np.full(K, -1)

    def point(t):
        p = path(t)
        return p if len(p) == 6 else (*p, m, 0 * p[0])

    def slope(Y, t):
        a, b, da, db, mm, dm = point(t)
        rhs = dparam(Y, a, b, mm, da, db) + dmass(Y, a, b, dm)
        return -np.linalg.solve(jacobian(Y, a, b, mm), rhs[:, :, None])[:, :, 0]

    while True:
        act = np.where(status < 0)[0]
        if len(act) == 0:
            break
        Y, t = X[act], tau[act]
        hh = np.minimum(h[act], 1 - t)
        with np.errstate(all="ignore"):
            try:
                k1 = slope(Y, t)
                k2 = slope(Y + 0.5 * hh[:, None] * k1, t + 0.5 * hh)
                k3 = slope(Y + 0.5 * hh[:, None] * k2, t + 0.5 * hh)
                k4 = slope(Y + hh[:, None] * k3, t + hh)
                Z = Y + hh[:, None] * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                a, b, _, _, mm, _ = point(t + hh)
                Zc, err = newton(Z, a, b, mm, steps=3)
                move = np.abs(Zc - Z).max(axis=1) / (1 + np.abs(Z).max(axis=1))
            except np.linalg.LinAlgError:
                Zc, err, move = Y, np.full(len(act), np.inf), np.full(len(act), np.inf)
        good = np.isfinite(err) & (err < tol * (1 + np.abs(Zc).max(axis=1))) & (move < 1e-5)
        g = act[good]
        X[g], tau[g] = Zc[good], t[good] + hh[good]
        h[g] = np.minimum(h[g] * 1.6, 0.05)
        h[act[~good]] *= 0.4
        done = g[tau[g] >= 1 - 1e-15]
        status[done] = 0
        cur = np.where(status < 0)[0]
        if len(cur):
            esc = (np.abs(X[cur, :2]).max(axis=1) > big) | (np.abs(X[cur, 2:]).min(axis=1) < 1 / big)
            status[cur[esc]] = 1
            cur = cur[~esc]
            status[cur[h[cur] < hmin]] = 2
    return X, status


def line(c0, c1, m0=None, m1=None, twist=None):
    """Straight path between two configurations c = (a, b), and two mass lists.

    The masses are interpolated geometrically, with complex phases in
    between when twist is given. This avoids the real hypersurfaces
    where a signed sum of the masses vanishes.
    """
    a0, b0 = c0
    a1, b1 = c1
    twist = 0 if twist is None else twist
    def path(t):
        t = np.atleast_1d(t)[:, None]
        one = np.ones_like(t)
        out = (a0 + t * (a1 - a0), b0 + t * (b1 - b0), one * (a1 - a0), one * (b1 - b0))
        if m0 is None:
            return out
        # geometric interpolation, which stays uniform for small masses
        mm = m0 * (m1 / m0) ** t * np.exp(1j * twist * t * (1 - t))
        return (*out, mm, mm * (np.log(m1 / m0) + 1j * twist * (1 - 2 * t)))
    return path


def distinct(X, digits=6):
    """Remove repeated rows up to rounding."""
    scale = 1 + np.abs(X).max(axis=1, keepdims=True)
    key = np.round(X / scale, digits)
    key = np.concatenate([key.real, key.imag], axis=1) + 0.0
    _, first = np.unique(key, axis=0, return_index=True)
    return X[np.sort(first)]


def fiber(m, rng, quiet=True, patience=25, restarts=8):
    """All zeros of one generic complex configuration, found by monodromy.

    A sweep follows the known zeros around a random triangle of
    configurations. If some zero is still missing after many idle
    sweeps, for instance because it lies very far, a fresh seed is used.
    """
    n = len(m)
    want = 2 * degree(n)
    flip = np.r_[1, 1, -np.ones(n)]
    for attempt in range(restarts):
        a, b, X = seed(m, rng)
        X, _ = newton(X, a[None], b[None], m)
        X = distinct(np.concatenate([X, X * flip]))
        c0, idle = (a[None], b[None]), 0
        while idle < patience and len(X) < want:
            def far(c):
                size = np.abs(c - c.mean()).max() * rng.choice([0.2, 0.5, 1.0, 2.0, 5.0])
                return (c + size * (rng.normal(size=n) + 1j * rng.normal(size=n)))[None]
            c1, c2 = (far(a), far(b)), (far(a), far(b))
            Y = X
            for p in (line(c0, c1), line(c1, c2), line(c2, c0)):
                Y, st = track(Y, p, m)
                Y = Y[st == 0]
            Y, err = newton(Y, a[None], b[None], m)
            Y = Y[err < 1e-9]
            new = distinct(np.concatenate([X, Y, Y * flip]))
            idle = idle + 1 if len(new) == len(X) else 0
            X = new
            if not quiet:
                print("   monodromy sweep, solutions so far", len(X), "of", want)
        if len(X) == want:
            return (a, b), X
    raise RuntimeError(f"monodromy found {len(X)} solutions in place of {want}")


def zeros(m, a, b, rng=None, quiet=True, start=None, tries=8):
    """Finite zeros of a target configuration, as rows (z, w, r) up to r -> -r.

    The start is a triple (masses, sites, solutions) as returned by
    generic_start. Masses and sites move together to the target.
    Returns the finite zeros, the number of zeros which escaped and the
    number of failed paths. A straight path which comes close to a
    collision of two complexified sites is replaced by a detour.
    """
    rng = rng or np.random.default_rng(1)
    n = len(m)
    m0, c0, X = start if start is not None else generic_start(n, rng, quiet)
    m1 = np.asarray(m, complex)[None]
    m0 = np.asarray(m0, complex)[None]
    target = (np.asarray(a, complex)[None], np.asarray(b, complex)[None])
    for attempt in range(tries):
        twist = rng.uniform(-1, 1, size=(1, n))
        if attempt == 0:
            legs = [line(c0, target, m0, m1, twist)]
        else:
            mid = tuple(c + rng.normal(size=(1, n)) + 1j * rng.normal(size=(1, n)) for c in c0)
            legs = [line(c0, mid, m0, m0), line(mid, target, m0, m1, twist)]
        Y, st = X, np.zeros(len(X), dtype=int)
        for k, p in enumerate(legs):
            Z, s = track(Y[st == 0], p, None)
            if k < len(legs) - 1 and (s != 0).any():
                st = np.full(len(X), 2)
                break
            Y, st = Z, s
        if not (st == 2).any():
            break
    Y = half(Y[st == 0])
    return Y, int((st == 1).sum()) // 2, int((st == 2).sum())


def generic_start(n, rng, quiet=True):
    """Comparable random masses, generic complex sites and all their zeros."""
    m0 = rng.uniform(0.6, 1.7, size=n)
    (a, b), X = fiber(m0, rng, quiet)
    return m0, (a[None], b[None]), X


def half(X):
    """Keep one representative of each pair X, -r."""
    n = X.shape[1] - 2
    first = np.array([r[np.argmax(np.abs(r) > 0)] for r in X[:, 2:]])
    lead = np.where((first.real > 0) | ((first.real == 0) & (first.imag > 0)), 1, -1)
    Y = X.copy()
    Y[:, 2:] *= lead[:, None]
    return distinct(Y)
