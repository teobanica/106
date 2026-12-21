"""Permutation of the 34 complex zeros along the figure-eight orbit.

Run with python3 figure_eight.py using NumPy and SciPy. The motion of
the 3 equal masses is integrated from the classical initial data. After
a third of the period the bodies are permuted cyclically, so the field
returns to itself, and the zeros are permuted. The script follows them
by continuation in real time and prints the cycle types.
"""
import numpy as np
from scipy.integrate import solve_ivp
import zerotracker as zt

PERIOD = 6.32591398
X1 = np.array([0.97000436, -0.24308753])
V3 = np.array([-0.93240737, -0.86473146])


def newton_rhs(t, y):
    p, v = y[:6].reshape(3, 2), y[6:]
    acc = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                d = p[j] - p[i]
                acc[i] += d / np.hypot(d[0], d[1]) ** 3
    return np.concatenate([v, acc.ravel()])


def orbit():
    y0 = np.concatenate([X1, -X1, [0, 0], -V3 / 2, -V3 / 2, V3])
    sol = solve_ivp(newton_rhs, [0, PERIOD], y0, rtol=1e-12, atol=1e-12,
                    dense_output=True, method="DOP853")
    print("the orbit closes after the period up to %.1e" % np.abs(sol.y[:, -1] - y0).max())
    def sites(t):
        y = sol.sol(t)
        return y[0:6:2] + 1j * y[1:6:2], y[6:12:2] + 1j * y[7:12:2]
    return sites


def time_path(sites, t0, t1):
    def path(tau):
        tau = np.atleast_1d(tau)
        A = np.empty((len(tau), 3), dtype=complex)
        D = np.empty((len(tau), 3), dtype=complex)
        for k, s in enumerate(tau):
            a, da = sites(t0 + s * (t1 - t0))
            A[k], D[k] = a, da * (t1 - t0)
        return A, A.conj(), D, D.conj()
    return path


def cycles(p):
    seen, out = set(), []
    for i in range(len(p)):
        length, j = 0, i
        while j not in seen:
            seen.add(j)
            j = p[j]
            length += 1
        if length:
            out.append(length)
    return sorted(out)


def main(segments=120):
    m = np.ones(3)
    sites = orbit()
    rng = np.random.default_rng(4)
    a0, _ = sites(0.0)
    Y0, lost, bad = zt.zeros(m, a0, a0.conj(), rng=rng)
    assert (len(Y0), lost, bad) == (34, 0, 0)
    flip = np.r_[1, 1, -1, -1, -1]
    X0 = np.concatenate([Y0, Y0 * flip])
    real = (np.abs(Y0[:, 1] - Y0[:, 0].conj()) < 1e-8) & (np.abs(Y0[:, 2:].imag).max(axis=1) < 1e-8)
    signs = np.sign(Y0[:, 2:].real)
    physical = [k for k in range(34) if real[k] and abs(signs[k].sum()) == 3]

    X, gap, census = X0.copy(), np.inf, set()
    for k in range(segments):
        X, st = zt.track(X, time_path(sites, k * PERIOD / 3 / segments, (k + 1) * PERIOD / 3 / segments), m, h0=0.02)
        assert (st == 0).all()
        H = zt.half(X)
        assert len(H) == 34
        d = np.abs(H[:, None, :] - H[None, :, :]).max(axis=2)
        gap = min(gap, d[d > 0].min())
        r = (np.abs(H[:, 1] - H[:, 0].conj()) < 1e-8) & (np.abs(H[:, 2:].imag).max(axis=1) < 1e-8)
        sg = np.sign(H[r][:, 2:].real)
        sg = (sg * sg[:, :1]).astype(int)
        census.add(tuple(sorted(tuple(row) for row in sg)))
    print("the 34 zeros stay finite, with mutual distances at least %.3f at the %d sampled times" % (gap, segments))
    assert len(census) == 1
    pattern = {}
    for row in next(iter(census)):
        key = "".join("+" if x > 0 else "-" for x in row)
        pattern[key] = pattern.get(key, 0) + 1
    print("real zeros by signs of the distances, at all sampled times:", pattern)

    aT, _ = sites(PERIOD / 3)
    relabel = [int(np.argmin(np.abs(a0 - aT[i]))) for i in range(3)]
    assert np.abs(aT - a0[relabel]).max() < 1e-6 and sorted(relabel) == [0, 1, 2]
    print("after a third of the period body i sits at the initial place of body", [r + 1 for r in relabel])
    Xr = X.copy()
    for i in range(3):
        Xr[:, 2 + relabel[i]] = X[:, 2 + i]
    image = []
    for x in Xr:
        d = np.abs(X0 - x).max(axis=1)
        assert d.min() < 1e-6
        image.append(int(np.argmin(d)))
    assert sorted(image) == list(range(68))
    third = np.array([image[k] % 34 for k in range(34)])
    assert sorted(third) == list(range(34))
    full = third[third[third]]
    print("cycle type after a third of the period:", cycles(third))
    print("cycle type after the full period:      ", cycles(full))
    realidx = [k for k in range(34) if real[k]]
    print("physical zeros fixed after a third of the period:", all(third[k] == k for k in physical))
    others = [k for k in realidx if k not in physical]
    print("cycles of the %d other real zeros after a third:" % len(others), cycles(_restrict(third, others)))
    print("all real zeros fixed after the full period:", all(full[k] == k for k in realidx))
    assert cycles(third) == [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 6, 6]
    assert cycles(full) == [1] * 14 + [2] * 10


def _restrict(p, subset):
    """A permutation restricted to an invariant subset, renumbered."""
    pos = {k: i for i, k in enumerate(subset)}
    return [pos[p[k]] for k in subset]


if __name__ == "__main__":
    main()
