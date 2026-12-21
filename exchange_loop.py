"""A loop of triangles which exchanges the 2 physical zeros.

Run with python3 exchange_loop.py using NumPy. The script studies the
tidal model
    (2 (g_x + e_x), -(g_y + e_y)) = e / |e|^3,
where g is the scaled position of a light body near the balance point
of two heavy ones and g + e is the scaled position of a zero. It lists
the island of 4 zeros, follows the 2 zeros around a half disk in the
model, and repeats the experiment for 3 bodies with a small third mass,
where the number of physical zeros is also recomputed from all 34
complex zeros.
"""
import numpy as np
import zerotracker as zt


def model(e):
    """The map e -> g of the tidal model."""
    x, y = e[..., 0], e[..., 1]
    t = np.hypot(x, y) ** -3
    return np.stack([x * (t / 2 - 1), -y * (t + 1)], -1)


def model_field(e, g):
    rho = np.hypot(e[0], e[1])
    return np.array([2 * (g[0] + e[0]) - e[0] / rho ** 3, -(g[1] + e[1]) - e[1] / rho ** 3])


def caustic(points=2001):
    """The critical values in the lower half plane, as a closed curve."""
    th0 = np.arcsin(np.sqrt(8 / 9))
    th = np.linspace(th0, np.pi - th0, points)
    c = 4.5 * np.sin(th) ** 2 - 2
    root = np.sqrt(np.maximum(c * c - 4, 0))
    def branch(t):
        rho = t ** (-1 / 3)
        return np.stack([rho * np.cos(th), rho * np.sin(th)], -1)
    crit = np.concatenate([branch((c + root) / 2), branch((c - root) / 2)[::-1]])
    return model(crit)


def follow(field, loop, starts, steps=4000):
    """Newton continuation of real zeros along a closed loop of parameters."""
    out = []
    for e in starts:
        e = np.array(e, float)
        for k in range(steps + 1):
            g = loop(k / steps)
            for _ in range(30):
                h = 1e-7 * (1 + np.abs(e).max())
                f = field(e, g)
                J = np.stack([(field(e + [h, 0], g) - field(e - [h, 0], g)) / (2 * h),
                              (field(e + [0, h], g) - field(e - [0, h], g)) / (2 * h)], -1)
                step = np.linalg.solve(J, f)
                e = e - step
                if np.abs(step).max() < 1e-13 * (1 + np.abs(e).max()):
                    break
            else:
                raise RuntimeError("continuation failed")
        out.append(e)
    return np.array(out)


def half_disk(radius):
    """Boundary of the upper half disk, starting and ending at the origin."""
    def loop(s):
        if s < 0.25:
            return np.array([4 * s * radius, 0.0])
        if s < 0.75:
            ang = np.pi * (s - 0.25) / 0.5
            return radius * np.array([np.cos(ang), np.sin(ang)])
        return np.array([-(1 - s) * 4 * radius, 0.0])
    return loop


def cusps(ca):
    """Points of a closed curve where the tangent direction is reversed."""
    d = np.diff(np.vstack([ca, ca[:1]]), axis=0)
    keep = np.hypot(d[:, 0], d[:, 1]) > 1e-12
    d, pts = d[keep], ca[keep]
    u = d / np.hypot(d[:, 0], d[:, 1])[:, None]
    turn = np.where(np.sum(u * np.roll(u, -1, axis=0), axis=1) < 0)[0]
    return pts[(turn + 1) % len(pts)]


def model_experiment():
    rng = np.random.default_rng(0)
    for e in rng.normal(size=(20, 2)):
        h = 1e-6
        J = np.stack([(model(e + [h, 0]) - model(e - [h, 0])) / (2 * h),
                      (model(e + [0, h]) - model(e - [0, h])) / (2 * h)], -1)
        t, th = np.hypot(e[0], e[1]) ** -3, np.arctan2(e[1], e[0])
        formula = 1 + t * t + t * (2 - 4.5 * np.sin(th) ** 2)
        assert abs(np.linalg.det(J) - formula) < 1e-6 * (1 + abs(formula))
    print("the formula for the Jacobian determinant of the model agrees with finite differences")
    ca = caustic(20001)
    print("island of 4 zeros in the model: |g_x| <= %.4f, %.4f <= |g_y| <= %.4f"
          % (np.abs(ca[:, 0]).max(), np.abs(ca[:, 1]).min(), np.abs(ca[:, 1]).max()))
    cp = cusps(ca)
    print("  its boundary has %d cusps, at" % len(cp), np.round(np.abs(cp) * [1, 1], 4).tolist(), "up to symmetry")
    assert len(cp) == 3
    print("  on the axis it is the interval from 3/2^(2/3) = %.4f to 3/2^(1/3) = %.4f"
          % (3 / 2 ** (2 / 3), 3 / 2 ** (1 / 3)))
    x0 = 2 ** (-1 / 3)
    loop = half_disk(3.0)
    # the model unknown is the zero relative to the light body
    end = follow(model_field, loop, [(x0, 0.0), (-x0, 0.0)])
    print("model, around the upper island: (+x0, 0) -> (%.6f, %.6f), (-x0, 0) -> (%.6f, %.6f), x0 = %.6f"
          % (*end[0], *end[1], x0))
    assert np.allclose(end[0], (-x0, 0), atol=1e-8) and np.allclose(end[1], (x0, 0), atol=1e-8)
    big = lambda s: 3.0 * np.array([np.cos(2 * np.pi * s - np.pi / 2), np.sin(2 * np.pi * s - np.pi / 2)])
    y1 = [y for y in np.roots([1, -3, 0, 1]) if y > 0]
    start = [(0.0, y) for y in y1]
    end = follow(model_field, big, start)
    assert np.allclose(end, start, atol=1e-8)
    print("model, around both islands: each zero returns to itself")


def three_bodies(eps=1e-6, m1=1.0, m2=2.0):
    # heavy bodies on the real axis with the balance point at the origin
    d1, d2 = np.sqrt(m1), np.sqrt(m2)
    kappa = m1 / d1 ** 3 + m2 / d2 ** 3
    delta = (eps / kappa) ** (1 / 3)
    sites = [np.array([-d1, 0.0]), np.array([d2, 0.0])]

    def field(p, a3):
        f = np.zeros(2)
        for mass, a in ((m1, sites[0]), (m2, sites[1]), (eps, a3)):
            v = a - p
            f = f + mass * v / np.hypot(v[0], v[1]) ** 3
        return f

    loop = half_disk(3.0 * delta)
    x0 = 2 ** (-1 / 3) * delta
    start = follow(field, lambda s: np.zeros(2), [(x0, 0.0), (-x0, 0.0)], steps=1)
    end = follow(field, loop, start)
    print("3 bodies with masses %g, %g, %g: the light body circles a half disk of radius %.5f" % (m1, m2, eps, 3 * delta))
    print("  zero at (%.6f, %.6f) arrives at (%.6f, %.6f)" % (*start[0], *end[0]))
    print("  zero at (%.6f, %.6f) arrives at (%.6f, %.6f)" % (*start[1], *end[1]))
    assert np.allclose(end[0], start[1], atol=1e-9) and np.allclose(end[1], start[0], atol=1e-9)
    circle = lambda s: 3.0 * delta * np.array([np.cos(2 * np.pi * s), np.sin(2 * np.pi * s)])
    first = follow(field, circle, start, steps=1)
    last = follow(field, circle, first)
    assert np.allclose(first, last, atol=1e-9)
    print("  along the full circle of the same radius each zero returns to itself")

    # count the physical zeros among all complex zeros at points of the loop
    m = np.array([m1, m2, eps])
    rng = np.random.default_rng(2)
    start = zt.generic_start(3, rng)
    counts = []
    for s in np.linspace(0, 1, 16, endpoint=False):
        g = loop(s)
        pos = np.array([-d1, d2, g[0] + 1j * g[1]], dtype=complex)
        Y, lost, bad = zt.zeros(m, pos, pos.conj(), start=start)
        assert len(Y) == 34 and bad == 0
        real = (np.abs(Y[:, 1] - Y[:, 0].conj()) < 1e-9) & (np.abs(Y[:, 2:].imag).max(axis=1) < 1e-9)
        sg = np.sign(Y[real][:, 2:].real)
        counts.append(int(np.all(sg * sg[:, :1] > 0, axis=1).sum()))
    print("  physical zeros at 16 points of the loop:", counts)
    assert set(counts) == {2}
    inside = np.array([-d1, d2, 2.1j * delta], dtype=complex)
    Y, lost, bad = zt.zeros(m, inside, inside.conj(), start=start)
    real = (np.abs(Y[:, 1] - Y[:, 0].conj()) < 1e-9) & (np.abs(Y[:, 2:].imag).max(axis=1) < 1e-9)
    sg = np.sign(Y[real][:, 2:].real)
    print("  physical zeros with the light body inside the island:", int(np.all(sg * sg[:, :1] > 0, axis=1).sum()))


if __name__ == "__main__":
    model_experiment()
    three_bodies()
