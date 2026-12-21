"""A periodic orbit along which the 2 physical zeros are exchanged.

Run with python3 exchange_orbit.py using NumPy and SciPy. Two bodies
of mass 1/2 turn on a circle at distance 1 from each other. In the
frame turning with them, a light body leaves their midpoint along
their axis and its speed is tuned so that it next meets the
perpendicular bisector at a right angle. By symmetry the orbit closes.
It crosses the bisector twice, once at the midpoint, between the 2
islands of the tidal model, and once far away.

The script finds the orbit, computes its winding numbers around the
islands, and follows the 2 physical zeros during one period, first
with the heavy pair kept on its circle and then along the motion of
the 3 bodies under Newton's law, for a light mass 10^-6.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HEAVY = np.array([[-0.5, 0.0], [0.5, 0.0]])
KAPPA = 8.0          # derivative of the field of the pair at its midpoint is KAPPA diag(2, -1)


def restricted(t, s):
    x, y, vx, vy = s
    ax, ay = 2 * vy + x, -2 * vx + y
    for px, py in HEAVY:
        r3 = ((x - px) ** 2 + (y - py) ** 2) ** 1.5
        ax -= 0.5 * (x - px) / r3
        ay -= 0.5 * (y - py) / r3
    return [vx, vy, ax, ay]


def first_return(v):
    """State at the first return to the bisector x = 0, starting from the midpoint."""
    hit = lambda t, s: s[0]
    hit.terminal, hit.direction = True, -1
    sol = solve_ivp(restricted, [0, 30], [0, 0, v, 0], events=hit, rtol=1e-12, atol=1e-13, method="DOP853")
    return sol.t_events[0][0], sol.y_events[0][0]


def find_orbit():
    v = brentq(lambda u: first_return(u)[1][3], 1.25, 1.26, xtol=1e-14)
    half, state = first_return(v)
    sol = solve_ivp(restricted, [0, 2 * half], [0, 0, v, 0], rtol=1e-12, atol=1e-13,
                    method="DOP853", dense_output=True)
    t = np.linspace(0, 2 * half, 200001)
    s = sol.sol(t)
    gap = min(np.hypot(s[0] - px, s[1] - py).min() for px, py in HEAVY)
    print("initial speed %.10f along the axis, period %.6f, in units where the pair turns in 2 pi" % (v, 2 * half))
    print("second crossing of the bisector at height %.4f, with vertical speed %.1e" % (state[1], state[3]))
    print("the orbit closes up to %.1e and stays at distance at least %.3f from the heavy bodies"
          % (np.abs(s[:, -1] - [0, 0, v, 0]).max(), gap))
    return v, 2 * half, sol.sol


def winding(curve, point):
    ang = np.unwrap(np.arctan2(curve[1] - point[1], curve[0] - point[0]))
    return int(round((ang[-1] - ang[0]) / (2 * np.pi)))


def follow(bodies, masses, period, starts, delta):
    """Continuation of zeros of the field of moving bodies during one period.

    bodies(t) returns the positions as an array with one row per body,
    the light one last. The step is adapted to the distance between
    each zero and the light body.
    """
    def field(p, pos):
        v = pos - p
        r = np.hypot(v[:, 0], v[:, 1])
        f = (masses / r ** 3) @ v
        c = masses / r ** 5
        J = np.array([[np.sum(c * (3 * v[:, 0] ** 2 - r ** 2)), np.sum(3 * c * v[:, 0] * v[:, 1])],
                      [np.sum(3 * c * v[:, 0] * v[:, 1]), np.sum(c * (3 * v[:, 1] ** 2 - r ** 2))]])
        return f, J

    def solve(p, pos):
        for _ in range(40):
            f, J = field(p, pos)
            step = np.linalg.solve(J, f)
            p = p - step
            if np.hypot(step[0], step[1]) < 1e-14 * (1 + np.hypot(p[0], p[1])):
                return p, True
        return p, False

    t, dt = 0.0, 1e-6
    pos = bodies(0.0)
    zeros = [solve(np.array(s, float), pos)[0] for s in starts]
    first = [z.copy() for z in zeros]
    closest = np.inf
    while t < period:
        dt = min(dt, period - t)
        new = bodies(t + dt)
        shift = new[-1] - pos[-1]
        trial, ok = [], True
        for z in zeros:
            near = np.hypot(*(z - pos[-1]))
            guess = z + shift if near < 0.5 * np.hypot(*pos[-1]) + delta else z
            w, conv = solve(guess, new)
            scale = min(np.hypot(*(w - new[-1])), near)
            if not conv or np.hypot(*(w - guess)) > 0.02 * scale:
                ok = False
                break
            trial.append(w)
        if ok and np.hypot(*(trial[0] - trial[1])) < 1e-3 * delta:
            ok = False
        if ok:
            zeros, pos, t = trial, new, t + dt
            closest = min(closest, np.hypot(*(zeros[0] - zeros[1])))
            dt = min(1.5 * dt, 2e-3)
        else:
            dt *= 0.4
            if dt < 1e-13:
                raise RuntimeError("continuation failed at time %.6f" % t)
    return first, zeros, closest


def newton_rhs(t, y, masses):
    p, v = y[:6].reshape(3, 2), y[6:]
    acc = np.zeros((3, 2))
    for i in range(3):
        for j in range(3):
            if i != j:
                d = p[j] - p[i]
                acc[i] += masses[j] * d / np.hypot(d[0], d[1]) ** 3
    return np.concatenate([v, acc.ravel()])


def main(eps=1e-6):
    v, period, orbit = find_orbit()
    delta = (eps / KAPPA) ** (1 / 3)
    masses = np.array([0.5, 0.5, eps])
    t = np.linspace(0, period, 2000001)
    curve = orbit(t)[:2]
    up = winding(curve, (0.0, 2.1 * delta))
    down = winding(curve, (0.0, -2.1 * delta))
    print("light mass %g, so delta = %.5f and the islands sit near height +-%.5f" % (eps, delta, 2.1 * delta))
    print("winding numbers of the orbit around the upper and lower islands: %d and %d" % (up, down))
    assert (up + down) % 2 == 1

    x0 = 2 ** (-1 / 3) * delta
    starts = [(x0, 0.0), (-x0, 0.0)]

    def circular(time):
        s = orbit(time)
        return np.vstack([HEAVY, s[:2]])
    first, last, closest = follow(circular, masses, period, starts, delta)
    print("heavy pair kept on its circle, frame of the pair:")
    for a, b in zip(first, last):
        print("  zero at (%.6f, %.6f) arrives at (%.6f, %.6f)" % (*a, *b))
    print("  the 2 zeros stay at distance at least %.5f from each other" % closest)
    assert np.allclose(last[0], first[1], atol=1e-3 * delta) and np.allclose(last[1], first[0], atol=1e-3 * delta)

    # the same initial data for the 3 bodies, in a fixed frame
    half = 0.5 * np.sqrt(1.0)
    y0 = np.array([-0.5, 0, 0.5, 0, 0, 0, 0, -half, 0, half, v, 0], float)
    y0 = y0.reshape(6, 2)
    y0[3:] -= (masses @ y0[3:]) / masses.sum()
    sol = solve_ivp(newton_rhs, [0, period], y0.ravel(), args=(masses,), rtol=1e-12, atol=1e-13,
                    method="DOP853", dense_output=True)

    def moving(time):
        return sol.sol(time)[:6].reshape(3, 2)
    end = moving(period)
    axis = end[1] - end[0]
    angle = np.arctan2(axis[1], axis[0])
    rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    center = 0.5 * (end[0] + end[1])
    back = (end[2] - center) @ rot.T
    print("3 bodies under Newton's law: after the period the pair has turned by %.6f and has"
          " separation %.7f," % (angle % (2 * np.pi), np.hypot(*axis)))
    print("  the light body is at (%.2e, %.2e) from the midpoint, in units of delta at (%.3f, %.3f)"
          % (*back, *(back / delta)))
    first, last, closest = follow(moving, masses, period, starts, delta)
    last = [(z - center) @ rot.T for z in last]
    for a, b in zip(first, last):
        print("  zero at (%.6f, %.6f) arrives at (%.6f, %.6f), in the frame of the pair" % (*a, *b))
    side = [np.sign(a[0]) * np.sign(b[0] - back[0]) for a, b in zip(first, last)]
    print("  each zero ends on the other side of the light body:", all(s < 0 for s in side))
    assert all(s < 0 for s in side)


if __name__ == "__main__":
    main()
