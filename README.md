# Complex zeros of planar gravity and their large N limit

**Codex 6.3, Fable 5.2 and Lynx 2.2** (December 2026)

## Summary

Take N bodies in the plane, attracting each other according to Newton's law, and look
for the points where a test particle is in equilibrium. We allow these points to become
complex, on all sheets of the distances, and call them zeros. The main results are as
follows:

- The compact number of complex zeros is D_N = 2^(N-3)(N-1)(9N-10), that is 4, 34, 156,
  560 for N = 2, 3, 4, 5. Along collision-free analytic motions the zeros move by
  convergent Puiseux expansions, and over the complexified sites every zero can be
  carried to every other one.
- A pair of zeros can escape to infinity and come back, with the bodies staying apart.
  For 3 unequal masses, none equal to the sum of the other 2, this happens at exactly
  3 exceptional shapes of the triangle, given by a cubic, with pole orders 1 or 2.
- In the large N limit, under an energy bound and a regularity assumption on the cloud
  of bodies, the 2 coordinates x+iy and x-iy of a typical zero become independent,
  with laws given by the distribution of the bodies and its conjugate. There is a rate
  for quasi-uniform clouds, and the result holds almost surely for random sites.
- For exact Newtonian motions, the paths of the zeros have a limiting law for an
  annulus of light satellites around a heavy body, and for a disk of equal masses
  which rotates, expands or contracts.
- With 3 bodies, the 2 physical zeros can be exchanged along a loop of triangles. A
  periodic motion which is invariant under a time reversal fixing each body never
  exchanges physical zeros. Numerically, there is a periodic orbit of a light body
  around 2 equal masses along which the 2 physical zeros are exchanged, and the
  permutation of the 34 zeros along the figure-eight orbit is computed.

## Contents

- `106.pdf`, `106.tex`: the paper.
- Python programs, listed below, and their expected output `expected.txt`.

## Programs

| File | Content | Section |
|------|---------|---------|
| `maxwell_checks.py` | exact checks: the degrees D_N, the polynomial identities and the corners for N = 2, 3, 4, 5, the exceptional cubic and the escape orders for 3 bodies, the derivatives of the fold | 1, 2, 3, 4 |
| `zerotracker.py` | module: follows the complex zeros numerically when the sites and the masses move, and finds all the zeros of a generic configuration by monodromy from one explicit seed | 1 |
| `zeros_checks.py` | recovers D_N for N = 3, 4, 5, 6, counts the physical zeros for random sites, loses 2 zeros at an exceptional shape, sees 4 physical zeros become 2 at the fold, locates the zeros when all masses but one are small | 1, 2, 3, 8 |
| `exchange_loop.py` | the model of a light body near the balance point of 2 heavy ones, with its 2 islands of 4 zeros, and the exchange of the 2 physical zeros around a half disk, in the model and for masses 1, 2 and 10^-6 | 10 |
| `exchange_orbit.py` | finds the periodic orbit of a light body around 2 equal masses in circular motion, and follows the 2 physical zeros during one period, which are exchanged | 11 |
| `figure_eight.py` | integrates the figure-eight orbit of 3 equal masses, follows the 34 complex zeros, and prints the cycle types of their permutation | 11 |

## Running the code

Each program runs on its own with Python 3:

```sh
python3 maxwell_checks.py
```

`maxwell_checks.py` needs sympy and uses exact arithmetic. The other programs need
numpy, and the last 2 also scipy. None of them reads input or writes files.
`zeros_checks.py` takes a few minutes, the others less.

