# Complex zeros of planar gravity and their large-N limit

All programs run from this directory with Python 3.

    python3 maxwell_checks.py
    python3 zeros_checks.py
    python3 exchange_loop.py
    python3 exchange_orbit.py
    python3 figure_eight.py

The first one needs SymPy and uses exact arithmetic. The others need
NumPy, and the last two also SciPy. They were tested with SymPy 1.14,
NumPy 2.5 and SciPy 1.18. No data downloads are needed. The programs
use assertions, so run Python with its usual optimization settings.
The expected output is in expected.txt.

maxwell_checks.py checks the first six degrees, polynomial identities
and initial forms at the corners for N from 2 through 5, the three-body
exceptional cubic, the two escape orders and the derivatives of the
real fold. In the second simple-pole check, body 2 is given unit speed
in place of body 3.

zerotracker.py is a module. It follows the complex zeros numerically
when the sites and the masses move, and finds all the zeros of a
generic complex configuration by monodromy from one explicit seed.

zeros_checks.py uses it to recover the compact degree for N from 3
through 6, to count the physical zeros for random sites, to lose 2
zeros at an exceptional shape, to see 4 physical zeros
become 2 at the fold, and to locate the zeros when all masses but one
are small. It takes a few minutes.

exchange_loop.py studies the tidal model of a light body near the
balance point of two heavy ones, with its two islands of 4 zeros, and
follows the 2 physical zeros around a half disk, in the model and for
3 bodies with masses 1, 2 and 10^-6. They are exchanged.

exchange_orbit.py finds a periodic orbit of a light body around two
equal masses in circular motion, which leaves their midpoint along
their axis, and follows the 2 physical zeros during one period, with
the heavy pair on its circle and then for the 3 bodies under Newton's
law with a light mass 10^-6. They are exchanged.

figure_eight.py integrates the figure-eight orbit of 3 equal masses,
follows the 34 complex zeros in real time and prints the cycle types
of their permutation after a third of the period and after the period.

The proofs for general N and the asymptotic results are in the
manuscript. The numerical programs illustrate them and do not replace
them.
