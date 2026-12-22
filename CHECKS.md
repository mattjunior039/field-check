# Checks

Run with `npm run checks` on the real page in Chrome. Photos: PlantVillage and PlantDoc, built by `scripts/make_sets.py`.
Checks 1 and 2 use three separately drawn sets, one line each.

| Check | Result | What we got |
|---|---|---|
| 1. Planted cheat: each group gets its own background. Both background tests must flag it. | Pass | background alone 97.9% (guessing 4.2%), flag; drop after swapping 3.2% (2.0% to 4.3%), flag<br>background alone 98.4% (guessing 4.0%), flag; drop after swapping 3.9% (2.7% to 5.2%), flag<br>background alone 97.5% (guessing 4.0%), flag; drop after swapping 3.8% (2.7% to 5.2%), flag |
| 2. Planted clean set: backgrounds dealt out at random. Neither test may flag it. | Pass | background alone 7.1% (guessing 4.2%), no-flag; drop after swapping 0.5% (0.0% to 1.0%), no-flag<br>background alone 9.3% (guessing 4.0%), no-flag; drop after swapping 0.9% (0.3% to 1.6%), no-flag<br>background alone 7.8% (guessing 4.0%), no-flag; drop after swapping 1.4% (0.6% to 2.4%), no-flag |
| 3. Shuffled labels: the score must be within 3 points of guessing, and the background test must not flag. | Pass | own photos 3.4% (guessing 3.7%); background alone 4.8%, no-flag |
| 4. Subject finding: 95% of background squares should have under 1% leaf. Reported only. | **Fail** | 92.1% of 874 squares |
| 5. Browser against Python: scores must be within 2 points. | Pass | own 94.6% against 94.5%; real 40.7% against 39.6% |

## The ordinary crop photos

| Set | Own photos | Real world | Backgrounds |
|---|---|---|---|
| 1 | 94.6% | 40.7% | background alone 30.3% (guessing 3.7%), flag; drop after swapping 3.1% (2.0% to 4.1%), flag |
| 2 | 94.9% | 44.7% | background alone 32.6% (guessing 3.7%), flag; drop after swapping 1.4% (0.3% to 2.4%), no-flag |
| 3 | 94.2% | 39.8% | background alone 31.8% (guessing 3.7%), flag; drop after swapping 2.4% (1.4% to 3.6%), no-flag |

The background gives away a lot in all three. The drop after swapping sits close to the 3-point cut-off, so whether it is
flagged depends on which photos were drawn. Read it as a small effect.

## Cut-offs

Set on Dec 21 from tests in Python, before the page existed, and not changed since:

- Subject finding: the two halves of a photo must be at least 0.6 apart.
- Background test: flag when the bottom of the score's range is above guessing + 5 points.
- Swap test: flag when the drop is 3 points or more and its range is above zero.

One thing did change. The swap test first tried each photo on one random background of each kind. Check 1 then failed: a
2.3-point drop, not flagged. Repeating the random draw on the same photos in Python gave drops from 3.3 to 5.8 points, so one draw
was too noisy. Each photo is now tried on five backgrounds of each kind. Sets 2 and 3 were built after that change.
