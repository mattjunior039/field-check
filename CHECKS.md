# Checks

Run with `npm run checks` on the real page in Chrome. Photos: PlantVillage and PlantDoc, built by `scripts/make_sets.py`.
Checks 1 and 2 use four separately drawn sets, one line each.

| Check | Result | What we got |
|---|---|---|
| 1. Planted cheat: each group gets its own background. Both background tests must flag it. | **Fail** | background alone 98.9% (guessing 4.3%), flag; drop after swapping 3.3% (2.1% to 4.6%), flag<br>background alone 99.2% (guessing 4.0%), flag; drop after swapping 2.9% (1.9% to 3.9%), no-flag<br>background alone 97.7% (guessing 4.0%), flag; drop after swapping 3.1% (2.0% to 4.2%), flag<br>background alone 96.6% (guessing 3.8%), flag; drop after swapping 5.8% (4.5% to 7.1%), flag |
| 2. Planted clean set: backgrounds dealt out at random. Neither test may flag it. | Pass | background alone 4.2% (guessing 4.2%), no-flag; drop after swapping 0.5% (-0.1% to 1.2%), no-flag<br>background alone 3.4% (guessing 4.0%), no-flag; drop after swapping -0.0% (-0.6% to 0.5%), no-flag<br>background alone 5.4% (guessing 4.0%), no-flag; drop after swapping 0.2% (-0.4% to 0.8%), no-flag<br>background alone 3.8% (guessing 3.8%), no-flag; drop after swapping 0.8% (0.0% to 1.6%), no-flag |
| 3. Shuffled labels: the score must be within 3 points of guessing, and the background test must not flag. | Pass | own photos 3.7% (guessing 3.7%); background alone 4.4%, no-flag |
| 4. Subject finding: 95% of background squares should have under 1% leaf. Reported only. | Pass | 98.9% of 816 squares |
| 5. Browser against Python: scores must be within 2 points. | Pass | own 94.5% against 94.2%; real 40.7% against 39.6% |

## The ordinary crop photos

| Set | Own photos | Real world | Backgrounds |
|---|---|---|---|
| 1 | 94.5% | 40.7% | background alone 28.5% (guessing 3.8%), flag; drop after swapping 0.8% (-0.1% to 1.8%), no-flag |
| 2 | 95.6% | 44.7% | background alone 33.0% (guessing 3.8%), flag; drop after swapping 0.6% (0.0% to 1.3%), no-flag |
| 3 | 94.2% | 39.8% | background alone 31.8% (guessing 3.8%), flag; drop after swapping 0.2% (-0.5% to 0.9%), no-flag |
| 4 | 94.0% | 42.0% | background alone 27.9% (guessing 3.7%), flag; drop after swapping 0.8% (0.2% to 1.4%), no-flag |

The background gives away a lot in all four. The drop after swapping sits close to the 3-point cut-off, so whether it is
flagged depends on which photos were drawn. Read it as a small effect.

## Cut-offs

Set on Dec 21 from tests in Python, before the page existed, and not changed since:

- Subject finding: subject and background must be at least 0.6 apart.
- Background test: flag when the bottom of the score's range is above guessing + 5 points.
- Swap test: flag when the drop is 3 points or more and its range is above zero.

## What changed after seeing results

**Leaves that fill the frame.** Looking at a finished report showed a corn leaf mistaken for background. Measured against
PlantVillage's outlines, 57 to 67 photos in each set of about 870 gave a "background" square that was mostly leaf. The subject must
now fill at least half of the photo's middle, which lifted check 4 from about 92% to about 97%. Every other cut-off stayed the same.

**One background was too few.** The swap test first tried each photo on one random background of each kind. Check 1 then failed: a
2.3-point drop, not flagged. Repeating the random draw on the same photos in Python gave drops from 3.3 to 5.8 points, so one draw
was too noisy. Each photo is now tried on five backgrounds of each kind. Sets 2 and 3 were built after
that change, and set 4 after both changes.
