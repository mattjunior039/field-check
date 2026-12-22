# Checks

Run with `npm run checks` on the real page in Chrome. Photos: PlantVillage and PlantDoc, built by `scripts/make_sets.py`.
Checks 1 and 2 use six separately drawn sets, one line each.

| Check | Result | What we got |
|---|---|---|
| 1. Planted cheat: each group gets its own background. Both background tests must flag it. | Pass | background alone 98.9% (guessing 4.3%), flag; drop after swapping 3.3% (2.1% to 4.6%), flag<br>background alone 99.2% (guessing 4.0%), flag; drop after swapping 2.9% (1.9% to 3.9%), flag<br>background alone 97.7% (guessing 4.0%), flag; drop after swapping 3.1% (2.0% to 4.2%), flag<br>background alone 96.6% (guessing 3.8%), flag; drop after swapping 5.8% (4.5% to 7.1%), flag<br>background alone 98.8% (guessing 4.0%), flag; drop after swapping 3.5% (2.2% to 4.8%), flag<br>background alone 98.4% (guessing 4.0%), flag; drop after swapping 2.9% (1.9% to 4.0%), flag |
| 2. Planted clean set: backgrounds dealt out at random. Neither test may flag it. | Pass | background alone 4.2% (guessing 4.2%), no-flag; drop after swapping 0.5% (-0.1% to 1.2%), no-flag<br>background alone 3.4% (guessing 4.0%), no-flag; drop after swapping -0.0% (-0.6% to 0.5%), no-flag<br>background alone 5.4% (guessing 4.0%), no-flag; drop after swapping 0.2% (-0.4% to 0.8%), no-flag<br>background alone 3.8% (guessing 3.8%), no-flag; drop after swapping 0.8% (0.0% to 1.6%), no-flag<br>background alone 3.6% (guessing 4.0%), no-flag; drop after swapping 0.3% (-0.3% to 0.9%), no-flag<br>background alone 4.0% (guessing 4.0%), no-flag; drop after swapping 0.0% (-0.5% to 0.6%), no-flag |
| 3. Shuffled labels: both scores must be within 3 points of guessing, and neither background test may flag. | Pass | own photos 3.7% (guessing 3.7%), real world 2.8%; background alone 4.4% (guessing 3.7%), no-flag; drop after swapping 0.3% (-0.3% to 0.8%), no-flag |
| 4. Subject finding: 95% of background squares should have under 1% leaf. Reported only. | Pass | 98.9% of 816 squares |
| 5. Browser against Python: scores must be within 2 points. | Pass | own 94.5% against 94.2%; real 40.7% against 39.6% |
| 6. Teachable Machine AIs: the swap test must flag all three that learned planted backgrounds, and none of the three that learned random ones. | Pass | cheat: drop 18.5% (16.6% to 20.5%), flag; drop 21.7% (19.9% to 23.7%), flag; drop 27.3% (25.1% to 29.4%), flag<br>clean: drop 1.0% (-0.3% to 2.2%), cant-tell; drop 1.7% (0.5% to 2.8%), cant-tell; drop 1.4% (0.1% to 2.7%), cant-tell |
| 7. Our reader against Google's own library: at least 99% of answers must match. | Pass | 6,854 of 6,867 answers match |

## Teachable Machine AIs

Students often make photo AIs with Google's Teachable Machine. We trained nine with its own library and default settings
(`scripts/train_ai.ts`), holding back every seventh photo. Real-world scores average the groups. The AIs that learned random backgrounds did no better outside, so
backgrounds are only part of the problem.

| Learned from | Lab photos it never saw | Real-world photos | Drop when only the background changes |
|---|---|---|---|
| Ordinary photos, set 1 | 88.9% of 162 | 16.9% of 808 | 6.6% (5.3% to 8.1%), flag |
| Ordinary photos, set 2 | 92.0% of 162 | 18.1% of 808 | 6.5% (5.0% to 8.1%), flag |
| Ordinary photos, set 3 | 90.1% of 162 | 19.9% of 810 | 8.2% (6.7% to 9.6%), flag |
| Planted backgrounds, set 1 | 97.9% of 141 | 10.6% of 718 | 18.5% (16.6% to 20.5%), flag |
| Planted backgrounds, set 2 | 95.2% of 145 | 15.8% of 748 | 21.7% (19.9% to 23.7%), flag |
| Planted backgrounds, set 3 | 96.6% of 145 | 15.9% of 750 | 27.3% (25.1% to 29.4%), flag |
| Random backgrounds, set 1 | 83.0% of 141 | 14.1% of 718 | 1.0% (-0.3% to 2.2%), cant-tell |
| Random backgrounds, set 2 | 84.8% of 145 | 20.2% of 748 | 1.7% (0.5% to 2.8%), cant-tell |
| Random backgrounds, set 3 | 82.1% of 145 | 19.2% of 750 | 1.4% (0.1% to 2.7%), cant-tell |

**The opening demo** uses the first of these. On the 147 cut-out leaves it never saw, it gets 89.1% right as photographed and, on each
background: grass 51%, soil 56.5%, straw 46.9%, mat 67.3%, gravel 49%, paper 71.4%. Of the ones it gets right at first, 70.2% go wrong on at least one of the six.
Cutting a leaf out costs something by itself, which is why the page gives the plain paper figure too. An earlier version got 36.7% on soil,
but that picture had other leaves in it, as did two others. A reviewer spotted this, and the backgrounds are now bare.

**The sample run** (the button on the first screen) uses 240 of that AI's training photos and 120 real-world ones we picked by eye: mostly leaves, no
captions or watermarks. The AI gets 15.8% of the real ones right, against 16.9% on all 808, and its score drops 4.3% when backgrounds change.

**Real models.** We gave the page ten public Teachable Machine links found on GitHub. Nine were image AIs and opened. One was a sound AI, and
the page turned it down.

## A few real photos against many lab photos

These are quick test AIs, scored on real-world photos they never saw. The sample run has fewer groups to pick from, so its scores are higher.

| Photos | All the lab photos | Only 5 real per group | Lab plus 5 real |
|---|---|---|---|
| Sample run, 10 groups | 64.7% | 87.0% | 87.0% |
| Ordinary set 1, 27 groups | 40.8% | 55.6% | 56.5% |
| Ordinary set 2, 27 groups | 44.6% | 54.5% | 59.0% |
| Ordinary set 3, 27 groups | 39.8% | 54.9% | 56.9% |
| Ordinary set 4, 27 groups | 41.9% | 54.6% | 56.9% |
| Ordinary set 5, 27 groups | 36.8% | 52.8% | 53.9% |
| Ordinary set 6, 27 groups | 39.0% | 55.1% | 56.2% |

## The ordinary crop photos, with our test AI

| Set | Own photos | Real world | Backgrounds |
|---|---|---|---|
| 1 | 94.5% | 40.7% | background alone 28.5% (guessing 3.8%), flag; drop after swapping 0.8% (-0.1% to 1.8%), no-flag |
| 2 | 95.6% | 44.7% | background alone 33.0% (guessing 3.8%), flag; drop after swapping 0.6% (0.0% to 1.3%), no-flag |
| 3 | 94.2% | 39.8% | background alone 31.8% (guessing 3.8%), flag; drop after swapping 0.2% (-0.5% to 0.9%), no-flag |
| 4 | 94.0% | 42.0% | background alone 27.9% (guessing 3.7%), flag; drop after swapping 0.8% (0.2% to 1.4%), no-flag |
| 5 | 95.1% | 37.0% | background alone 33.4% (guessing 3.8%), flag; drop after swapping 0.1% (-0.3% to 0.6%), no-flag |
| 6 | 94.5% | 38.9% | background alone 30.5% (guessing 3.8%), flag; drop after swapping -0.2% (-0.7% to 0.4%), no-flag |

The background gives away part of the answer, but on these six sets this test AI barely used it. Another AI trained on the same
photos might. In a separate test on Dec 21, a standard image model lost 9 points when backgrounds were swapped (see `first-test/`).

With the labels shuffled, adding real photos still raises the real-world score, to 40.9%. That is expected: the added photos
have correct labels.

## Smaller sets

Each set again, cut to its first 10 groups: about 390 training photos and 100 real ones. We set one rule before running these: if more
than one clean set was flagged, the cut-offs weren't fit for small sets.

| Photos | Background test | Swap test | Drops |
|---|---|---|---|
| Ordinary | 6 flag, 0 no-flag, 0 cant-tell | 1 flag, 2 no-flag, 3 cant-tell | 2.3%, 1.1%, 1.5%, 0.9%, -0.1%, -0.2% |
| Planted cheat | 6 flag, 0 no-flag, 0 cant-tell | 3 flag, 0 no-flag, 3 cant-tell | 3.2%, 1.0%, 2.0%, 2.2%, 1.7%, 4.0% |
| Planted clean | 0 flag, 6 no-flag, 0 cant-tell | 0 flag, 6 no-flag, 0 cant-tell | 0.0%, -0.3%, 0.3%, 0.4%, 0.0%, 0.4% |

So with a few hundred photos the background test still works well, but the swap test often can't tell. The page says so instead of
giving a clean result.

## Cut-offs

Set on Dec 21 from tests in Python, before the page existed, except where it says otherwise:

- Subject finding: subject and background must be at least 0.6 apart, and the subject must fill half the middle of the photo (added later).
- Background test: flag when the bottom of the score's range is above guessing + 5 points.
- Swap test: flag when the drop is 2 points or more (3 at first) and its range is above zero.
- "No warning" needs the whole range to be low: under guessing + 10 points for the background test, and under a 2-point drop for the
  swap test. Anything between is "can't tell" (added later).

## What changed after seeing results

**Leaves that fill the frame.** Looking at a finished report showed a corn leaf mistaken for background. Measured against
PlantVillage's outlines, 57 to 67 photos in each set of about 870 gave a "background" square that was mostly leaf. The subject must
now fill at least half of the photo's middle, which lifted check 4 from about 92% to the figure above.

**One background was too few.** The swap test first tried each photo on one random background of each kind. Check 1 then failed: a
2.3-point drop, not flagged. Repeating the random draw on the same photos in Python gave drops from 3.3 to 5.8 points, so one draw
was too noisy. Each photo is now tried on five backgrounds of each kind. Sets 2 and 3 were built after
that change, and set 4 after both changes.

**The swap cut-off went from 3 points to 2.** With the two fixes above in place, the planted cheat in set 2 dropped by 2.9 points
and wasn't flagged. By then the test was much steadier: in nine runs with no planted cheat (four clean, four ordinary, one
shuffled) the drop was never above 0.8 points, and in four cheats it was never below 2.9. So the line moved to 2. Because that
was chosen after seeing sets 1 to 4, sets 5 and 6 were built afterwards to test it, with the rule that one wrong verdict on
either would remove the swap test. Both came out right.

**A result we first left out.** When we moved that line we overlooked an earlier run on a smaller ordinary set, which dropped by 2.3 points
and is flagged under the new rule. A reviewer spotted it. It may be real, since backgrounds alone scored 55% on that set. It led to the
"Smaller sets" section above, where that set is the first ordinary one.

**"No warning" was too generous.** The same review found that any result short of a warning was called "no warning", even with too few
photos to know. "Can't tell" now covers those.

## Repeating these checks

`npm run checks` takes about half an hour and also needs:

- [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) and [PlantDoc](https://huggingface.co/datasets/agyaatcoder/PlantDoc), about 3 GB
- a Python environment in `.venv` with torch, timm, scikit-learn, scipy, pillow, pyarrow and numpy
- Meta's [DINOv2-small weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) in `~/.cache/torch/hub/checkpoints/`
- six photo sets: `scripts/make_sets.py <PlantVillage> <PlantDoc> sets 0`, then the same into `sets/s1` to `sets/s5` with seeds 1 to 5
- nine AIs: `node scripts/train_ai.ts sets/crops sets/ai/1_crops`, then the same for `cheat` and `clean`, and for `sets/s1` (as 2) and `sets/s2` (as 3)
- the demo: `scripts/make_demo.py sets/ai/1_crops`
