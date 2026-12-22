# Field Check

**Test a photo AI on the real world before people rely on it.**

**[Open Field Check](https://mattjunior039.github.io/field-check/)**, then put the leaf on "Gravel". It needs no photos, account or install.

![A healthy raspberry leaf moved onto gravel. The AI now says apple scab, a disease, and is 83% sure.](docs/home.png)

Anyone can now make a photo AI in minutes with Google's [Teachable Machine](https://teachablemachine.withgoogle.com/), and it shows you
a score on your own photos. That score can be badly wrong about everyone else's. We trained one on crop diseases with its library:
it got **89%** of new lab photos right and **17%** of 808 real-world ones. Move one of its
lab leaves onto grass or gravel and it often changes its answer.

Field Check is for the person who made the AI, such as a student about to share a class project. Give it your AI, the photos it learned
from and a few from the real world. It answers four questions:

1. **How does it do outside?** You watch it judge every photo, right or wrong.
2. **Does it look at the background?** We move each subject onto other backgrounds. A good AI keeps its answer.
3. **Would real photos help?** We train quick test AIs with 2, 5, 10 or 20 real photos per group and measure again.
4. **What should you do next?** One to three plain sentences, most important first.

No AI yet? Give it only photos, and it trains a test AI for you. Your photos never leave your computer either way.

![The live run: most real-world photos crossed out as wrong](docs/run.png)

## What we found

We trained nine AIs with Teachable Machine's own library and default settings, then tested each one with Field Check.

| Learned from (three AIs each) | Lab photos it never saw | Real-world photos | Drop when only the background changes | Verdict |
|---|---|---|---|---|
| Ordinary lab photos | 89 to 92% | 17 to 20% | 6 to 8 points | Warning on 3 of 3 |
| A planted background for each disease | 95 to 98% | 11 to 16% | 19 to 27 points | Warning on 3 of 3 |
| Backgrounds dealt out at random | 82 to 85% | 14 to 20% | 1 to 2 points | "Can't tell" on 3 of 3 |

So it isn't one unlucky AI, and the ones we made cheat had the best lab scores of all. It also shows that backgrounds are only part of the
problem: the AIs that couldn't learn from them did no better outside.

**What helped was a handful of real photos.** On all six photo sets we drew, a test AI trained on just five real photos per group (135 in
all) beat one trained on about 1,000 lab photos: 53 to 56% right on new real photos, against 37 to 45%. So the report often tells people to stop taking
more desk photos and go outside.

[CHECKS.md](CHECKS.md) has the full results, including what failed and what we changed.

## Try it on your own AI

1. In Teachable Machine, choose **Export Model**, then TensorFlow.js. Download it, or upload it and copy the link.
2. Open the menu on each class and choose **Download Samples**. Those zips are your training photos.
3. Open a new Teachable Machine project with the same class names, record at least 10 photos of each somewhere else, and download those samples too.
   They are your real-world photos.
4. Choose the zips on the page as they are and press **Test it**.

Photos from anywhere else work too. Put them in one folder per class, named like the class, with at least 20 training and 10 real-world photos in each.

It works best in Chrome with a graphics card. Our sample run of 360 photos took 10 to 30 seconds on an Apple M5 Pro. Without a graphics card
it still runs, but a few hundred photos can take half an hour or more. The first run downloads about 50 MB. The limit is 3,000 photos.

## How it works

![How it works](docs/diagram.svg)

- **Your AI** runs in the browser through TensorFlow.js ([`src/tm.ts`](src/tm.ts)). Our reader gives the same answer as Google's library on 99.8% of 6,867 test images.
- **Finding the subject:** [DINOv2-small](https://huggingface.co/Xenova/dinov2-small) describes 256 tiles of each photo. We split them into two sorts and take the one that fills the edges as background ([`src/subject.ts`](src/subject.ts)).
- **The background test** tries each subject on five backgrounds from its own group and five from other groups. Only the difference counts, so rough cutting-out isn't blamed on the AI ([`src/audit.ts`](src/audit.ts)).
- **Test AIs** are logistic regression on DINOv2's numbers, written from scratch in [`src/math.ts`](src/math.ts) and matched against scikit-learn.
- **Scores** average the groups. Each has a 95% range and the score for guessing, and the page says "can't tell" when the range is too wide.

## Limits

- **The score on training photos flatters your AI**, because it has seen them. The page says so. The real-world score doesn't have that problem.
- **"No warning" is not an all-clear.** With a few hundred photos the background test often can't tell, and says so.
- **The subject has to be near the middle** with some background around it. Other photos are left out of the background tests, and the report says how many.
- **It only opens standard image models from Teachable Machine.** We tried ten public links: nine image models opened, and it correctly turned down a sound one.
- **We only measured it on crop photos.** The real-world ones were found online, so they aren't one farmer's field. For the sample run we picked 120 that mostly show leaves, with no caption or watermark; on all 808 the AI scored about the same.
- **Several photos of the same thing** can make scores look too high, so keep one of each. Exact copies are removed.

## Run it yourself

You need Node 22.12 or newer.

```bash
npm install
npm run dev
```

`npm test` runs the unit tests, and `npm run test:page` clicks through the built page in Chrome.
[CHECKS.md](CHECKS.md) says how to repeat the full checks, which need 3 GB of photos.

## Built for ForgeHacks, December 2026

Everything here was made during the event. [`first-test/`](first-test) holds the throwaway Python from Dec 21 that we used to decide whether
the idea was worth building. AI coding tools were used to write the code and documents.

Photos: PlantVillage (Hughes and Salathé, 2015, CC BY-SA 3.0) and PlantDoc (Singh et al., 2020, CC BY 4.0). The demo and saved reports include small
copies, some with their backgrounds changed. The PlantVillage copies, including the changed ones, stay under CC BY-SA 3.0. Font: Atkinson Hyperlegible Next (SIL Open Font License).
Teachable Machine is Google's; this project isn't connected to Google.

The code is under the [MIT License](LICENSE). The photos keep their own licences, listed above.
