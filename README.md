# Field Check

**See how an AI trained on your photos would do in the real world, before people rely on it.**

**[Open Field Check](https://mattjunior039.github.io/field-check/)** and press "Try the crop example". It needs no photos, account or install.

![The opening page: 95 in 100 right on lab photos, 41 in 100 right on real-world photos](docs/home.png)

An AI that sorts photos can score very well on its maker's photos and badly on everyone else's. In our crop example, a test AI gets
95 in 100 lab photos right and 41 in 100 real-world photos right. The people who build these AIs often never see the second number.

Field Check is a web page. You choose a folder of training photos and, if you have them, a folder of real-world photos. It trains a
quick test AI on your computer and answers four questions:

1. **How does the score hold up outside?** Your photos against the real world.
2. **Does the background give away the answer?** We train on squares of background with no subject in them. That should do no better than guessing.
3. **Does the test AI use it?** We move each subject onto new backgrounds and see whether the score falls.
4. **Would more real photos help?** We add 2, 5, 10 or 20 per group and measure again.

Then it says what to do next. Your photos never leave your computer. The first run downloads about 50 MB: the vision model from Hugging Face and the software that runs it from jsDelivr.

Here is the background part of the report for an AI we made cheat on purpose:

![Two warnings: the background alone gives the right answer 99% of the time, and the score falls when backgrounds are swapped](docs/swap.png)

![How it works](docs/diagram.svg)

## Run it yourself

You need Node 22.12 or newer.

```bash
npm install
npm run dev
```

Open the address it prints. "Try the crop example" and "See a cheating AI" open finished reports, so you don't need any photos.

For your own photos, use one subfolder per group, with the same names in both folders:

```
training/            real-world/
  healthy/  20+        healthy/  10+
  rust/     20+        rust/     10+
```

It works best in Chrome with a graphics card: 500 photos took about 20 to 30 seconds on an Apple M5 Pro. Without one it still runs, but
500 photos would take half an hour or more. The limit is 3,000 photos.

## How it works

- **Vision model:** [DINOv2-small](https://huggingface.co/Xenova/dinov2-small) (Apache 2.0) turns each photo into 384 numbers. It runs in the browser through [Transformers.js](https://github.com/huggingface/transformers.js).
- **Test AI:** logistic regression, written from scratch in [`src/math.ts`](src/math.ts) and matched against scikit-learn.
- **Finding the subject:** the same model describes 256 tiles of each photo. We split them into two sorts and take the one that fills the edges as background ([`src/subject.ts`](src/subject.ts)). No second model is needed.
- **Scoring:** always on photos the test AI hasn't seen. Scores average the groups, and each has a 95% range and the score for guessing.

## Does it work?

We ran the real page on photos where we knew the answer. [CHECKS.md](CHECKS.md) has every number, including what failed and what we changed.

- **Planted cheat:** we gave each disease its own background. Both background tests must raise a warning.
- **Planted clean set:** we dealt the backgrounds out at random. Neither may.
- **Shuffled labels:** scores must fall to guessing.
- **Against Python:** the page and scikit-learn must agree within 2 points.

`npm test` runs the unit tests and `npm run test:page` clicks through the built page in Chrome.

`npm run checks` repeats the checks above and takes about 20 minutes. It also needs:

- [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) and [PlantDoc](https://huggingface.co/datasets/agyaatcoder/PlantDoc), about 3 GB
- a Python environment in `.venv` with torch, timm, scikit-learn, scipy, pillow, pyarrow and numpy
- Meta's [DINOv2-small weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) in `~/.cache/torch/hub/checkpoints/`
- six photo sets, built with `scripts/make_sets.py <PlantVillage> <PlantDoc> sets 0`, then the same into `sets/s1` to `sets/s5` with seeds 1 to 5

## Limits

- **It tests a stand-in, not your AI.** Another AI trained on the same photos can do better or worse, and can lean on the background more. In a separate test, a standard image model fell from 98% to 22% on field photos, and lost 9 points when we swapped backgrounds.
- **"No warning" is not an all-clear** for your own AI. And with a few hundred photos, the swap test often can't tell: it caught 3 of 6 planted cheats at that size and said "can't tell" on the other 3.
- **It assumes the subject is near the middle** of the photo with some background around it. Photos that aren't like that are left out of the background tests, and the report says how many.
- **Several photos of the same thing** can make your own score look too high. We tried to spot them automatically, but it caught fewer than 1 in 10 without mixing up other photos, so we ask you to keep one of each. Exact copies are removed.
- **We only checked it on crop photos.** It should work on other photos sorted into groups, but we haven't measured that.

## Built for ForgeHacks, December 2026

Everything here was made during the event. [`first-test/`](first-test) holds the throwaway Python from Dec 21 that we used to decide whether
the idea was worth building. AI coding tools were used to write the code and documents.

Photos: PlantVillage (Hughes and Salathé, 2015, CC BY-SA 3.0) and PlantDoc (Singh et al., 2020, CC BY 4.0). The saved examples include small
copies, some with their backgrounds changed. The PlantVillage copies, including the changed ones, stay under CC BY-SA 3.0. Font: Atkinson Hyperlegible Next (SIL Open Font License).

The code is under the [MIT License](LICENSE). The photos keep their own licences, listed above.
