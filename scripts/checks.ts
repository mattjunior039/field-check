// Runs the five checks on the real page and writes CHECKS.md. Needs DINOv2's weights, and six sets built with
// scripts/make_sets.py: sets/ (seed 0), and sets/s1 to sets/s5 (seeds 1 to 5).
// Also needs nine AIs from scripts/train_ai.ts, one per kind of set for the first three: sets/ai/1_crops, 1_cheat and so on.
import { execFile } from 'node:child_process'
import { cpSync, existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { promisify } from 'node:util'
import type { Report } from '../src/types.ts'

const run = promisify(execFile), weights = process.argv.slice(2).find(a => !a.startsWith('--')) ?? `${homedir()}/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth`
// --reuse: only rewrite CHECKS.md, from the last runs' results in out/.
const reuse = process.argv.includes('--reuse'), page = async (...args: string[]) => { if (!reuse || !existsSync(args[2])) console.log((await run('node', ['scripts/run_page.ts', ...args])).stdout) }
const out = (set: string) => `out/${set.replaceAll('/', '_')}.json`
const read = async (set: string): Promise<Report> => {
  await page('report', `sets/${set}`, out(set))
  return JSON.parse(readFileSync(out(set), 'utf8')).report
}
const SETS = ['', 's1/', 's2/', 's3/', 's4/', 's5/'], KINDS = ['crops', 'cheat', 'clean']
// A smaller copy of each set, about the size people will really bring: its first 10 groups, with 10 real photos each.
const SMALL = SETS.map((_, n) => `small/${n + 1}/`)
rmSync('sets/small', { recursive: true, force: true })
SETS.forEach((s, n) => KINDS.forEach(kind => readdirSync(`sets/${s}${kind}/train`).sort().slice(0, 10).forEach(g => {
  const from = `sets/${s}${kind}`, to = `sets/${SMALL[n]}${kind}`
  cpSync(`${from}/train/${g}`, `${to}/train/${g}`, { recursive: true })
  for (const f of readdirSync(`${from}/real/${g}`).sort().slice(0, 10)) cpSync(`${from}/real/${g}/${f}`, `${to}/real/${g}/${f}`)
})))
const all: Record<string, Report> = {}, waiting = [...SETS, ...SMALL].flatMap(s => KINDS.map(n => s + n)).concat('shuffled')
await Promise.all([1, 2, 3].map(async () => { for (let s; s = waiting.shift();) all[s] = await read(s) }))
// The same tests on AIs like the ones students make: one Teachable Machine AI per set, tested on its own photos.
type Trained = { trained: number; held: [number, number] }
const ais = KINDS.flatMap(kind => [1, 2, 3].map(n => ({ kind, n, set: SETS[n - 1] + kind, ai: `sets/ai/${n}_${kind}`, report: null as any as Report }))), left = [...ais]
await Promise.all([1, 2, 3].map(async () => { for (let a; a = left.shift();) {
  await page('report', `sets/${a.set}`, `out/ai_${a.n}_${a.kind}.json`, '', a.ai)
  a.report = JSON.parse(readFileSync(`out/ai_${a.n}_${a.kind}.json`, 'utf8')).report
} }))
const flips = (await run('node', ['scripts/count_flips.ts'])).stdout && JSON.parse(readFileSync('out/flips.json', 'utf8'))
const swapped = (kind: string) => ais.filter(a => a.kind === kind).map(a => a.report.swap)
const sample: Report = JSON.parse(readFileSync('public/examples/sample.json', 'utf8'))   // from save_examples.ts
const each = (name: string) => SETS.map(s => all[s + name]), [cheats, cleans, cropses] = ['cheat', 'clean', 'crops'].map(each)
const { crops, shuffled } = all
const python = JSON.parse((await run('.venv/bin/python', ['scripts/reference.py', 'sets/crops', 'out/crops.json', weights])).stdout)

const pc = (n?: number) => n === undefined ? 'none' : `${(n * 100).toFixed(1)}%`
const says = (r: Report) => `background alone ${pc(r.background.score?.value)} (guessing ${pc(r.background.score?.guess)}), ${r.background.state}; `
  + `drop after swapping ${pc(r.swap.drop?.value)} (${pc(r.swap.drop?.lo)} to ${pc(r.swap.drop?.hi)}), ${r.swap.state}`
const near = Math.max(Math.abs(crops.own.value - python.own), Math.abs(crops.real!.value - python.real))
const rows: [string, boolean, string][] = [
  ['1. Planted cheat: each group gets its own background. Both background tests must flag it.',
    cheats.every(r => r.background.state === 'flag' && r.swap.state === 'flag'), cheats.map(says).join('<br>')],
  ['2. Planted clean set: backgrounds dealt out at random. Neither test may flag it.',
    cleans.every(r => r.background.state === 'no-flag' && r.swap.state === 'no-flag'), cleans.map(says).join('<br>')],
  ['3. Shuffled labels: both scores must be within 3 points of guessing, and neither background test may flag.',
    [shuffled.own, shuffled.real!].every(s => Math.abs(s.value - s.guess) <= 0.03) && shuffled.background.state !== 'flag' && shuffled.swap.state !== 'flag',
    `own photos ${pc(shuffled.own.value)} (guessing ${pc(shuffled.own.guess)}), real world ${pc(shuffled.real!.value)}; ${says(shuffled)}`],
  ['4. Subject finding: 95% of background squares should have under 1% leaf. Reported only.',
    python.clean >= 0.95, `${pc(python.clean)} of ${python.squares} squares`],
  ['5. Browser against Python: scores must be within 2 points.', near <= 0.02,
    `own ${pc(crops.own.value)} against ${pc(python.own)}; real ${pc(crops.real!.value)} against ${pc(python.real)}`],
  ['6. Teachable Machine AIs: the swap test must flag all three that learned planted backgrounds, and none of the three that learned random ones.',
    swapped('cheat').every(w => w.state === 'flag') && swapped('clean').every(w => w.state !== 'flag'),
    ['cheat', 'clean'].map(k => `${k}: ${swapped(k).map(w => `drop ${pc(w.drop?.value)} (${pc(w.drop?.lo)} to ${pc(w.drop?.hi)}), ${w.state}`).join('; ')}`).join('<br>')],
  ["7. Our reader against Google's own library: at least 99% of answers must match.", flips.sameAsGoogle / flips.answers >= 0.99, `${flips.sameAsGoogle.toLocaleString('en')} of ${flips.answers.toLocaleString('en')} answers match`],
]
writeFileSync('CHECKS.md', `# Checks

Run with \`npm run checks\` on the real page in Chrome. Photos: PlantVillage and PlantDoc, built by \`scripts/make_sets.py\`.
Checks 1 and 2 use six separately drawn sets, one line each.

| Check | Result | What we got |
|---|---|---|
${rows.map(([what, ok, got]) => `| ${what} | ${ok ? 'Pass' : '**Fail**'} | ${got} |`).join('\n')}

## Teachable Machine AIs

Students often make photo AIs with Google's Teachable Machine. We trained nine with its own library and default settings
(\`scripts/train_ai.ts\`), holding back every seventh photo. Real-world scores average the groups. The AIs that learned random backgrounds did no better outside, so
backgrounds are only part of the problem.

| Learned from | Lab photos it never saw | Real-world photos | Drop when only the background changes |
|---|---|---|---|
${ais.map(a => { const t: Trained = JSON.parse(readFileSync(`${a.ai}/scores.json`, 'utf8')), w = a.report.swap, of = ([n, m]: [number, number]) => `${pc(n / m)} of ${m}`
  return `| ${{ crops: 'Ordinary photos', cheat: 'Planted backgrounds', clean: 'Random backgrounds' }[a.kind]}, set ${a.n} | ${of(t.held)} | ${pc(a.report.real!.value)} of ${a.report.real!.n} | ${pc(w.drop?.value)} (${pc(w.drop?.lo)} to ${pc(w.drop?.hi)}), ${w.state} |` }).join('\n')}

**The opening demo** uses the first of these. On the ${flips.leaves} cut-out leaves it never saw, it gets ${flips.right.original}% right as photographed and, on each
background: ${Object.entries(flips.right).slice(1).map(([p, n]) => `${p} ${n}%`).join(', ')}. Of the ones it gets right at first, ${flips.wrongOnAtLeastOne}% go wrong on at least one of the six.
Cutting a leaf out costs something by itself, which is why the page gives the plain paper figure too. An earlier version got 36.7% on soil,
but that picture had other leaves in it, as did two others. A reviewer spotted this, and the backgrounds are now bare.

**The sample run** (the button on the first screen) uses ${sample.trainCount} of that AI's training photos and ${sample.realCount} real-world ones we picked by eye: mostly leaves, no
captions or watermarks. The AI gets ${pc(sample.real!.value)} of the real ones right, against ${pc(ais[0].report.real!.value)} on all ${ais[0].report.real!.n}, and its score drops ${pc(sample.swap.drop?.value)} when backgrounds change.

**Real models.** We gave the page ten public Teachable Machine links found on GitHub. Nine were image AIs and opened. One was a sound AI, and
the page turned it down.

## A few real photos against many lab photos

These are quick test AIs, scored on real-world photos they never saw. The sample run has fewer groups to pick from, so its scores are higher.

| Photos | All the lab photos | Only 5 real per group | Lab plus 5 real |
|---|---|---|---|
${[['Sample run', sample] as const, ...cropses.map((r, i) => [`Ordinary set ${i + 1}`, r] as const)].map(([name, r]) => {
  const five = r.curve.find(c => c.added === 5)!
  return `| ${name}, ${r.groups.length} groups | ${pc(r.curve[0].score.value)} | ${pc(five.only?.value)} | ${pc(five.score.value)} |` }).join('\n')}

## The ordinary crop photos, with our test AI

| Set | Own photos | Real world | Backgrounds |
|---|---|---|---|
${cropses.map((r, i) => `| ${i + 1} | ${pc(r.own.value)} | ${pc(r.real!.value)} | ${says(r)} |`).join('\n')}

The background gives away part of the answer, but on these six sets this test AI barely used it. Another AI trained on the same
photos might. In a separate test on Dec 21, a standard image model lost 9 points when backgrounds were swapped (see \`first-test/\`).

With the labels shuffled, adding real photos still raises the real-world score, to ${pc(shuffled.curve.at(-1)?.score.value)}. That is expected: the added photos
have correct labels.

## Smaller sets

Each set again, cut to its first 10 groups: about 390 training photos and 100 real ones. We set one rule before running these: if more
than one clean set was flagged, the cut-offs weren't fit for small sets.

| Photos | Background test | Swap test | Drops |
|---|---|---|---|
${KINDS.map(kind => {
  const rs = SMALL.map(s => all[s + kind]), tally = (f: (r: Report) => string) => ['flag', 'no-flag', 'cant-tell'].map(v => `${rs.filter(r => f(r) === v).length} ${v}`).join(', ')
  return `| ${{ crops: 'Ordinary', cheat: 'Planted cheat', clean: 'Planted clean' }[kind]} | ${tally(r => r.background.state)} | ${tally(r => r.swap.state)} | ${rs.map(r => pc(r.swap.drop?.value)).join(', ')} |`
}).join('\n')}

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

\`npm run checks\` takes about half an hour and also needs:

- [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) and [PlantDoc](https://huggingface.co/datasets/agyaatcoder/PlantDoc), about 3 GB
- a Python environment in \`.venv\` with torch, timm, scikit-learn, scipy, pillow, pyarrow and numpy
- Meta's [DINOv2-small weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) in \`~/.cache/torch/hub/checkpoints/\`
- six photo sets: \`scripts/make_sets.py <PlantVillage> <PlantDoc> sets 0\`, then the same into \`sets/s1\` to \`sets/s5\` with seeds 1 to 5
- nine AIs: \`node scripts/train_ai.ts sets/crops sets/ai/1_crops\`, then the same for \`cheat\` and \`clean\`, and for \`sets/s1\` (as 2) and \`sets/s2\` (as 3)
- the demo: \`scripts/make_demo.py sets/ai/1_crops\`
`)
console.log(readFileSync('CHECKS.md', 'utf8'))
if (rows.some(([, ok], i) => !ok && i !== 3) || SMALL.filter(s => [all[s + 'clean'].background.state, all[s + 'clean'].swap.state].includes('flag')).length > 1) process.exit(1)
