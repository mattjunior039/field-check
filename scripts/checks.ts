// Runs the five checks on the real page and writes CHECKS.md. Needs DINOv2's weights, and six sets built with
// scripts/make_sets.py: sets/ (seed 0), and sets/s1 to sets/s5 (seeds 1 to 5).
import { execFile } from 'node:child_process'
import { cpSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { promisify } from 'node:util'
import type { Report } from '../src/types.ts'

const run = promisify(execFile), weights = process.argv[2] ?? `${homedir()}/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth`
const out = (set: string) => `out/${set.replaceAll('/', '_')}.json`
const read = async (set: string): Promise<Report> => {
  console.log((await run('node', ['scripts/run_page.ts', 'report', `sets/${set}`, out(set)])).stdout)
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
]
writeFileSync('CHECKS.md', `# Checks

Run with \`npm run checks\` on the real page in Chrome. Photos: PlantVillage and PlantDoc, built by \`scripts/make_sets.py\`.
Checks 1 and 2 use six separately drawn sets, one line each.

| Check | Result | What we got |
|---|---|---|
${rows.map(([what, ok, got]) => `| ${what} | ${ok ? 'Pass' : '**Fail**'} | ${got} |`).join('\n')}

## The ordinary crop photos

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
`)
console.log(readFileSync('CHECKS.md', 'utf8'))
if (rows.some(([, ok], i) => !ok && i !== 3) || SMALL.filter(s => [all[s + 'clean'].background.state, all[s + 'clean'].swap.state].includes('flag')).length > 1) process.exit(1)
