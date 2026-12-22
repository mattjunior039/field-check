import type { Report } from './types.ts'

export const percent = (n: number) => `${Math.round(n * 100)}%`

export const points = (n: number) => { const v = Math.abs(Math.round(n * 100)); return v === 0 ? 'less than 1 point' : `${v} point${v === 1 ? '' : 's'}` }

/** The swap test's fall, counted between the two whole numbers shown beside it so that they always agree. */
export const dropPoints = ({ swap }: Pick<Report, 'swap'>) => points((Math.round(swap.same!.value * 100) - Math.round(swap.other!.value * 100)) / 100)

/** What to do next: one to three sentences, most important first. */
export function advice(r: Omit<Report, 'advice'>): string[] {
  const out: string[] = [], last = r.curve.at(-1), { own, real, background, swap } = r, who = r.yours ? 'the AI' : 'the test AI', Who = r.yours ? 'The AI' : 'The test AI'
  if (own.lo <= own.guess)
    out.push(`${Who} may only be guessing: it got ${percent(own.value)} on your own photos, and guessing gets ${percent(own.guess)}. Check that each photo is in the right group.`)
  if (!real) out.push("Add at least 10 real-world photos per group. Without them, this report can't say how an AI trained on your photos would do outside.")
  else if (own.value - real.value >= 0.15) out.push(real.hi < own.lo
    ? `Don't rely on the ${percent(own.value)} score. On the real-world photos, ${who} got ${percent(real.value)}.`
    : `Add more real-world photos. ${Who} got ${percent(real.value)} on them against ${percent(own.value)} on your own, but there are too few to be sure.`)
  const mix = 'Photograph every group on the same mix of backgrounds'
  const backgrounds = swap.state === 'flag' ? `${mix}, then train again. ${Who}'s score fell ${dropPoints(r)} when only the background changed.`
    : background.state === 'flag' ? `${mix}. Right now the background alone gives the right answer ${percent(background.score!.value)} of the time.` : null
  if (last?.gain && last.gain.value >= 0.05 && last.gain.lo > 0) {
    const before = r.curve[0].score.value
    const instead = last.only && last.only.lo > before
    if (backgrounds && !instead) out.push(backgrounds)
    out.push(instead
      ? `Collect real-world photos before anything else. Trained on just ${last.added} per group, a test AI got ${percent(last.only!.value)} on new ones. Trained on all ${r.trainCount.toLocaleString('en')} training photos, it got ${percent(before)}.`
      : `Collect more real-world photos. Adding ${last.added} per group took a test AI from ${percent(before)} to ${percent(last.score.value)}.`)
  }
  if (backgrounds && !out.includes(backgrounds)) out.push(backgrounds)
  if (out.length) return out.slice(0, 3)
  return [background.state === 'no-flag' && swap.state === 'no-flag'
    ? "No warning signs in these photos. That isn't an all-clear: test your own AI on new photos before people rely on it."
    : 'We found no warning signs, but there were too few photos to test the backgrounds properly. Add more, then check again.']
}
