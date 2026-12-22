import type { Report } from './types.ts'

export const percent = (n: number) => `${Math.round(n * 100)}%`

export const points = (n: number) => { const v = Math.abs(Math.round(n * 100)); return v === 0 ? 'less than 1 point' : `${v} point${v === 1 ? '' : 's'}` }

/** What to do next: one to three sentences, most important first. */
export function advice(r: Omit<Report, 'advice'>): string[] {
  const out: string[] = [], last = r.curve.at(-1), { own, real, background, swap } = r
  if (own.lo <= own.guess)
    out.push(`The test AI may only be guessing: it got ${percent(own.value)} on your own photos, and guessing gets ${percent(own.guess)}. Check that each photo is in the right group.`)
  if (!real) out.push("Add at least 10 real-world photos per group. Without them, this report can't say how an AI trained on your photos would do outside.")
  else if (own.value - real.value >= 0.15) out.push(real.hi < own.lo
    ? `Don't rely on the ${percent(own.value)} score. On the real-world photos, the test AI got ${percent(real.value)}.`
    : `Add more real-world photos. The test AI got ${percent(real.value)} on them against ${percent(own.value)} on your own, but there are too few to be sure.`)
  if (background.state === 'flag')
    out.push(`Retake photos so every group shares the same backgrounds. Right now the background alone gives the right answer ${percent(background.score!.value)} of the time.`)
  else if (swap.state === 'flag') out.push(`Use more varied backgrounds. The test AI's score fell ${points(swap.drop!.value)} when we swapped them.`)
  if (last?.gain && last.gain.value >= 0.05 && last.gain.lo > 0)
    out.push(`Collect more real-world photos. Adding ${last.added} per group raised the score from ${percent(r.curve[0].score.value)} to ${percent(last.score.value)}.`)
  if (out.length) return out.slice(0, 3)
  return [background.state === 'no-flag' && swap.state === 'no-flag'
    ? "No warning signs in these photos. That isn't an all-clear: test your own AI on new photos before people rely on it."
    : 'We found no warning signs, but there were too few photos to test the backgrounds properly. Add more, then check again.']
}
