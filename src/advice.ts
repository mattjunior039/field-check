import type { Report } from './types.ts'

export const percent = (n: number) => `${Math.round(n * 100)}%`

/** What to do next: one to three sentences, most important first. */
export function advice(r: Omit<Report, 'advice'>): string[] {
  const out: string[] = [], first = r.curve[0], last = r.curve.at(-1)
  if (!r.real) out.push("Add at least 10 real-world photos per group. Without them, this report can't say how an AI trained on your photos would do outside.")
  else if (r.own.value - r.real.value >= 0.15 && r.real.hi < r.own.lo)
    out.push(`Don't rely on the ${percent(r.own.value)} score. On your real-world photos, the test AI got ${percent(r.real.value)}.`)
  if (r.background.state === 'flag')
    out.push(`Retake photos so every group shares the same backgrounds. Right now the background alone gives the right answer ${percent(r.background.score!.value)} of the time.`)
  if (first && last && last.score.value - first.score.value >= 0.05)
    out.push(`Collect more real-world photos. Adding ${last.added} per group raised the score from ${percent(first.score.value)} to ${percent(last.score.value)}.`)
  return out.length ? out : ["No warning signs in these photos. That isn't an all-clear: test your own AI on new photos before people rely on it."]
}
