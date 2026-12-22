import { expect, test } from 'vitest'
import { advice } from '../src/advice.ts'
import type { Report, Score } from '../src/types.ts'

const s = (value: number, half = 0.02, guess = 0.1): Score => ({ value, lo: value - half, hi: value + half, n: 100, guess })
const fine: Omit<Report, 'advice'> = {
  groups: ['a', 'b'], trainCount: 100, realCount: 40, own: s(0.9), real: s(0.88),
  background: { state: 'no-flag', score: s(0.12), used: 100, skipped: 0 },
  swap: { state: 'no-flag', same: s(0.85), other: s(0.85), drop: { value: 0, lo: -0.01, hi: 0.01 } },
  curve: [{ added: 0, score: s(0.88) }, { added: 5, score: s(0.89) }], weakest: [], notes: [], device: 'webgpu', seconds: 1,
}

test('without real-world photos, asks for some first', () =>
  expect(advice({ ...fine, real: null, curve: [] })[0]).toBe("Add at least 10 real-world photos per group. Without them, this report can't say how an AI trained on your photos would do outside."))
test('a big fall in the real world is the first thing said', () =>
  expect(advice({ ...fine, own: s(0.954), real: s(0.407) })[0]).toBe("Don't rely on the 95% score. On your real-world photos, the test AI got 41%."))
test('a fall that could be luck is not reported as one', () =>
  expect(advice({ ...fine, own: s(0.9, 0.1), real: s(0.7, 0.15) }).join()).not.toContain("Don't rely"))
test('a telling background leads to retaking photos, even if this test AI ignored it', () =>
  expect(advice({ ...fine, background: { ...fine.background, state: 'flag', score: s(0.303) } })).toEqual(
    ['Retake photos so every group shares the same backgrounds. Right now the background alone gives the right answer 30% of the time.']))
test('real photos that help lead to collecting more', () =>
  expect(advice({ ...fine, curve: [{ added: 0, score: s(0.41) }, { added: 2, score: s(0.5) }, { added: 10, score: s(0.62) }] })).toEqual(
    ['Collect more real-world photos. Adding 10 per group raised the score from 41% to 62%.']))
test('no warning is never an all-clear', () =>
  expect(advice(fine)).toEqual(["No warning signs in these photos. That isn't an all-clear: test your own AI on new photos before people rely on it."]))
test('at most three, most important first', () => {
  const all = advice({ ...fine, own: s(0.95), real: s(0.4), background: { ...fine.background, state: 'flag', score: s(0.3) }, curve: [{ added: 0, score: s(0.4) }, { added: 5, score: s(0.6) }] })
  expect(all.map(a => a.split(' ')[0])).toEqual(["Don't", 'Retake', 'Collect'])
})
