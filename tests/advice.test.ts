import { expect, test } from 'vitest'
import { dropPoints, luck, advice } from '../src/advice.ts'
import type { Report, Score } from '../src/types.ts'

const s = (value: number, half = 0.02, guess = 0.1): Score => ({ value, lo: value - half, hi: value + half, n: 100, guess })
const fine: Omit<Report, 'advice'> = {
  yours: false, groups: ['a', 'b'], trainCount: 100, realCount: 40, own: s(0.9), real: s(0.88),
  background: { state: 'no-flag', score: s(0.12), used: 100, skipped: 0 },
  swap: { state: 'no-flag', same: s(0.85), other: s(0.85), drop: { value: 0, lo: -0.01, hi: 0.01 } },
  curve: [{ added: 0, score: s(0.88) }, { added: 5, score: s(0.89) }], weakest: [], notes: [], device: 'webgpu', seconds: 1,
}

test('without real-world photos, asks for some first', () =>
  expect(advice({ ...fine, real: null, curve: [] })[0]).toBe("Add at least 10 real-world photos per group. Without them, this report can't say how an AI trained on your photos would do outside."))
test('a big fall in the real world is the first thing said', () =>
  expect(advice({ ...fine, own: s(0.954), real: s(0.407) })[0]).toBe("Don't rely on the 95% score. On the real-world photos, the test AI got 41%."))
test('a fall that could be luck is not reported as one', () =>
  expect(advice({ ...fine, own: s(0.9, 0.1), real: s(0.7, 0.15) }).join()).not.toContain("Don't rely"))
test('a telling background leads to retaking photos, even if this test AI ignored it', () =>
  expect(advice({ ...fine, background: { ...fine.background, state: 'flag', score: s(0.303) } })).toEqual(
    ["Photograph every group on the same mix of backgrounds. Right now the background alone gives the right answer 30% of the time."]))
test('real photos that help lead to collecting more', () =>
  expect(advice({ ...fine, curve: [{ added: 0, score: s(0.41) }, { added: 2, score: s(0.5) }, { added: 10, score: s(0.62), gain: { value: 0.21, lo: 0.15, hi: 0.27 } }] })).toEqual(
    ['Collect more real-world photos. Adding 10 per group took a test AI from 41% to 62%.']))
test('no warning is never an all-clear', () =>
  expect(advice(fine)).toEqual(["No warning signs in these photos. That isn't an all-clear: test your own AI on new photos before people rely on it."]))
test('at most three, most important first', () => {
  const all = advice({ ...fine, own: s(0.95), real: s(0.4), background: { ...fine.background, state: 'flag', score: s(0.3) }, curve: [{ added: 0, score: s(0.4) }, { added: 5, score: s(0.6), gain: { value: 0.2, lo: 0.1, hi: 0.3 } }] })
  expect(all.map(a => a.split(' ')[0])).toEqual(["Don't", 'Photograph', 'Collect'])
})

const swap = (state: 'flag' | 'cant-tell') => ({ ...fine.swap, other: s(0.55), state, drop: { value: 0.3, lo: 0.2, hi: 0.4 } })
test('a swap warning is never followed by "no warning signs"', () =>
  expect(advice({ ...fine, swap: swap('flag') })).toEqual(
    ["Photograph every group on the same mix of backgrounds, then train again. The test AI's score fell 30.0 points when only the background changed."]))
test('when a background test could not tell, it says so instead of "no warning signs"', () => {
  const expected = ["We found no warning signs, but there were too few photos to test the backgrounds properly. Add more, then check again."]
  expect(advice({ ...fine, swap: swap('cant-tell') })).toEqual(expected)
  expect(advice({ ...fine, background: { ...fine.background, state: 'cant-tell', score: null } })).toEqual(expected)
})
test('a score no better than guessing is the first thing said', () =>
  expect(advice({ ...fine, own: s(0.5, 0.1, 0.5), real: s(0.5, 0.1, 0.5), curve: [] })).toEqual(
    ["The test AI may only be guessing: it got 50% on your own photos, and guessing gets 50%. Check that each photo is in the right group."]))
test('a big fall that could be luck asks for more real-world photos', () =>
  expect(advice({ ...fine, own: s(0.85, 0.1), real: s(0.6, 0.2) })).toEqual(
    ["Add more real-world photos. The test AI got 60% on them against 85% on your own, but there are too few to be sure."]))
test('a rise that could be luck does not lead to collecting more', () =>
  expect(advice({ ...fine, curve: [{ added: 0, score: s(0.5) }, { added: 5, score: s(0.6), gain: { value: 0.1, lo: -0.05, hi: 0.25 } }] }).join()).not.toContain('Collect'))

test('when a few real photos beat all the training photos, says to spend the time there', () =>
  expect(advice({ ...fine, curve: [{ added: 0, score: s(0.41) }, { added: 10, score: s(0.62), gain: { value: 0.21, lo: 0.15, hi: 0.27 }, only: s(0.6) }] })).toEqual(
    ['Collect real-world photos before anything else. Trained on just 10 per group, a test AI got 60% on new ones. Trained on all 100 training photos, it got 41%.']))
test('someone\'s own AI is called the AI, not the test AI', () => {
  const all = advice({ ...fine, yours: true, real: s(0.4), swap: swap('flag') })
  expect(all[0]).toBe("Don't rely on the 90% score. On the real-world photos, the AI got 40%."); expect(all[1]).toContain("The AI's score fell 30.0 points")
})
test('when real photos beat the training photos, that comes before fixing backgrounds', () =>
  expect(advice({ ...fine, real: s(0.4), swap: swap('flag'), curve: [{ added: 0, score: s(0.41) }, { added: 10, score: s(0.62), gain: { value: 0.21, lo: 0.15, hi: 0.27 }, only: s(0.6) }] }).map(a => a.split(' ')[0])).toEqual(["Don't", 'Collect', 'Photograph']))
test('the fall is the measured one, not the gap between two rounded scores', () => {
  const drop = (value: number) => dropPoints({ swap: { ...fine.swap, same: s(0.9557), other: s(0.8941), drop: { value, lo: 0.03, hi: 0.09 } } })
  expect(drop(0.0617)).toBe('6.2 points'); expect(drop(-0.0002)).toBe('less than 0.1 points')
})
test('says a rise could be luck only when there was one', () => {
  expect(luck({ value: 0.04, lo: -0.01, hi: 0.09 })).toMatch(/could be luck/); expect(luck({ value: 0, lo: 0, hi: 0 })).toMatch(/made no clear difference/)
  expect(luck({ value: 0.1, lo: 0.05, hi: 0.15 })).toBeNull()
})
