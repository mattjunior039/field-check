import { expect, test } from 'vitest'
import { audit } from '../src/audit.ts'
import { rng } from '../src/math.ts'
import { broken, fake, photo } from './fake.ts'

const r = rng(7)
/** Noise, plus a signal in the 40 bytes that belong to `group` (lab photos) or to `shown` (what the AI is misled by). */
const code = (shown: number | null) => Uint8Array.from({ length: 384 }, (_, i) =>
  r() * 100 + (shown !== null && Math.floor(i / 40) === shown ? 120 : 0))
const make = (tag: string, n: number, k: number, shown: (g: number, i: number) => number | null) =>
  Array.from({ length: n * k }, (_, i) => photo(`${tag}${i}`, i % k, code(shown(i % k, i))))
const run = (train: any[], real: any[], k = 3, device?: 'wasm') =>
  audit(train, real, Array.from({ length: k }, (_, g) => `g${g}`), fake(device), () => {})

test('own score is high and real is low when real photos look like other groups', async () => {
  const rep = await run(make('t', 30, 3, g => g), make('r', 12, 3, (g, i) => i % 6 < 3 ? g : (g + 1) % 3))
  expect(rep.own.value).toBeGreaterThan(0.9); expect(rep.real!.value).toBeLessThan(0.6)
  expect(rep.trainCount).toBe(90); expect(rep.realCount).toBe(36)
})
test('photos that say nothing about their group score near guessing, with and without real ones added', async () => {
  const rep = await run(make('t', 40, 3, () => null), make('r', 40, 3, () => null))
  expect(rep.own.lo).toBeLessThan(1 / 3); expect(rep.own.hi).toBeLessThan(0.55)
  expect(rep.curve.map(c => c.added)).toEqual([0, 2, 5, 10, 20])
  for (const c of rep.curve) { expect(c.score.lo).toBeLessThan(1 / 3 + 0.02); expect(c.score.hi).toBeLessThan(0.55) }
})
test('adding real photos helps when the real world looks different', async () => {
  const rep = await run(make('t', 30, 3, g => g), make('r', 20, 3, g => g + 3))
  expect(rep.curve.at(-1)!.score.value).toBeGreaterThan(rep.curve[0].score.value + 0.2)
})
test('unreadable photo is named and skipped', async () => {
  const rep = await run([...make('t', 25, 2, g => g), broken('IMG_1.heic', 0)], [], 2)
  expect(rep.trainCount).toBe(50); expect(rep.notes.join()).toContain('IMG_1.heic')
})
test('same photo in both folders is dropped from the real-world set', async () => {
  const train = make('t', 25, 2, g => g), real = make('r', 12, 2, g => g)
  const rep = await run(train, [...real, { ...train[0], name: 'copy.jpg' }], 2)
  expect(rep.realCount).toBe(24); expect(rep.notes.join()).toContain('1 photo')
})
test('a repeated training photo counts once', async () => {
  const train = make('t', 25, 2, g => g)
  expect((await run([...train, { ...train[0], name: 'copy.jpg' }], [], 2)).trainCount).toBe(50)
})
test('groups with too few photos are named and left out', async () => {
  const train = [...make('t', 25, 2, g => g), ...make('s', 5, 1, () => 2).map(p => ({ ...p, group: 2 }))]
  const rep = await run(train, [], 3)
  expect(rep.groups).toEqual(['g0', 'g1']); expect(rep.notes.join()).toContain('g2')
  await expect(run(make('t', 10, 3, g => g), [])).rejects.toThrow('at least two groups')
})
test('no real-world photos gives real null and an empty curve', async () => {
  const rep = await run(make('t', 25, 2, g => g), [], 2)
  expect(rep.real).toBeNull(); expect(rep.curve).toEqual([])
})
test('weakest group comes first, with photos it got wrong', async () => {
  const rep = await run(make('t', 30, 3, g => g), make('r', 12, 3, g => g === 1 ? 2 : g))
  expect(rep.weakest[0]).toMatchObject({ group: 'g1', value: 0 })
  expect(rep.weakest[0].examples).toHaveLength(3); expect(rep.weakest[0].examples[0]).toMatch(/^pic:r/)
  expect(rep.weakest).toHaveLength(1)   // groups with no mistakes aren't weak
})
test('the slow mode is mentioned', async () => {
  expect((await run(make('t', 25, 2, g => g), [], 2, 'wasm')).notes.join()).toContain("can't use your graphics card")
})
test('the same photos give the same report', async () => {
  const train = make('t', 25, 2, g => g), real = make('r', 12, 2, () => null)
  const [a, b] = [await run(train, real, 2), await run(train, real, 2)]
  expect({ ...a, seconds: 0 }).toEqual({ ...b, seconds: 0 })
})
