import { expect, test } from 'vitest'
import { audit } from '../src/audit.ts'
import { rng } from '../src/math.ts'
import { broken, fake, MIDDLE, photo, scene } from './fake.ts'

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

// Backgrounds are light and subjects dark, so the two are easy to tell apart. Each photo's colours differ slightly.
const light = (step: number) => [0, 1, 2].map(c => 170 + (c === step ? 60 : 0) + r() * 20) as [number, number, number]
const dark = (step: number) => [0, 1, 2].map(c => 10 + (c === step ? 60 : 0) + r() * 20) as [number, number, number]
const scenes = (n: number, background: (g: number) => number, subject: boolean | ((i: number) => boolean) = true) =>
  Array.from({ length: n * 3 }, (_, i) => scene(`s${i}`, i % 3, light(background(i % 3)), subject === true || (subject && subject(i)) ? dark(i % 3) : null))
const any = () => Math.floor(r() * 3)
const look = (photos: any[], from = 0) => audit(photos, [], ['g0', 'g1', 'g2'], fake('webgpu', from), () => {})

test('an AI that reads a telling background is flagged by both tests', async () => {
  const rep = await look(scenes(30, g => g))
  expect(rep.background).toMatchObject({ state: 'flag', used: 90, skipped: 0 })
  expect(rep.background.score!.guess).toBeCloseTo(1 / 3)
  expect(rep.swap.state).toBe('flag'); expect(rep.swap.drop!.value).toBeGreaterThan(0.5)
  expect(rep.swap.same!.value).toBeGreaterThan(0.9); expect(rep.swap.other!.value).toBeLessThan(0.3)
})
test('an AI that looks at the subject is not flagged for a telling background it ignores', async () => {
  const rep = await look(scenes(30, g => g), MIDDLE)
  expect(rep.background.state).toBe('flag'); expect(rep.swap.state).toBe('no-flag')
  expect(rep.swap.drop!.value).toBeCloseTo(0)
})
test('mixed backgrounds are not flagged', async () => {
  const rep = await look(scenes(100, any), MIDDLE)
  expect(rep.background.state).toBe('no-flag'); expect(rep.swap.state).toBe('no-flag')
})
test('photos without a clear subject are skipped and counted', async () => {
  const rep = await look(scenes(40, g => g, i => i < 90), MIDDLE)
  expect(rep.background).toMatchObject({ used: 90, skipped: 30 })
})
test('fewer than 50 usable photos means we cannot tell', async () => {
  const rep = await look(scenes(30, g => g, i => i < 45))
  expect(rep.background).toMatchObject({ state: 'cant-tell', score: null }); expect(rep.swap).toEqual({ state: 'cant-tell', same: null, other: null, drop: null })
})
test('usable photos in only one group means we cannot tell', async () => {
  const rep = await look(scenes(60, g => g, i => i % 3 === 0))
  expect(rep.background.state).toBe('cant-tell')
})
test('backgrounds that say nothing score near guessing, so no photo is judged by a classifier that saw it', async () => {
  const s = (await look(scenes(40, any))).background.score!
  expect(s.lo).toBeLessThan(1 / 3); expect(s.hi).toBeLessThan(0.55)
})

test('each photo is tried on several backgrounds, so one lucky draw cannot decide', async () => {
  const ai = fake('webgpu', MIDDLE), seen: number[] = []
  const spy = { ...ai, embed: (p: any[]) => { seen.push(...p.map(q => q[MIDDLE])); return ai.embed(p) } }
  await audit(scenes(30, g => g), [], ['g0', 'g1', 'g2'], spy, () => {})
  const pasted = seen.filter(v => v < 100).length - 90   // photos still showing a dark subject, minus the first reading
  expect(pasted / 90 / 2).toBeGreaterThanOrEqual(4)
})

test('shows one photo that the swap fooled', async () => {
  const { example } = (await look(scenes(30, g => g))).swap
  expect(example).toMatchObject({ fooled: true }); expect(example!.from).not.toBe(example!.group)
  expect(example!.pictures[0]).toMatch(/^pic:s/); expect(example!.pictures[1]).not.toBe(example!.pictures[2])
})
test('shows an ordinary photo when the swap fooled none', async () =>
  expect((await look(scenes(30, g => g), MIDDLE)).swap.example).toMatchObject({ fooled: false }))

test('when every photo is unreadable, the error names them and says what to do', async () => {
  const photos = Array.from({ length: 60 }, (_, i) => broken(`p${i}.HEIC`, i % 2))
  await expect(audit(photos, [], ['a', 'b'], fake(), () => {})).rejects.toThrow(/at least two groups.*Couldn't open 60 photos: p0.HEIC.*JPEG/)
})
test('a range too wide to rule a background out is "can\'t tell", not "no warning"', async () => {
  // Two groups; the background matches the group in a little over half the photos.
  const photos = Array.from({ length: 56 }, (_, i) => scene(`w${i}`, i % 2, light(i % 28 < 17 ? i % 2 : 1 - i % 2), dark(i % 2)))
  const { background } = await audit(photos, [], ['g0', 'g1'], fake('webgpu', MIDDLE), () => {})
  expect(background.score!.hi).toBeGreaterThan(0.6); expect(background.score!.lo).toBeLessThan(0.55)
  expect(background.state).toBe('cant-tell')
})
test('the last step of adding real photos says how sure the rise is', async () => {
  const rep = await run(make('t', 25, 2, g => g), make('r', 20, 2, g => g + 2), 2)
  expect(rep.curve[0].gain).toBeUndefined(); expect(rep.curve.at(-1)!.gain!.lo).toBeGreaterThan(0)
})

// Someone's own AI: it looks at the background only (byte 0 is background in every scene) or at the subject only.
const theirs = (photos: any[], at: number, classes = 3) => {
  const ask = async (p: any[]) => p.map(q => { const c = [q[at], q[at + 1], q[at + 2]]; return c.indexOf(Math.max(...c)) })
  return (async () => ({ ask, classes, answers: new Map(await Promise.all(photos.map(async p => [p, (await ask([await p.pixels()]))[0]] as const))) }))()
}
test('your own AI is scored on its own answers, and flagged when it follows the background', async () => {
  const lab = scenes(30, g => g), field = scenes(12, g => (g + 1) % 3)
  const rep = await audit(lab, field, ['g0', 'g1', 'g2'], fake('webgpu', MIDDLE), () => {}, () => {}, await theirs([...lab, ...field], 0, 5))
  expect(rep.yours).toBe(true); expect(rep.own).toMatchObject({ value: 1, guess: 0.2 }); expect(rep.real).toMatchObject({ value: 0, guess: 0.2 })
  expect(rep.swap.state).toBe('flag'); expect(rep.swap.drop!.value).toBeGreaterThan(0.9)
  expect(rep.curve[0].score.value).toBeGreaterThan(0.9)   // the test AI, which looks at the subject, still answers "would real photos help?"
})
test('your own AI is not flagged when it looks at the subject', async () => {
  const lab = scenes(30, g => g)
  const rep = await audit(lab, [], ['g0', 'g1', 'g2'], fake('webgpu'), () => {}, () => {}, await theirs(lab, MIDDLE))
  expect(rep.swap.state).not.toBe('flag'); expect(rep.swap.drop!.value).toBeCloseTo(0)
})
test('each step also says how well the real photos do on their own', async () => {
  const rep = await run(make('t', 25, 2, g => g), make('r', 20, 2, g => g + 2), 2)
  expect(rep.yours).toBe(false); expect(rep.curve[0].only).toBeUndefined(); expect(rep.curve.at(-1)!.only!.value).toBeGreaterThan(0.8)
})
