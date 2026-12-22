import { afterEach, expect, test, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { loadTeachableMachine } from '../src/tm.ts'
import type { Pixels } from '../src/types.ts'

const NAMES = ['model.json', 'metadata.json', 'weights.bin']
const sample = (change: Record<string, string> = {}, names = NAMES) => names.map(n => new File([change[n] ?? readFileSync(`public/demo/ai/${n}`)], n))
const grey = (v: number) => new Uint8ClampedArray(224 * 224 * 4).fill(v) as Pixels

test('opens a Teachable Machine AI and answers with one of its classes, the same way each time', async () => {
  const ai = await loadTeachableMachine(sample())
  const said = await ai.answer([grey(0), grey(255), grey(0)])
  expect(ai.labels).toHaveLength(27); expect(said).toHaveLength(3); expect(said[2].best).toBe(said[0].best); expect(said[2].sure).toBeCloseTo(said[0].sure, 4)
  for (const { best, sure } of said) { expect(ai.labels[best]).toBeTruthy(); expect(sure).toBeGreaterThan(1 / 27); expect(sure).toBeLessThanOrEqual(1.0001) }
})
test('says which file is missing', () => expect(loadTeachableMachine(sample({}, ['model.json', 'metadata.json']))).rejects.toThrow('weights.bin is missing'))
test('says when a file is not what Teachable Machine makes', async () => {
  await expect(loadTeachableMachine(sample({ 'metadata.json': 'oops' }))).rejects.toThrow("Couldn't read metadata.json")
  await expect(loadTeachableMachine(sample({ 'model.json': '{}' }))).rejects.toThrow('not a Teachable Machine image model')
  await expect(loadTeachableMachine(sample({ 'weights.bin': 'short' }))).rejects.toThrow("Couldn't open that AI")
})
test('turns down the small grey kind, which needs different photos', () =>
  expect(loadTeachableMachine(sample({ 'metadata.json': '{"labels":["a","b"],"imageSize":96,"grayscale":true}' }))).rejects.toThrow('standard image models'))
test('only fetches from Teachable Machine', async () => {
  for (const link of ['https://example.com/models/abc', 'https://teachablemachine.withgoogle.com.evil.test/models/abc', 'http://teachablemachine.withgoogle.com/models/abc'])
    await expect(loadTeachableMachine(link)).rejects.toThrow('not a Teachable Machine model')
})

afterEach(() => vi.unstubAllGlobals())
test('finds the weights by the name the model gives, which differs between a download and a link', async () => {
  const model = readFileSync('public/demo/ai/model.json', 'utf8').replace(/"[^"]*weights\.bin"/, '"./model.weights.bin"')
  expect((await loadTeachableMachine(sample({ 'model.json': model }))).labels).toHaveLength(27)
  const asked: string[] = []
  vi.stubGlobal('fetch', async (url: string) => {
    const name = url.split('/').pop()!; asked.push(url)
    return name === 'weights.bin' ? new Response('', { status: 404 }) : new Response(name === 'model.json' ? model : readFileSync(`public/demo/ai/${name.replace('model.w', 'w')}`))
  })
  expect((await loadTeachableMachine('https://teachablemachine.withgoogle.com/models/abc-_1/')).labels).toHaveLength(27)
  expect(asked.at(-1)).toBe('https://teachablemachine.withgoogle.com/models/abc-_1/model.weights.bin')
})
