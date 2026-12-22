import { expect, test } from 'vitest'
import fx from './lr.json'
import { folds, pairedDrop, predict, rng, score, train } from '../src/math.ts'

const f32 = (rows: number[][]) => rows.map(r => Float32Array.from(r))

test('the same seed gives the same numbers', () => {
  const a = rng(0), b = rng(0), c = rng(1), xs = [a(), a(), a()]
  expect([b(), b(), b()]).toEqual(xs)
  expect([c(), c(), c()]).not.toEqual(xs)
  expect(xs.every(x => x >= 0 && x < 1)).toBe(true)
})
test('folds spread each group evenly', () => {
  const g = Array.from({ length: 60 }, (_, i) => i % 3), f = folds(g, 5, rng(0))
  for (let c = 0; c < 3; c++) for (let k = 0; k < 5; k++)
    expect(g.filter((x, i) => x === c && f[i] === k).length).toBe(4)
})
test('photos in one cluster share a fold', () => {
  const f = folds(Array(20).fill(0), 5, rng(0), Array.from({ length: 20 }, (_, i) => i >> 1))
  for (let i = 0; i < 20; i += 2) expect(f[i]).toBe(f[i + 1])
  expect(new Set(f).size).toBe(5)
})
test('classifier matches scikit-learn on uneven groups', () => {
  const p = predict(train(f32(fx.xTrain), fx.yTrain, 3), f32(fx.xTest))
  expect(p.filter((v, i) => v === fx.sklearn[i]).length / p.length).toBeGreaterThanOrEqual(0.99)
})
test('a column that never changes does not break the classifier', () => {
  const p = predict(train(f32([[0, 5], [1, 5], [10, 5], [11, 5]]), [0, 0, 1, 1], 2), f32([[0, 5], [11, 5]]))
  expect(p).toEqual([0, 1])
})
test('score averages groups, not photos', () => {
  const s = score([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], Array(10).fill(0), 2, rng(0))
  expect(s).toMatchObject({ value: 0.5, guess: 0.5, n: 10 })
})
test('score range is close to the textbook one', () => {
  const truth = Array(400).fill(0).map((_, i) => i % 2)          // 200 per group, 80% right in each
  const s = score(truth, truth.map((t, i) => i % 10 < 2 ? 1 - t : t), 2, rng(0))
  expect(s.value).toBeCloseTo(0.8); expect(s.lo).toBeCloseTo(0.76, 1); expect(s.hi).toBeCloseTo(0.84, 1)
  expect(s.lo).toBeLessThan(0.8); expect(s.hi).toBeGreaterThan(0.8)
})
test('pairedDrop is zero when both are right equally often', () =>
  expect(pairedDrop([0, 1, 0, 1], [1, 1, 0, 0.5], [1, 1, 0, 0.5], 2, rng(0))).toEqual({ value: 0, lo: 0, hi: 0 }))
test('pairedDrop is positive when the second is right less often', () => {
  const truth = Array(100).fill(0).map((_, i) => i % 2)
  const d = pairedDrop(truth, truth.map(() => 1), truth.map((_, i) => i < 20 ? 0 : 1), 2, rng(0))
  expect(d.value).toBeCloseTo(0.2); expect(d.lo).toBeGreaterThan(0.1); expect(d.hi).toBeLessThan(0.3)
})

test('a perfect or a zero score from a few photos still has a range', () => {
  const y = Array.from({ length: 20 }, (_, i) => i % 2)
  const all = score(y, y, 2, rng(0)), none = score(y, y.map(v => 1 - v), 2, rng(0))
  expect(all.hi).toBe(1); expect(all.lo).toBeCloseTo(0.839, 2)
  expect(none.lo).toBe(0); expect(none.hi).toBeCloseTo(0.161, 2)
})
