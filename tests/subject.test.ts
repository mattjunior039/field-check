import { expect, test } from 'vitest'
import { rng } from '../src/math.ts'
import { cutSquare, enlarge, findSubject, swapBackground } from '../src/subject.ts'
import type { Pixels } from '../src/types.ts'

/** Tiles pointing one of two ways, `angle` apart in cosine distance, with a little noise. */
function tiles(isSubject: (row: number, col: number) => boolean, distance = 1) {
  const r = rng(3), out = new Float32Array(256 * 384), cos = 1 - distance, sin = Math.sqrt(1 - cos * cos)
  for (let t = 0; t < 256; t++) {
    for (let j = 0; j < 384; j++) out[t * 384 + j] = (r() - 0.5) * 0.01
    if (isSubject(t >> 4, t & 15)) { out[t * 384] += cos; out[t * 384 + 1] += sin } else out[t * 384] += 1
  }
  return out
}
const block = (row: number, col: number) => row >= 5 && row < 11 && col >= 5 && col < 11

test('finds a centred subject', () => {
  const found = findSubject(tiles(block), rng(0))!
  expect(found.subject).toEqual(Array.from({ length: 256 }, (_, t) => block(t >> 4, t & 15)))
})
test('the background square stays a full tile away from the subject', () => {
  const r = rng(1), seen = new Set<string>()
  for (let i = 0; i < 40; i++) {
    const [row, col] = findSubject(tiles(block), r)!.square
    seen.add(`${row},${col}`)
    expect(row >= 0 && col >= 0 && row <= 13 && col <= 13).toBe(true)
    expect(row + 2 < 4 || row > 11 || col + 2 < 4 || col > 11).toBe(true)
  }
  expect(seen.size).toBeGreaterThan(5)
})
test('returns null when both halves look alike', () => expect(findSubject(tiles(block, 0.3), rng(0))).toBeNull())
test('returns null when every tile is the same', () => expect(findSubject(new Float32Array(256 * 384).fill(1), rng(0))).toBeNull())
test('returns null when no square is free', () =>
  expect(findSubject(tiles((r, c) => r >= 2 && r < 14 && c >= 2 && c < 14), rng(0))).toBeNull())

/** Every pixel holds its own row and column. */
const grid = () => { const p: Pixels = new Uint8ClampedArray(224 * 224 * 4); for (let i = 0; i < 224 * 224; i++) p.set([i / 224 | 0, i % 224, 7, 255], i * 4); return p }
const at = (p: Pixels, row: number, col: number, width = 224) => [...p.subarray((row * width + col) * 4, (row * width + col) * 4 + 3)]

test('cuts the right 42x42 pixels', () => {
  const s = cutSquare(grid(), [2, 5])
  expect(s.length).toBe(42 * 42 * 4); expect(at(s, 0, 0, 42)).toEqual([28, 70, 7]); expect(at(s, 41, 41, 42)).toEqual([69, 111, 7])
})
test('enlarging fills a whole photo and keeps the corners', () => {
  const b = enlarge(cutSquare(grid(), [2, 5]))
  expect(b.length).toBe(224 * 224 * 4); expect(at(b, 0, 0)).toEqual([28, 70, 7]); expect(at(b, 223, 223)).toEqual([69, 111, 7]); expect(at(b, 112, 112)[0]).toBeCloseTo(49, -1)
})
test('swap keeps every subject pixel, replaces every other, and mirrors at the seams', () => {
  const subject = Array.from({ length: 256 }, (_, t) => block(t >> 4, t & 15)), photo: Pixels = new Uint8ClampedArray(224 * 224 * 4).fill(200)
  const out = swapBackground(photo, subject, cutSquare(grid(), [2, 5]))
  for (let row = 0; row < 224; row += 3) for (let col = 0; col < 224; col += 3)
    expect(at(out, row, col)[2]).toBe(block(row / 14 | 0, col / 14 | 0) ? 200 : 7)
  expect(at(out, 0, 41)).toEqual(at(out, 0, 42)); expect(at(out, 0, 0)).toEqual(at(out, 0, 84)); expect(photo[0]).toBe(200)
})
test('returns null when the odd part of the photo is off to one side, as when a leaf fills the frame', () =>
  expect(findSubject(tiles((r, c) => r < 6 && c < 4), rng(0))).toBeNull())
test('still finds a subject that fills just over half of the middle', () =>
  expect(findSubject(tiles((r, c) => r >= 4 && r < 12 && c >= 4 && c < 9), rng(0))).not.toBeNull())
