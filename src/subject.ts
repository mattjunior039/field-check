import type { Rand } from './math.ts'
import type { Pixels } from './types.ts'

const GRID = 16, DIM = 384, TILE = 14, SIZE = GRID * TILE, BLOCK = 3, SQUARE = BLOCK * TILE
/** Closest the two halves of a photo may look before we say it has no clear background. Set on PlantVillage, Dec 21. */
const MIN_DISTANCE = 0.6
/** Least of the photo's middle (8x8 tiles) the subject must fill. Without this, a leaf that fills the frame is taken for background. */
const MIN_MIDDLE = 0.5

export type Found = { subject: boolean[]; square: [row: number, col: number] }

/** Splits a photo's 256 tiles into subject and background, and picks a 3x3 block of background well clear of the subject. */
export function findSubject(tiles: Float32Array, rand: Rand): Found | null {
  const n = GRID * GRID, x = new Float64Array(tiles)
  for (let t = 0; t < n; t++) {
    let len = 0
    for (let j = 0; j < DIM; j++) len += x[t * DIM + j] ** 2
    len = Math.sqrt(len) || 1
    for (let j = 0; j < DIM; j++) x[t * DIM + j] /= len
  }
  const to = (t: number, c: Float64Array) => { let s = 0; for (let j = 0; j < DIM; j++) s += (x[t * DIM + j] - c[j]) ** 2; return s }
  const row = (t: number) => x.slice(t * DIM, (t + 1) * DIM)

  let best = { spread: Infinity, side: [] as number[], centres: [] as Float64Array[] }
  for (let start = 0; start < 2; start++) {
    const first = row(Math.floor(rand() * n))
    let far = 0
    for (let t = 1; t < n; t++) if (to(t, first) > to(far, first)) far = t
    let centres = [first, row(far)], side: number[] = [], spread = Infinity
    for (let round = 0; round < 30; round++) {
      const sums = [new Float64Array(DIM), new Float64Array(DIM)], sizes = [0, 0]
      let now = 0
      side = Array.from({ length: n }, (_, t) => {
        const a = to(t, centres[0]), b = to(t, centres[1]), s = a <= b ? 0 : 1
        now += Math.min(a, b); sizes[s]++
        for (let j = 0; j < DIM; j++) sums[s][j] += x[t * DIM + j]
        return s
      })
      if (!sizes[0] || !sizes[1]) return null
      centres = sums.map((s, i) => s.map(v => v / sizes[i]))
      if (spread - now < 1e-9) break
      spread = now
    }
    if (spread < best.spread) best = { spread, side, centres }
  }

  const [a, b] = best.centres, dot = (p: Float64Array, q: Float64Array) => p.reduce((s, v, j) => s + v * q[j], 0)
  if (1 - dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b)) < MIN_DISTANCE) return null
  const border = best.side.filter((_, t) => t < GRID || t >= n - GRID || t % GRID === 0 || t % GRID === GRID - 1)
  const background = border.filter(s => s).length > border.length / 2 ? 1 : 0
  const subject = best.side.map(s => s !== background)

  const middle = subject.filter((_, t) => (t >> 4) >= 4 && (t >> 4) < 12 && (t & 15) >= 4 && (t & 15) < 12)
  if (middle.filter(s => s).length < MIN_MIDDLE * middle.length) return null

  const free: [number, number][] = []
  for (let r = 0; r <= GRID - BLOCK; r++) for (let c = 0; c <= GRID - BLOCK; c++) {
    let clear = true
    for (let i = Math.max(0, r - 1); i <= Math.min(GRID - 1, r + BLOCK); i++)
      for (let j = Math.max(0, c - 1); j <= Math.min(GRID - 1, c + BLOCK); j++) if (subject[i * GRID + j]) clear = false
    if (clear) free.push([r, c])
  }
  return free.length ? { subject, square: free[Math.floor(rand() * free.length)] } : null
}

/** The 42x42 pixels of a background square. */
export function cutSquare(photo: Pixels, [row, col]: [number, number]): Pixels {
  const out: Pixels = new Uint8ClampedArray(SQUARE * SQUARE * 4)
  for (let r = 0; r < SQUARE; r++) {
    const from = ((row * TILE + r) * SIZE + col * TILE) * 4
    out.set(photo.subarray(from, from + SQUARE * 4), r * SQUARE * 4)
  }
  return out
}

/** Smoothly enlarges a square to a whole photo. */
export function enlarge(square: Pixels): Pixels {
  const out: Pixels = new Uint8ClampedArray(SIZE * SIZE * 4)
  const at = Array.from({ length: SIZE }, (_, i) => {
    const p = Math.min(SQUARE - 1, Math.max(0, (i + 0.5) * SQUARE / SIZE - 0.5)), lo = Math.floor(p)
    return { lo, hi: Math.min(SQUARE - 1, lo + 1), part: p - lo }
  })
  for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) for (let q = 0; q < 4; q++) {
    const y = at[r], z = at[c], v = (i: number, j: number) => square[(i * SQUARE + j) * 4 + q]
    out[(r * SIZE + c) * 4 + q] = (v(y.lo, z.lo) * (1 - z.part) + v(y.lo, z.hi) * z.part) * (1 - y.part)
      + (v(y.hi, z.lo) * (1 - z.part) + v(y.hi, z.hi) * z.part) * y.part
  }
  return out
}

/** Keeps the subject's tiles and fills the rest with another photo's background square, mirrored so the seams match. */
export function swapBackground(photo: Pixels, subject: boolean[], square: Pixels): Pixels {
  const out = photo.slice(), mirror = (i: number) => { const m = i % (2 * SQUARE); return m < SQUARE ? m : 2 * SQUARE - 1 - m }
  for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++) {
    if (subject[Math.floor(r / TILE) * GRID + Math.floor(c / TILE)]) continue
    const from = (mirror(r) * SQUARE + mirror(c)) * 4, to = (r * SIZE + c) * 4
    for (let q = 0; q < 4; q++) out[to + q] = square[from + q]
  }
  return out
}
