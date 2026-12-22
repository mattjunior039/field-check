import type { Score } from './types.ts'

export type Rand = () => number
export type Model = { k: number; mean: Float64Array; std: Float64Array; weights: Float64Array }

/** Seeded random numbers in [0, 1), so the same photos always give the same report (mulberry32). */
export function rng(seed: number): Rand {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), a | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function shuffle<T>(items: T[], rand: Rand): T[] {
  const out = [...items]
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1))
    ;[out[i], out[j]] = [out[j], out[i]]
  }
  return out
}

/** Split photos into k parts, each with a fair share of every group. Photos sharing a cluster stay together. */
export function folds(groups: number[], k: number, rand: Rand, cluster = groups.map((_, i) => i)): number[] {
  const out = Array<number>(groups.length).fill(0), total = Array<number>(k).fill(0)
  for (const g of new Set(groups)) {
    const members = new Map<number, number[]>()
    groups.forEach((x, i) => { if (x === g) members.set(cluster[i], [...members.get(cluster[i]) ?? [], i]) })
    const here = Array<number>(k).fill(0)
    for (const photos of shuffle([...members.values()], rand)) {
      let best = 0
      for (let f = 1; f < k; f++) if (here[f] < here[best] || (here[f] === here[best] && total[f] < total[best])) best = f
      for (const i of photos) out[i] = best
      here[best] += photos.length; total[best] += photos.length
    }
  }
  return out
}

/** Standardised columns plus a constant 1 at the end of each row. */
function design(x: Float32Array[], mean: Float64Array, std: Float64Array): Float64Array {
  const d = mean.length, out = new Float64Array(x.length * (d + 1))
  x.forEach((row, i) => {
    const o = i * (d + 1)
    for (let j = 0; j < d; j++) out[o + j] = (row[j] - mean[j]) / std[j]
    out[o + d] = 1
  })
  return out
}

/** Multinomial logistic regression, the same as scikit-learn's with alpha = 20 (C = 0.05) on standardised columns. */
export function train(x: Float32Array[], y: number[], k: number): Model {
  const n = x.length, d = x[0].length, w = d + 1, penalty = 20 / n
  const mean = new Float64Array(d), std = new Float64Array(d)
  for (const row of x) for (let j = 0; j < d; j++) mean[j] += row[j] / n
  for (const row of x) for (let j = 0; j < d; j++) std[j] += (row[j] - mean[j]) ** 2 / n
  for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j]) || 1
  const a = design(x, mean, std)

  // Largest stretch of the data sets the step size (power iteration).
  let v = new Float64Array(w).fill(1), top = 1
  for (let round = 0; round < 20; round++) {
    const next = new Float64Array(w)
    for (let i = 0; i < n; i++) {
      let dot = 0
      for (let j = 0; j < w; j++) dot += a[i * w + j] * v[j]
      for (let j = 0; j < w; j++) next[j] += dot * a[i * w + j] / n
    }
    top = Math.hypot(...next)
    v = next.map(q => q / top)
  }
  const step = 1 / (0.55 * top + penalty)  // 0.5 is the bound; the extra covers an unfinished power iteration

  // Nesterov's accelerated descent, restarted whenever momentum points uphill.
  let now = new Float64Array(k * w), ahead = now.slice(), t = 1
  const grad = new Float64Array(k * w), p = new Float64Array(k)
  for (let round = 0; round < 500; round++) {
    grad.fill(0)
    for (let i = 0; i < n; i++) {
      const o = i * w
      let max = -Infinity, sum = 0
      for (let c = 0; c < k; c++) {
        let z = 0
        for (let j = 0, q = c * w; j < w; j++) z += ahead[q + j] * a[o + j]
        p[c] = z; if (z > max) max = z
      }
      for (let c = 0; c < k; c++) sum += p[c] = Math.exp(p[c] - max)
      for (let c = 0; c < k; c++) {
        const e = (p[c] / sum - (y[i] === c ? 1 : 0)) / n
        for (let j = 0, q = c * w; j < w; j++) grad[q + j] += e * a[o + j]
      }
    }
    let worst = 0, uphill = 0
    const next = new Float64Array(k * w)
    for (let q = 0; q < grad.length; q++) {
      if (q % w !== d) grad[q] += penalty * ahead[q]
      worst = Math.max(worst, Math.abs(grad[q]))
      next[q] = ahead[q] - step * grad[q]
      uphill += grad[q] * (next[q] - now[q])
    }
    if (uphill > 0) t = 1
    const t2 = (1 + Math.sqrt(1 + 4 * t * t)) / 2
    for (let q = 0; q < next.length; q++) ahead[q] = next[q] + (t - 1) / t2 * (next[q] - now[q])
    now = next; t = t2
    if (worst < 1e-4) break
  }
  return { k, mean, std, weights: now }
}

export function predict(m: Model, x: Float32Array[]): number[] {
  const w = m.mean.length + 1, a = design(x, m.mean, m.std)
  return x.map((_, i) => {
    let best = 0, top = -Infinity
    for (let c = 0; c < m.k; c++) {
      let z = 0
      for (let j = 0; j < w; j++) z += m.weights[c * w + j] * a[i * w + j]
      if (z > top) { top = z; best = c }
    }
    return best
  })
}

/** Average over groups of each group's mean, with a 95% range from 1,000 resamples within each group. */
function average(truth: number[], values: number[], k: number, rand: Rand): { value: number; lo: number; hi: number } {
  const groups = Array.from({ length: k }, () => [] as number[])
  truth.forEach((g, i) => groups[g].push(values[i]))
  const filled = groups.filter(g => g.length)
  const mean = (pick: (g: number[]) => number) => filled.reduce((s, g) => s + pick(g), 0) / filled.length
  const value = mean(g => g.reduce((s, v) => s + v, 0) / g.length)
  const draws = Array.from({ length: 1000 }, () => mean(g => {
    let s = 0
    for (let i = 0; i < g.length; i++) s += g[Math.floor(rand() * g.length)]
    return s / g.length
  })).sort((a, b) => a - b)
  return { value, lo: draws[25], hi: draws[974] }
}

/** `right` says how often each photo was sorted correctly, from 0 to 1. */
export function scoreOf(truth: number[], right: number[], k: number, rand: Rand): Score {
  return { ...average(truth, right, k, rand), n: truth.length, guess: 1 / k }
}

export function score(truth: number[], pred: number[], k: number, rand: Rand): Score {
  return scoreOf(truth, truth.map((t, i) => +(t === pred[i])), k, rand)
}

/** How far the score falls from answers `a` to answers `b` on the same photos. */
export function pairedDrop(truth: number[], a: number[], b: number[], k: number, rand: Rand) {
  return average(truth, truth.map((t, i) => +(t === a[i]) - +(t === b[i])), k, rand)
}
