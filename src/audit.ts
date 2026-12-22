import { count, FolderError, list } from './files.ts'
import { folds, predict, rng, score, scoreOf, shuffle, train as fit, type Rand } from './math.ts'
import type { Embedder, Photo, Report } from './types.ts'

const MIN_TRAIN = 20, MIN_REAL = 10, FOLDS = 5, REPEATS = 5, STEPS = [2, 5, 10, 20], BATCH = 32
type Read = { photo: Photo; group: number; whole: Float32Array }
type Progress = (fraction: number, doing: string) => void

/** Trains a test AI on the photos and measures it. `real` may be empty. */
export async function audit(train: Photo[], real: Photo[], names: string[], ai: Embedder, onProgress: Progress,
  onFolds: (f: { name: string; fold: number }[]) => void = () => {}): Promise<Report> {
  const began = performance.now(), rand = rng(0), notes: string[] = []
  if (ai.device === 'wasm') notes.push("This browser can't use your graphics card, so this will be slower.")

  // 1. Read every photo once, skipping broken and repeated ones.
  const seen = new Set<string>(), broken: string[] = [], total = train.length + real.length
  let done = 0
  const readAll = async (photos: Photo[], onRepeat: () => void) => {
    const out: Read[] = []
    for (let i = 0; i < photos.length; i += BATCH) {
      const batch: Photo[] = [], pixels = []
      for (const photo of photos.slice(i, i + BATCH)) {
        const p = await photo.pixels().catch(() => null)
        if (!p) { broken.push(photo.name); continue }
        const print = new Uint8Array(await crypto.subtle.digest('SHA-256', p as Uint8ClampedArray<ArrayBuffer>)).join()
        if (seen.has(print)) { onRepeat(); continue }
        seen.add(print); batch.push(photo); pixels.push(p)
      }
      const made = await ai.embed(pixels)
      batch.forEach((photo, n) => out.push({ photo, group: photo.group, whole: made[n].whole }))
      done += Math.min(BATCH, photos.length - i)
      onProgress(0.6 * done / total, 'Reading photos')
    }
    return out
  }
  let repeats = 0, inBoth = 0
  let lab = await readAll(train, () => repeats++), field = await readAll(real, () => inBoth++)
  if (broken.length) notes.push(`Couldn't open ${count(broken.length)}: ${list(broken)}. Try saving them as JPEG or PNG.`)
  if (repeats) notes.push(`Left out ${count(repeats)} that appeared more than once in the training folder.`)
  if (inBoth) notes.push(`Left out ${count(inBoth)} from the real-world folder because we had already seen the same photo.`)

  // 2. Keep only groups with enough photos.
  const has = (set: Read[], g: number) => set.filter(p => p.group === g).length
  const keep = names.map((_, g) => g).filter(g => has(lab, g) >= MIN_TRAIN && (!real.length || has(field, g) >= MIN_REAL))
  const dropped = names.filter((_, g) => !keep.includes(g))
  const need = `${MIN_TRAIN} training photos${real.length ? ` and ${MIN_REAL} real-world photos` : ''}`
  if (keep.length < 2) throw new FolderError(`We need at least two groups with ${need} each.`)
  if (dropped.length) notes.push(`Left out ${count(dropped.length, 'group')} without ${need}: ${list(dropped)}.`)
  const only = (set: Read[]) => set.filter(p => keep.includes(p.group)).map(p => ({ ...p, group: keep.indexOf(p.group) }))
  lab = only(lab); field = only(field)
  const groups = keep.map(g => names[g]), k = groups.length
  const x = (set: Read[]) => set.map(p => p.whole), y = (set: Read[]) => set.map(p => p.group)

  // 3. Own photos: every photo is judged by a classifier that never saw it.
  onProgress(0.62, 'Testing on your own photos')
  const part = folds(y(lab), FOLDS, rand), ownAnswers = Array<number>(lab.length)
  onFolds(lab.map((p, i) => ({ name: p.photo.name, fold: part[i] })))
  for (let f = 0; f < FOLDS; f++) {
    const model = fit(x(lab.filter((_, i) => part[i] !== f)), y(lab.filter((_, i) => part[i] !== f)), k)
    const held = lab.flatMap((_, i) => part[i] === f ? [i] : [])
    predict(model, held.map(i => lab[i].whole)).forEach((a, n) => { ownAnswers[held[n]] = a })
    onProgress(0.62 + 0.1 * (f + 1) / FOLDS, 'Testing on your own photos')
  }
  const own = score(y(lab), ownAnswers, k, rand)

  // 4. Real-world photos, then again after adding a few of them to the training photos.
  let realScore = null, realAnswers: number[] = [], curve: Report['curve'] = []
  if (field.length) {
    const model = fit(x(lab), y(lab), k)
    realAnswers = predict(model, x(field))
    realScore = score(y(field), realAnswers, k, rand)
    curve = addReal(lab, field, realAnswers, k, rand, f => onProgress(0.75 + 0.25 * f, 'Testing with real photos added'))
  }

  const [judged, answers] = field.length ? [field, realAnswers] : [lab, ownAnswers]
  return {
    groups, trainCount: lab.length, realCount: field.length, own, real: realScore,
    background: { state: 'cant-tell', score: null, used: 0, skipped: lab.length },
    swap: { state: 'cant-tell', same: null, other: null, drop: null },
    curve, weakest: await weakest(judged, answers, groups), advice: [], notes, device: ai.device,
    seconds: (performance.now() - began) / 1000,
  }
}

function addReal(lab: Read[], field: Read[], before: number[], k: number, rand: Rand, onProgress: (f: number) => void): Report['curve'] {
  const byGroup = Array.from({ length: k }, (_, g) => field.flatMap((p, i) => p.group === g ? [i] : []))
  const half = Math.floor(Math.min(...byGroup.map(g => g.length)) / 2)
  const steps = [0, ...STEPS.filter(s => s <= half)], pool = steps.at(-1)!
  const right = steps.map(() => field.map(() => ({ sum: 0, times: 0 })))
  for (let r = 0; r < REPEATS; r++) {
    const order = byGroup.map(g => shuffle(g, rand)), test = order.flatMap(g => g.slice(pool))
    steps.forEach((added, s) => {
      const extra = order.flatMap(g => g.slice(0, added)).map(i => field[i]), set = [...lab, ...extra]
      const answers = added ? predict(fit(set.map(p => p.whole), set.map(p => p.group), k), test.map(i => field[i].whole)) : test.map(i => before[i])
      test.forEach((i, n) => { right[s][i].sum += +(answers[n] === field[i].group); right[s][i].times++ })
      onProgress((r * steps.length + s + 1) / (REPEATS * steps.length))
    })
  }
  return steps.map((added, s) => {
    const used = field.flatMap((_, i) => right[s][i].times ? [i] : [])
    return { added, score: scoreOf(used.map(i => field[i].group), used.map(i => right[s][i].sum / right[s][i].times), k, rand) }
  })
}

async function weakest(photos: Read[], answers: number[], groups: string[]): Promise<Report['weakest']> {
  const all = groups.map((group, g) => {
    const mine = photos.flatMap((p, i) => p.group === g ? [i] : []), wrong = mine.filter(i => answers[i] !== g)
    return { group, value: 1 - wrong.length / mine.length, wrong }
  }).filter(g => g.wrong.length).sort((a, b) => a.value - b.value).slice(0, 3)
  return Promise.all(all.map(async ({ group, value, wrong }) =>
    ({ group, value, examples: await Promise.all(wrong.slice(0, 3).map(i => photos[i].photo.picture())) })))
}
