import { advice } from './advice.ts'
import { count, FolderError, list, MIN_REAL, MIN_TRAIN } from './files.ts'
import { folds, pairedDrop, predict, rng, score, scoreOf, shuffle, train as fit, type Model, type Rand } from './math.ts'
import { cutSquare, enlarge, findSubject, swapBackground, type Found } from './subject.ts'
import type { Embedder, Photo, Pixels, Report, State, YourAI } from './types.ts'

const FOLDS = 5, REPEATS = 5, STEPS = [2, 5, 10, 20], BATCH = 32
// Background tests: most photos used, fewest photos in all and per group, and the cut-offs for raising a flag.
const MAX_CLEAR = 480, MIN_CLEAR = 50, MIN_CLEAR_GROUP = 8, BACKGROUND_MARGIN = 0.05, BACKGROUND_CLEAR = 0.1, MIN_DROP = 0.02, SWAPS = 5
/** Flagged, cleared only if the whole range is under the cut-off, and otherwise we can't tell. */
const verdict = (flag: boolean, hi: number, cutoff: number): State => flag ? 'flag' : hi < cutoff ? 'no-flag' : 'cant-tell'
type Read = { photo: Photo; group: number; whole: Float32Array; found: Found | null }
type Progress = (fraction: number, doing: string) => void

/** Measures `yours`, or else a test AI trained on the photos. `real` may be empty. */
export async function audit(train: Photo[], real: Photo[], names: string[], ai: Embedder, onProgress: Progress,
  onDetails: (d: { name: string; fold: number; square?: [number, number] }[]) => void = () => {}, yours?: YourAI): Promise<Report> {
  const began = performance.now(), rand = rng(0), notes: string[] = []
  if (ai.device === 'wasm') notes.push("This browser can't use your graphics card, so this took longer than usual.")

  // 1. Read every photo once, skipping broken and repeated ones.
  const seen = new Set<string>(), broken: string[] = [], total = train.length + real.length
  let done = 0
  const readAll = async (photos: Photo[], find: boolean, onRepeat: () => void) => {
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
      batch.forEach((photo, n) => out.push({ photo, group: photo.group, whole: made[n].whole, found: find ? findSubject(made[n].tiles, rand) : null }))
      done += Math.min(BATCH, photos.length - i)
      onProgress(0.4 * done / total, 'Reading photos')
    }
    return out
  }
  let repeats = 0, inBoth = 0
  let lab = await readAll(train, true, () => repeats++), field = await readAll(real, false, () => inBoth++)
  if (broken.length) notes.push(`Couldn't open ${count(broken.length)}: ${list(broken)}. Try saving them as JPEG or PNG.`)
  if (repeats) notes.push(`Left out ${count(repeats)} that appeared more than once in the training folder.`)
  if (inBoth) notes.push(`Left out ${count(inBoth)} from the real-world folder because we had already seen the same photo.`)

  // 2. Keep only groups with enough photos.
  const has = (set: Read[], g: number) => set.filter(p => p.group === g).length
  const keep = names.map((_, g) => g).filter(g => has(lab, g) >= MIN_TRAIN && (!real.length || has(field, g) >= MIN_REAL))
  const dropped = names.filter((_, g) => !keep.includes(g))
  const need = `${MIN_TRAIN} training photos${real.length ? ` and ${MIN_REAL} real-world photos` : ''}`
  if (keep.length < 2) throw new FolderError(`We need at least two groups with ${need} each.${notes.map(n => ` ${n}`).join('')}`)
  if (dropped.length) notes.push(`Left out ${count(dropped.length, 'group')} without ${need}: ${list(dropped)}.`)
  const only = (set: Read[]) => set.filter(p => keep.includes(p.group)).map(p => ({ ...p, group: keep.indexOf(p.group) }))
  lab = only(lab); field = only(field)
  const groups = keep.map(g => names[g]), k = groups.length
  const x = (set: Read[]) => set.map(p => p.whole), y = (set: Read[]) => set.map(p => p.group)

  // Someone's own AI answers for itself. Guessing is one in its number of classes, which can be more than the folders.
  const answersOf = (set: Read[]) => set.map(p => keep.indexOf(yours!.answers.get(p.photo) ?? -1))
  const marked = (set: Read[], answers: number[]) => ({ ...score(y(set), answers, k, rand), ...yours ? { guess: 1 / yours.classes } : {} })

  // 3. Own photos: the test AI judges each photo with a classifier that never saw it.
  onProgress(0.4, 'Testing on your own photos')
  const part = folds(y(lab), FOLDS, rand), ownAnswers = yours ? answersOf(lab) : Array<number>(lab.length), models: Model[] = []
  onDetails(lab.map((p, i) => ({ name: p.photo.name, fold: part[i], square: p.found?.square })))
  if (!yours) for (let f = 0; f < FOLDS; f++) {
    const others = lab.filter((_, i) => part[i] !== f), model = models[f] = fit(x(others), y(others), k)
    const held = lab.flatMap((_, i) => part[i] === f ? [i] : [])
    predict(model, held.map(i => lab[i].whole)).forEach((a, n) => { ownAnswers[held[n]] = a })
    onProgress(0.4 + 0.1 * (f + 1) / FOLDS, 'Testing on your own photos')
  }
  const own = marked(lab, ownAnswers)
  const judge = async (made: Pixels[], from: number[]) => yours
    ? (await yours.ask(made)).map(a => keep.indexOf(a))
    : (await ai.embed(made)).map((e, n) => predict(models[part[from[n]]], [e.whole])[0])

  // 4. Backgrounds.
  const backgrounds = await testBackgrounds(lab, judge, groups, ai, rand, f => onProgress(0.5 + 0.25 * f, 'Testing backgrounds'))

  // 5. Real-world photos, then again after adding a few of them to the training photos.
  let realScore = null, realAnswers: number[] = [], curve: Report['curve'] = []
  if (field.length) {
    const before = predict(fit(x(lab), y(lab), k), x(field))
    realAnswers = yours ? answersOf(field) : before
    realScore = marked(field, realAnswers)
    curve = addReal(lab, field, before, k, rand, f => onProgress(0.75 + 0.25 * f, 'Testing with real photos added'))
  }

  const [judged, answers] = field.length ? [field, realAnswers] : [lab, ownAnswers]
  const report = {
    yours: !!yours, groups, trainCount: lab.length, realCount: field.length, own, real: realScore,
    ...backgrounds,
    curve, weakest: await weakest(judged, answers, groups), notes, device: ai.device,
    seconds: (performance.now() - began) / 1000,
  }
  return { ...report, advice: advice(report) }
}

/** Can the background alone give the answer, and does the test AI change its mind when we swap it? */
async function testBackgrounds(lab: Read[], judge: (made: Pixels[], from: number[]) => Promise<number[]>, groups: string[], ai: Embedder, rand: Rand,
  onProgress: (f: number) => void): Promise<Pick<Report, 'background' | 'swap'>> {
  const k = groups.length, clear = lab.flatMap((p, i) => p.found ? [i] : []), skipped = lab.length - clear.length
  const byGroup = Array.from({ length: k }, (_, g) => shuffle(clear.filter(i => lab[i].group === g), rand)).filter(g => g.length >= MIN_CLEAR_GROUP)
  let cap = Math.max(0, ...byGroup.map(g => g.length))
  while (byGroup.reduce((s, g) => s + Math.min(g.length, cap), 0) > MAX_CLEAR) cap--
  const used = byGroup.flatMap(g => g.slice(0, cap)), kinds = byGroup.length
  if (kinds < 2 || used.length < MIN_CLEAR) return {
    background: { state: 'cant-tell', score: null, used: used.length, skipped },
    swap: { state: 'cant-tell', same: null, other: null, drop: null },
  }

  const kind = byGroup.flatMap((g, n) => g.slice(0, cap).map(() => n)), squares: Pixels[] = []
  for (const i of used) squares.push(cutSquare(await lab[i].photo.pixels(), lab[i].found!.square))
  const x: Float32Array[] = []
  for (let i = 0; i < used.length; i += BATCH) {
    x.push(...(await ai.embed(squares.slice(i, i + BATCH).map(enlarge))).map(e => e.whole))
    onProgress(0.3 * x.length / used.length)
  }
  const fold = folds(kind, FOLDS, rand), guesses = Array<number>(used.length)
  for (let f = 0; f < FOLDS; f++) {
    const inside = used.flatMap((_, i) => fold[i] !== f ? [i] : []), held = used.flatMap((_, i) => fold[i] === f ? [i] : [])
    const model = fit(inside.map(i => x[i]), inside.map(i => kind[i]), kinds)
    predict(model, held.map(i => x[i])).forEach((a, n) => { guesses[held[n]] = a })
  }
  const alone = score(kind, guesses, kinds, rand)
  onProgress(0.4)

  // The same subject on a background from its own group, then from another group. The first shows what the pasting itself
  // costs. Several backgrounds each, because with only one the drop moved by 2 to 3 points from luck alone.
  const pick = (from: number[]) => from[Math.floor(rand() * from.length)]
  const mates = used.map((_, i) => used.flatMap((_, j) => kind[j] === kind[i] && j !== i ? [j] : []))
  const strangers = used.map((_, i) => used.flatMap((_, j) => kind[j] !== kind[i] ? [j] : []))
  const same = used.map(() => 0), other = used.map(() => 0)
  let show: { i: number; made: Pixels[]; donor: number; fooled: boolean } | null = null
  for (let i = 0; i < used.length; i += BATCH) {
    const batch = used.slice(i, i + BATCH), photos = await Promise.all(batch.map(p => lab[p].photo.pixels()))
    for (let turn = 0; turn < SWAPS; turn++) {
      const tried: { made: Pixels[]; donors: number[]; right: boolean[] }[] = []
      for (const [right, from] of [[same, mates], [other, strangers]] as [number[], number[][]][]) {
        const donors = batch.map((_, n) => pick(from[i + n]))
        const made = batch.map((p, n) => swapBackground(photos[n], lab[p].found!.subject, squares[donors[n]]))
        const said = await judge(made, batch), ok = batch.map((p, n) => said[n] === lab[p].group)
        ok.forEach((v, n) => { right[i + n] += +v / SWAPS })
        tried.push({ made, donors, right: ok })
      }
      if (!show?.fooled) {
        const n = batch.findIndex((_, n) => tried[0].right[n] && !tried[1].right[n]), fooled = n >= 0
        if (fooled || !show) show = { i: i + Math.max(n, 0), made: tried.map(t => t.made[Math.max(n, 0)]), donor: tried[1].donors[Math.max(n, 0)], fooled }
      }
    }
    onProgress(0.4 + 0.6 * (i + batch.length) / used.length)
  }
  const truth = used.map(i => lab[i].group), drop = pairedDrop(truth, same, other, k, rand)
  const { photo, group } = lab[used[show!.i]]
  const pictures = await Promise.all([undefined, ...show!.made].map(p => photo.picture(p)))
  return {
    background: { state: verdict(alone.lo > alone.guess + BACKGROUND_MARGIN, alone.hi, alone.guess + BACKGROUND_CLEAR), score: alone, used: used.length, skipped },
    swap: {
      state: verdict(drop.value >= MIN_DROP && drop.lo > 0, drop.hi, MIN_DROP),
      same: scoreOf(truth, same, k, rand), other: scoreOf(truth, other, k, rand), drop,
      example: { group: groups[group], from: groups[lab[used[show!.donor]].group], pictures, fooled: show!.fooled },
    },
  }
}

function addReal(lab: Read[], field: Read[], before: number[], k: number, rand: Rand, onProgress: (f: number) => void): Report['curve'] {
  const byGroup = Array.from({ length: k }, (_, g) => field.flatMap((p, i) => p.group === g ? [i] : []))
  const half = Math.floor(Math.min(...byGroup.map(g => g.length)) / 2)
  const steps = [0, ...STEPS.filter(s => s <= half)], pool = steps.at(-1)!
  const blank = () => steps.map(() => field.map(() => ({ sum: 0, times: 0 }))), right = blank(), alone = blank()
  for (let r = 0; r < REPEATS; r++) {
    const order = byGroup.map(g => shuffle(g, rand)), test = order.flatMap(g => g.slice(pool))
    steps.forEach((added, s) => {
      const extra = order.flatMap(g => g.slice(0, added)).map(i => field[i]), set = [...lab, ...extra]
      const learn = (from: Read[]) => predict(fit(from.map(p => p.whole), from.map(p => p.group), k), test.map(i => field[i].whole))
      const mark = (at: typeof right, answers: number[]) => test.forEach((i, n) => { at[s][i].sum += +(answers[n] === field[i].group); at[s][i].times++ })
      mark(right, added ? learn(set) : test.map(i => before[i]))
      if (added) mark(alone, learn(extra))
      onProgress((r * steps.length + s + 1) / (REPEATS * steps.length))
    })
  }
  // Every step is scored on the same photos.
  const used = field.flatMap((_, i) => right[0][i].times ? [i] : []), truth = used.map(i => field[i].group)
  const rate = (at: typeof right) => at.map(r => used.map(i => r[i].sum / r[i].times)), rates = rate(right), onlys = rate(alone)
  return steps.map((added, s) => ({
    added, score: scoreOf(truth, rates[s], k, rand), ...added ? { gain: pairedDrop(truth, rates[s], rates[0], k, rand), only: scoreOf(truth, onlys[s], k, rand) } : {},
  }))
}

async function weakest(photos: Read[], answers: number[], groups: string[]): Promise<Report['weakest']> {
  const all = groups.map((group, g) => {
    const mine = photos.flatMap((p, i) => p.group === g ? [i] : []), wrong = mine.filter(i => answers[i] !== g)
    return { group, value: 1 - wrong.length / mine.length, wrong }
  }).filter(g => g.wrong.length).sort((a, b) => a.value - b.value).slice(0, 3)
  return Promise.all(all.map(async ({ group, value, wrong }) =>
    ({ group, value, examples: await Promise.all(wrong.slice(0, 3).map(i => photos[i].photo.picture())) })))
}
