import { audit } from './audit.ts'
import { loadEmbedder, toPicture, toPixels } from './embed.ts'
import { count, FolderError, list, matchClasses, type Prepared } from './files.ts'
import { loadTeachableMachine, type Source } from './tm.ts'
import type { Photo, YourAI } from './types.ts'

export type Job = Prepared & { device?: 'webgpu' | 'wasm'; yours?: Source }
/** One photo your AI has just judged, for the live view. */
export type Live = { picture: string; right: boolean; said: string; group: string; kind: 'train' | 'real' }
const LIVE = 240, BATCH = 16   // most photos shown per folder

const photos = (groups: Prepared['groups'], kind: 'train' | 'real'): Photo[] => groups.flatMap((g, group) =>
  g[kind].map(f => ({ name: `${g.name}/${f.name}`, group, pixels: crop => toPixels(f, crop), picture: p => toPicture(p ?? f) })))
const say = (fraction: number, doing: string) => postMessage({ fraction, doing })

/** Lets someone's AI judge every photo, real-world ones first because that score matters most. */
async function askYours(source: Source, job: Job): Promise<{ yours: YourAI; job: Job; train: Photo[]; real: Photo[] }> {
  say(0, 'Opening the AI')
  const ai = await loadTeachableMachine(source), at = matchClasses(job.groups.map(g => g.name), ai.labels)
  const unknown = job.groups.filter((_, i) => at[i] < 0).map(g => g.name), groups = job.groups.filter((_, i) => at[i] >= 0), known = at.filter(i => i >= 0)
  if (groups.length < 2) throw new FolderError(`Your folder names need to match your AI's class names. Its classes are: ${ai.labels.join(', ')}.`)
  const notes = unknown.length ? [...job.notes, `Left out ${count(unknown.length, 'group')} your AI has no class for: ${list(unknown)}.`] : job.notes
  const answers = new Map<Photo, number>(), next = { ...job, groups, notes }
  const sets = { real: photos(groups, 'real'), train: photos(groups, 'train') }, total = sets.real.length + sets.train.length
  let done = 0
  for (const kind of ['real', 'train'] as const) {
    // Spread the photos shown over the whole folder, but judge every one.
    const every = Math.ceil(sets[kind].length / LIVE)
    for (let i = 0; i < sets[kind].length; i += BATCH) {
      const batch = sets[kind].slice(i, i + BATCH), pixels = await Promise.all(batch.map(p => p.pixels(true).catch(() => null)))
      const ok = batch.filter((_, n) => pixels[n]), said = await ai.answer(pixels.filter(p => p !== null))
      const live: Live[] = []
      for (const [n, photo] of ok.entries()) {
        answers.set(photo, known.indexOf(said[n].best))
        if ((i + n) % every === 0) live.push({ picture: await photo.picture(), right: said[n].best === known[photo.group], said: ai.labels[said[n].best], group: groups[photo.group].name, kind })
      }
      done += batch.length
      postMessage({ live, fraction: 0.15 * done / total, doing: kind === 'real' ? 'The AI is judging real-world photos' : 'The AI is judging its training photos' })
    }
  }
  return { ...sets, job: next, yours: { answers, classes: ai.labels.length, ask: async p => (await ai.answer(p)).map(a => known.indexOf(a.best)) } }
}

onmessage = async ({ data }: MessageEvent<Job>) => {
  try {
    const { yours, job, train, real } = data.yours ? await askYours(data.yours, data)
      : { yours: undefined, job: data, train: photos(data.groups, 'train'), real: photos(data.groups, 'real') }
    const from = yours ? 0.15 : 0
    say(from, 'Getting the vision model (once only)')
    const ai = await loadEmbedder(f => say(from + f * 0.1, 'Getting the vision model (once only)'), { device: job.device }).catch(e => {
      console.error(e)
      throw new Error("Couldn't get or start the vision model. Check your internet connection, then try again.")
    })
    if (ai.device === 'wasm') postMessage({ slow: true })
    const report = await audit(train, real, job.groups.map(g => g.name), ai,
      (f, doing) => say(from + 0.1 + (0.9 - from) * f, doing), details => postMessage({ details }), yours)
    report.notes.unshift(...job.notes)
    postMessage({ report })
  } catch (e) {
    console.error(e)
    postMessage({ error: e instanceof Error ? e.message : String(e) })
  }
}
