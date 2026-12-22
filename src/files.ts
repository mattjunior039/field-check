import { rng, shuffle } from './math.ts'

export class FolderError extends Error {}
export type Groups = Map<string, File[]>

const IMAGE = /\.(jpe?g|jfif|png|webp|gif|bmp|avif|heic|heif|tiff?)$/i
const key = (name: string) => name.toLowerCase().replace(/[\s_-]+/g, ' ').trim()

/** Turns a chosen folder into groups, one per subfolder. */
export function readFolder(files: File[]): { groups: Groups; notes: string[] } {
  const photos = files.filter(f => IMAGE.test(f.name) && !f.name.startsWith('.'))
  if (!photos.length) throw new FolderError('No photos found in that folder.')
  const groups: Groups = new Map(), loose: string[] = []
  let deeper = 0
  for (const f of photos) {
    const parts = f.webkitRelativePath.split('/')
    if (parts.length === 2) loose.push(f.name)
    else if (parts.length > 3) deeper++
    else groups.set(parts[1], [...groups.get(parts[1]) ?? [], f])
  }
  if (!groups.size) throw new FolderError(deeper > loose.length
    ? 'That folder is one level too high. Choose the folder that directly holds one subfolder per group.'
    : 'Put each group in its own folder, then choose the folder that holds them all.')
  const notes: string[] = []
  if (loose.length) notes.push(`Left out ${count(loose.length)} not inside a group folder: ${list(loose)}.`)
  if (deeper) notes.push(`Left out ${count(deeper)} in folders inside a group folder.`)
  return { groups, notes }
}

/** For each folder, the position of the AI's class with the same name, or -1. */
export const matchClasses = (folders: string[], classes: string[]) => folders.map(f => classes.findIndex(c => key(c) === key(f)))

/** Pairs up group names, ignoring capitals, spaces, dashes and underscores. */
export function sharedGroups(train: string[], real: string[]) {
  const shared: [string, string][] = [], onlyTrain: string[] = [], used = new Set<string>()
  for (const t of train) {
    const match = real.find(r => key(r) === key(t) && !used.has(r))
    if (match === undefined) onlyTrain.push(t)
    else { shared.push([t, match]); used.add(match) }
  }
  return { shared, onlyTrain, onlyReal: real.filter(r => !used.has(r)) }
}

/** Cuts every group to the same highest size that brings the total to `max` or less. */
export function limitPerGroup(sets: Groups[], max: number): Groups[] {
  const sizes = sets.flatMap(s => [...s.values()].map(f => f.length))
  let cap = Math.max(0, ...sizes)
  while (sizes.reduce((sum, n) => sum + Math.min(n, cap), 0) > max) cap--
  const rand = rng(0)
  return sets.map(s => new Map([...s].map(([g, f]) => [g, f.length > cap ? shuffle(f, rand).slice(0, cap) : f])))
}

export const count = (n: number, what = 'photo') => `${n.toLocaleString('en')} ${what}${n === 1 ? '' : 's'}`
export const list = (names: string[]) => names.slice(0, 5).join(', ') + (names.length > 5 ? ` and ${names.length - 5} more` : '')

/** Fewest photos a group needs in each folder. */
export const MIN_TRAIN = 20, MIN_REAL = 10
const MAX_PHOTOS = 3000
export type Prepared = { groups: { name: string; train: File[]; real: File[] }[]; notes: string[] }

/** Reads both folders and lines their groups up. `real` may be empty. */
export function prepare(train: File[], real: File[]): Prepared {
  const a = readFolder(train), b = real.length ? readFolder(real) : null, notes = [...a.notes, ...b?.notes ?? []]
  let pairs: [string, string][] = [...a.groups.keys()].map(g => [g, ''])
  if (b) {
    const { shared, onlyTrain, onlyReal } = sharedGroups([...a.groups.keys()], [...b.groups.keys()])
    if (shared.length < 2) throw new FolderError('The two folders need at least two groups with the same names.')
    if (onlyTrain.length) notes.push(`Left out ${count(onlyTrain.length, 'group')} with no real-world photos: ${list(onlyTrain)}.`)
    if (onlyReal.length) notes.push(`Left out ${count(onlyReal.length, 'group')} with no training photos: ${list(onlyReal)}.`)
    pairs = shared
  }
  const all: Groups[] = [new Map(pairs.map(([t]) => [t, a.groups.get(t)!])), new Map(b ? pairs.map(([t, r]) => [t, b.groups.get(r)!]) : [])]
  const cut = limitPerGroup(all, MAX_PHOTOS), size = (s: Groups[]) => s.reduce((n, m) => n + [...m.values()].flat().length, 0)
  const enough = ([t, r]: Groups[]) => pairs.filter(([g]) => t.get(g)!.length >= MIN_TRAIN && (!b || r.get(g)!.length >= MIN_REAL)).length
  if (enough(all) >= 2 && enough(cut) < 2) throw new FolderError(`There are too many groups. The limit is ${MAX_PHOTOS.toLocaleString('en')} photos, which leaves too few for each. Choose a folder with fewer groups.`)
  if (size(cut) < size(all)) notes.push(`Used ${count(size(cut))} of ${size(all).toLocaleString('en')}, because the limit is ${MAX_PHOTOS.toLocaleString('en')}.`)
  return { groups: pairs.map(([name]) => ({ name, train: cut[0].get(name)!, real: cut[1].get(name) ?? [] })), notes }
}
