import { expect, test } from 'vitest'
import { limitPerGroup, matchClasses, prepare, readFolder, sharedGroups } from '../src/files.ts'

const file = (path: string) => Object.assign(new File(['x'], path.split('/').pop()!), { webkitRelativePath: path }) as File
const many = (n: number, dir: string) => Array.from({ length: n }, (_, i) => file(`${dir}/${i}.jpg`))

test('sorts photos into groups by folder', () => {
  const { groups, notes } = readFolder([file('pics/rust/a.jpg'), file('pics/rust/b.PNG'), file('pics/healthy/c.jpeg')])
  expect([...groups].map(([g, f]) => [g, f.length])).toEqual([['rust', 2], ['healthy', 1]])
  expect(notes).toEqual([])
})
test('hidden files are ignored without fuss', () =>
  expect([...readFolder([file('pics/.DS_Store'), file('pics/rust/.DS_Store'), file('pics/rust/a.jpg')]).groups.keys()]).toEqual(['rust']))
test('loose photos give a helpful error', () =>
  expect(() => readFolder([file('pics/a.jpg')])).toThrow('Put each group in its own folder'))
test('loose photos beside real groups are left out and mentioned', () =>
  expect(readFolder([file('pics/cover.jpg'), file('pics/rust/a.jpg')]).notes.join()).toContain('cover.jpg'))
test('one level too high gives a helpful error', () =>
  expect(() => readFolder([file('pics/train/rust/a.jpg'), file('pics/train/healthy/b.jpg')])).toThrow('one level too high'))
test('a folder with no photos gives a helpful error', () =>
  expect(() => readFolder([file('pics/rust/notes.txt')])).toThrow('No photos'))
test('matches group names loosely', () =>
  expect(sharedGroups(['Early_Blight', 'Rust'], ['early blight', 'Mould'])).toEqual({ shared: [['Early_Blight', 'early blight']], onlyTrain: ['Rust'], onlyReal: ['Mould'] }))
test('too many photos are trimmed evenly, small groups first kept whole', () => {
  const [a, b] = [new Map([['x', many(100, 'p/x')], ['y', many(10, 'p/y')]]), new Map([['x', many(50, 'q/x')]])]
  const cut = limitPerGroup([a, b], 90)
  expect([cut[0].get('x')!.length, cut[0].get('y')!.length, cut[1].get('x')!.length]).toEqual([40, 10, 40])
})
test('photos within the limit are untouched', () => {
  const a = new Map([['x', many(30, 'p/x')]])
  expect(limitPerGroup([a], 30)[0].get('x')).toEqual(a.get('x'))
})

test('two folders are paired up and the leftovers named', () => {
  const { groups, notes } = prepare([...many(3, 'p/Early_Blight'), ...many(3, 'p/Rust'), ...many(3, 'p/Healthy')], [...many(2, 'q/early blight'), ...many(2, 'q/healthy'), ...many(2, 'q/Mould')])
  expect(groups.map(g => [g.name, g.train.length, g.real.length])).toEqual([['Early_Blight', 3, 2], ['Healthy', 3, 2]])
  expect(notes.join()).toContain('Rust'); expect(notes.join()).toContain('Mould')
})
test('folders with nothing in common give a helpful error', () =>
  expect(() => prepare(many(3, 'p/a'), many(3, 'q/b'))).toThrow('same names'))
test('no real-world folder keeps every training group', () =>
  expect(prepare([...many(3, 'p/a'), ...many(3, 'p/b')], []).groups.map(g => [g.name, g.real.length])).toEqual([['a', 0], ['b', 0]]))
test('trimming a huge folder is mentioned', () => {
  const { groups, notes } = prepare([...many(2000, 'p/a'), ...many(2000, 'p/b')], [])
  expect(groups.map(g => g.train.length)).toEqual([1500, 1500]); expect(notes.join()).toContain('3,000')
})

test('photos saved as .jfif count as photos', () =>
  expect(readFolder([file('t/a/1.jfif'), file('t/b/2.jpg')]).groups.size).toBe(2))
test('too many groups to give each enough photos is explained before anything runs', () => {
  const many = (kind: string, n: number) => Array.from({ length: 102 * n }, (_, i) => file(`${kind}/g${i % 102}/${i}.jpg`))
  expect(() => prepare(many('t', 40), many('r', 20))).toThrow(/too many groups/)
})
test("an AI's class names are matched to folder names loosely", () => {
  expect(matchClasses(['Early_Blight', 'healthy', 'Rust'], ['HEALTHY', 'early blight', 'other'])).toEqual([1, 0, -1])
})
