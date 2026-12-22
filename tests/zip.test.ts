import { expect, test } from 'vitest'
import { deflateRawSync } from 'node:zlib'
import { fromZips, unzip } from '../src/zip.ts'
import { prepare } from '../src/files.ts'

type Entry = [name: string, body: string, squash?: boolean]
/** Writes a zip by hand, so the reader is tested against the format and not against itself. */
export function zip(name: string, entries: Entry[]): File {
  const parts: Buffer[] = [], index: Buffer[] = []; let at = 0
  for (const [path, body, squash] of entries) {
    const n = Buffer.from(path), data = squash ? deflateRawSync(body) : Buffer.from(body), head = Buffer.alloc(30), entry = Buffer.alloc(46)
    head.writeUInt32LE(0x04034b50, 0); head.writeUInt16LE(squash ? 8 : 0, 8); head.writeUInt16LE(n.length, 26); head.writeUInt16LE(4, 28)   // 4 spare bytes here only, as real zips can have
    entry.writeUInt32LE(0x02014b50, 0); entry.writeUInt16LE(squash ? 8 : 0, 10); entry.writeUInt32LE(data.length, 20); entry.writeUInt32LE(body.length, 24); entry.writeUInt16LE(n.length, 28); entry.writeUInt32LE(at, 42)
    parts.push(head, n, Buffer.alloc(4), data); index.push(entry, n); at += 34 + n.length + data.length
  }
  const end = Buffer.alloc(22), size = index.reduce((s, b) => s + b.length, 0)
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(entries.length, 10); end.writeUInt32LE(size, 12); end.writeUInt32LE(at, 16)
  return new File([new Uint8Array(Buffer.concat([...parts, ...index, end]))], name)
}
const samples = (name: string, n: number, tag = name) => zip(name, Array.from({ length: n }, (_, i) => [`${i}.jpg`, `${tag} ${i}`]))

test('reads plain and squashed files, and skips folders and hidden files', async () => {
  const files = await unzip(zip('a.zip', [['model.json', '{}'], ['in/weights.bin', 'x'.repeat(500), true], ['in/', ''], ['__MACOSX/._model.json', 'junk'], ['.DS_Store', 'junk']]))
  expect(files.map(f => f.name)).toEqual(['model.json', 'weights.bin']); expect(await files[1].text()).toBe('x'.repeat(500))
})
test("groups Teachable Machine's zips by class, whatever number the browser added", async () => {
  const train = await fromZips([samples('Red pen-samples.zip', 25), samples('marker-samples.zip', 25)]), real = await fromZips([samples('Red pen-samples (1).zip', 12), samples('marker-samples (2).zip', 12)])
  expect(prepare(train, real).groups.map(g => [g.name, g.train.length, g.real.length])).toEqual([['Red pen', 25, 12], ['marker', 25, 12]])
  expect(await train[0].text()).toBe('Red pen-samples.zip 0'); expect(train[0].type).toBe('image/jpeg')
})
test('stops when two zips are for the same class, since one is probably the real-world set', () =>
  expect(fromZips([samples('pen-samples.zip', 3), samples('pen-samples (1).zip', 3)])).rejects.toThrow('“pen” is in two zips: pen-samples.zip and pen-samples (1).zip'))
test('says when a zip cannot be read, or is the wrong kind', async () => {
  await expect(unzip(new File(['not a zip at all, just some words'], 'pen-samples.zip'))).rejects.toThrow("Couldn't open pen-samples.zip")
  const cut = samples('pen-samples.zip', 5); await expect(unzip(new File([(await cut.arrayBuffer()).slice(40)], 'pen-samples.zip'))).rejects.toThrow("Couldn't open pen-samples.zip")
  await expect(fromZips([zip('tm-my-image-model.zip', [['model.json', '{}'], ['metadata.json', '{}'], ['weights.bin', 'x']])])).rejects.toThrow('no photos')
})
