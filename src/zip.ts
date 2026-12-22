import { FolderError } from './files.ts'

const TYPES: Record<string, string> = { jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp', json: 'application/json' }
const PHOTO = /\.(jpe?g|png|webp)$/i

/** The files in a zip, without its folders. */
export async function unzip(zip: File): Promise<File[]> {
  const broken = () => new FolderError(`Couldn't open ${zip.name}. Download it again, then choose the new one.`)
  try {
    const buffer = await zip.arrayBuffer(), view = new DataView(buffer), out: File[] = []
    let end = buffer.byteLength - 22   // the index's own entry is last, after which only a comment can follow
    while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--
    if (end < 0) throw broken()
    for (let at = view.getUint32(end + 16, true), left = view.getUint16(end + 10, true); left--;) {
      if (view.getUint32(at, true) !== 0x02014b50) throw broken()
      const [method, size, long, start] = [view.getUint16(at + 10, true), view.getUint32(at + 20, true), view.getUint16(at + 28, true), view.getUint32(at + 42, true)]
      const path = new TextDecoder().decode(new Uint8Array(buffer, at + 46, long)), name = path.split('/').pop()!
      at += 46 + long + view.getUint16(at + 30, true) + view.getUint16(at + 32, true)
      if (!name || name.startsWith('.') || path.startsWith('__MACOSX/')) continue
      if (view.getUint32(start, true) !== 0x04034b50 || ![0, 8].includes(method)) throw broken()
      const from = start + 30 + view.getUint16(start + 26, true) + view.getUint16(start + 28, true), data = new Blob([new Uint8Array(buffer, from, size)])
      const body = method ? await new Response(data.stream().pipeThrough(new DecompressionStream('deflate-raw'))).blob() : data
      out.push(new File([body], name, { type: TYPES[name.split('.').pop()!.toLowerCase()] ?? '' }))
    }
    return out
  } catch (e) { console.error(e); throw broken() }
}

/** Photos from Teachable Machine's Download Samples, one zip per class, laid out as if they came from a folder. */
export async function fromZips(zips: File[]): Promise<File[]> {
  const from = new Map<string, string>(), out: File[] = []
  for (const zip of zips) {
    const name = zip.name.replace(/(-samples.*)?\.zip$/i, '')   // the browser adds " (1)" to a second download
    if (from.has(name)) throw new FolderError(`“${name}” is in two zips: ${from.get(name)} and ${zip.name}. Choose one here. The other is probably from the other set of photos.`)
    from.set(name, zip.name)
    const photos = (await unzip(zip)).filter(f => PHOTO.test(f.name))
    if (!photos.length) throw new FolderError(`There are no photos in ${zip.name}. In Teachable Machine, open the menu on each class and choose Download Samples.`)
    for (const f of photos) out.push(Object.defineProperty(f, 'webkitRelativePath', { value: `zips/${name}/${f.name}` }))
  }
  return out
}
