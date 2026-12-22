import { audit } from './audit.ts'
import { loadEmbedder, toPicture, toPixels } from './embed.ts'
import type { Prepared } from './files.ts'
import type { Photo } from './types.ts'

const photos = (groups: Prepared['groups'], kind: 'train' | 'real'): Photo[] => groups.flatMap((g, group) =>
  g[kind].map(f => ({ name: `${g.name}/${f.name}`, group, pixels: () => toPixels(f), picture: p => toPicture(p ?? f) })))

onmessage = async ({ data }: MessageEvent<Prepared & { device?: 'webgpu' | 'wasm' }>) => {
  const say = (fraction: number, doing: string) => postMessage({ fraction, doing })
  try {
    say(0, 'Getting the vision model (once only)')
    const ai = await loadEmbedder(f => say(f * 0.1, 'Getting the vision model (once only)'), { device: data.device }).catch(e => {
      console.error(e)
      throw new Error("Couldn't get the vision model. Check your internet connection, then try again.")
    })
    if (ai.device === 'wasm') postMessage({ slow: true })
    const report = await audit(photos(data.groups, 'train'), photos(data.groups, 'real'), data.groups.map(g => g.name), ai,
      (f, doing) => say(0.1 + 0.9 * f, doing), details => postMessage({ details }))
    report.notes.unshift(...data.notes)
    postMessage({ report })
  } catch (e) {
    console.error(e)
    postMessage({ error: e instanceof Error ? e.message : String(e) })
  }
}
