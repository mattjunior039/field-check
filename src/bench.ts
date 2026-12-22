import { loadEmbedder, toPixels } from './embed.ts'
import type { Pixels } from './types.ts'

const q = new URLSearchParams(location.search), out = document.querySelector('#out')!
document.querySelector<HTMLInputElement>('#photos')!.onchange = async e => {
  const files = [...(e.target as HTMLInputElement).files!].sort((a, b) => a.name < b.name ? -1 : 1)
  const runs = Number(q.get('runs') ?? 1700), t = [performance.now()], lap = () => t.push(performance.now())
  const model = await loadEmbedder(() => {}, { device: q.get('device') as any ?? undefined, dtype: q.get('dtype') as any ?? undefined }); lap()
  const photos: Pixels[] = []
  for (const f of files) photos.push(await toPixels(f)); lap()
  const first = await model.embed(photos.slice(0, runs))
  for (let done = first.length; done < runs; done += photos.length) await model.embed(photos.slice(0, runs - done)); lap()
  const s = t.slice(1).map((x, i) => +((x - t[i]) / 1000).toFixed(1))
  ;(window as any).result = { device: model.device, load: s[0], decode: s[1], model: s[2], runs, names: files.map(f => f.name), whole: first.map(x => [...x.whole]) }
  out.textContent = `${model.device}: load ${s[0]} s, open photos ${s[1]} s, ${runs} model runs ${s[2]} s`
}
