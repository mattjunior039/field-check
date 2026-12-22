import { h } from './report.ts'
import type { Pixels } from './types.ts'

const PLACES: [string, string][] = [['', 'Original'], ['grass', 'Grass'], ['soil', 'Soil'], ['straw', 'Straw'], ['mat', 'Dark mat'], ['carpet', 'Blue carpet'], ['paper', 'Plain paper']]
const $ = (id: string) => document.getElementById(id)!
export const spoken = (group: string) => group.replace(' - ', ', ')

/** The opening demo: a real AI answers live while you change what is behind the leaf. */
export async function startToy(leaves: string[]) {
  const image = async (name: string) => { const i = new Image(); i.src = `./demo/${name}`; await i.decode(); return i }
  const ctx = ($('stage') as HTMLCanvasElement).getContext('2d', { willReadFrequently: true })!, cut: Record<string, Promise<HTMLImageElement>> = {}
  const get = (name: string) => cut[name] ??= image(name)
  let leaf = 0, place = '', turn = 0
  const choice = (group: string, value: string, label: string, src: string, checked: boolean) => {
    const input = h('input', { type: 'radio', name: group, value, ...checked ? { checked: '' } : {} })
    return h('label', {}, input, h('img', { src: `./demo/${src}`, alt: '' }), h('span', group === 'leaf' ? { class: 'hidden' } : {}, label))
  }
  const original = () => $('backgrounds').querySelector<HTMLImageElement>('img')!.src = `./demo/leaf${leaf}.jpg`
  $('backgrounds').append(...PLACES.map(([name, label], i) => choice('place', name, label, name ? `${name}.jpg` : 'leaf0.jpg', !i)))
  $('leaves').append(...leaves.map((g, i) => choice('leaf', `${i}`, spoken(g), `leaf${i}.jpg`, !i)))

  const paint = async () => {
    const [back, front] = await Promise.all(place ? [get(`${place}.jpg`), get(`leaf${leaf}.webp`)] : [get(`leaf${leaf}.jpg`), null])
    ctx.drawImage(back, 0, 0, 224, 224); if (front) ctx.drawImage(front, 0, 0)
  }
  await paint()
  const ai = await (await import('./tm.ts')).loadTeachableMachine({ ours: './demo/ai' })
  const show = async () => {
    const mine = ++turn; await paint()
    const [{ best, sure }] = await ai.answer([ctx.getImageData(0, 0, 224, 224).data as Pixels])
    if (mine !== turn) return   // a newer choice is on its way
    const truth = leaves[leaf], said = ai.labels[best], right = said === truth
    $('says').textContent = `“${spoken(said)}”`
    $('mark').textContent = right ? `Right, and ${Math.round(sure * 100)}% sure.` : `Wrong, and ${Math.round(sure * 100)}% sure. It’s still the same leaf: ${spoken(truth)}.`
    $('toy').className = right ? 'right' : 'wrong'
    $('stage').setAttribute('aria-label', `${spoken(truth)} leaf, ${place ? `on ${place}` : 'as photographed'}`)
  }
  $('toy').onchange = e => {
    const { name, value } = e.target as HTMLInputElement
    if (name === 'leaf') { leaf = +value; original() } else place = value
    show()
  }
  await show()
}
