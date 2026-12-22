// How often the sample AI gets the same leaf right on each of the demo's backgrounds, and whether src/tm.ts answers like Google's own library.
// Run scripts/make_demo.py first.
import { chromium } from '@playwright/test'
import { createServer } from 'vite'
import { readFileSync, writeFileSync } from 'node:fs'

type Leaf = [group: string, name: string, held: boolean]
const leaves: Leaf[] = JSON.parse(readFileSync('out/cutouts/list.json', 'utf8')), PLACES = ['grass', 'soil', 'straw', 'mat', 'gravel', 'paper']
const server = await (await createServer({ logLevel: 'warn', server: { port: 0, watch: null } })).listen(), browser = await chromium.launch({ channel: 'chrome' })
try {
  // One page each: two copies of TensorFlow.js on one page get in each other's way.
  const answers = async (who: 'ours' | 'google'): Promise<string[][]> => {
    const page = await browser.newPage(); await page.goto(`${server.resolvedUrls!.local[0]}LICENSE`)
    if (who === 'google') for (const lib of ['@tensorflow/tfjs@1.3.1/dist/tf.min.js', '@teachablemachine/image@0.8.5/dist/teachablemachine-image.min.js']) await page.addScriptTag({ url: `https://cdn.jsdelivr.net/npm/${lib}` })
    return page.evaluate(async ({ leaves, places, who }) => {
      const image = async (url: string) => { const i = new Image(); i.src = encodeURI(url); await i.decode(); return i }
      const ai = who === 'ours' ? await (await import('/src/tm.ts' as string)).loadTeachableMachine({ ours: '/demo/ai' }) : await (window as any).tmImage.load('/demo/ai/model.json', '/demo/ai/metadata.json')
      const backs = await Promise.all(places.map(p => image(`/demo/${p}.jpg`))), c = document.createElement('canvas'), x = c.getContext('2d', { willReadFrequently: true })!, out: string[][] = []; c.width = c.height = 224
      for (const [i, [group, name]] of leaves.entries()) {
        const whole = await image(`/sets/crops/train/${group}/${name}.jpg`), leaf = await image(`/out/cutouts/${i}.png`), said: string[] = []
        for (const back of [null, ...backs]) {
          x.drawImage(back ?? whole, 0, 0, 224, 224); if (back) x.drawImage(leaf, 0, 0)
          said.push(who === 'ours' ? ai.labels[(await ai.answer([x.getImageData(0, 0, 224, 224).data]))[0].best] : (await ai.predict(c)).reduce((a: any, b: any) => b.probability > a.probability ? b : a).className)
        }
        out.push(said)
      }
      return out
    }, { leaves, places: PLACES, who })
  }
  const [rows, google] = await Promise.all([answers('ours'), answers('google')])
  const never = leaves.map((l, i) => [l[0], rows[i]] as const).filter((_, i) => leaves[i][2]), share = (n: number, of: number) => Math.round(n / of * 1000) / 10
  const right = Object.fromEntries(['original', ...PLACES].map((p, n) => [p, share(never.filter(([g, s]) => s[n] === g).length, never.length)])), knew = never.filter(([g, s]) => s[0] === g)
  const result = { leaves: never.length, right, wrongOnAtLeastOne: share(knew.filter(([g, s]) => s.some(a => a !== g)).length, knew.length), sameAsGoogle: rows.flat().filter((s, i) => s === google.flat()[i]).length, answers: rows.length * 7 }
  writeFileSync('out/flips.json', JSON.stringify(result)); console.log(result)
} finally { await browser.close(); await server.close() }
