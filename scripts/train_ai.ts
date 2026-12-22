// Trains an image AI the way Teachable Machine's site does (its own library and default settings) and saves the three files it exports.
//   node scripts/train_ai.ts <set folder holding train/ and real/> <folder to save the AI in>
// Every seventh photo in each group is held back, to score the AI on photos it never saw.
import { chromium } from '@playwright/test'
import { createServer } from 'vite'
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { relative } from 'node:path'

const [set, out] = process.argv.slice(2), folder = relative('.', set), groups = readdirSync(`${folder}/train`).sort()
const list = (kind: string) => groups.map(g => readdirSync(`${folder}/${kind}/${g}`).sort().map(f => encodeURI(`/${folder}/${kind}/${g}/${f}`)))
const server = await (await createServer({ logLevel: 'warn', server: { port: 0, watch: null } })).listen(), browser = await chromium.launch({ channel: 'chrome' })
try {
  const page = await browser.newPage(); page.on('pageerror', e => console.error('page error:', e.message))
  await page.goto(`${server.resolvedUrls!.local[0]}LICENSE`)   // any page on this server without scripts of its own
  for (const lib of ['@tensorflow/tfjs@1.3.1/dist/tf.min.js', '@teachablemachine/image@0.8.5/dist/teachablemachine-image.min.js']) await page.addScriptTag({ url: `https://cdn.jsdelivr.net/npm/${lib}` })
  const r: any = await page.evaluate(async ({ groups, train, real }) => {
    const photo = async (url: string) => {
      const i = new Image(); i.src = url; await i.decode()
      const c = document.createElement('canvas'), q = 224 / Math.min(i.width, i.height); c.width = c.height = 224
      c.getContext('2d')!.drawImage(i, (224 - i.width * q) / 2, (224 - i.height * q) / 2, i.width * q, i.height * q)
      return c
    }
    const ai = await (window as any).tmImage.createTeachable({ tfjsVersion: '1.3.1' }, { version: 2, alpha: 0.35 }), held: [HTMLCanvasElement, number][] = [], field: typeof held = []
    ai.setLabels(groups); let trained = 0
    for (let g = 0; g < groups.length; g++) {
      for (const [n, url] of train[g].entries()) { const c = await photo(url); if (n % 7 === 0) held.push([c, g]); else { await ai.addExample(g, c); trained++ } }
      for (const url of real[g]) field.push([await photo(url), g])
    }
    await ai.train({ denseUnits: 100, epochs: 50, learningRate: 0.001, batchSize: 16 }, {})
    const right = async (photos: typeof held) => {
      let n = 0
      for (const [c, g] of photos) { const said = await ai.predict(c); n += +(said.reduce((a: any, b: any) => b.probability > a.probability ? b : a).className === groups[g]) }
      return [n, photos.length]
    }
    const scores = { trained, held: await right(held), real: await right(field) }
    let made: any; await ai.save({ save: async (a: any) => { made = a; return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } } } })
    const bytes = new Uint8Array(made.weightData); let text = ''; for (const b of bytes) text += String.fromCharCode(b)
    return { scores, meta: ai.getMetadata(), topology: made.modelTopology, specs: made.weightSpecs, weights: btoa(text) }
  }, { groups, train: list('train'), real: list('real') })
  mkdirSync(out, { recursive: true })
  writeFileSync(`${out}/metadata.json`, JSON.stringify(r.meta)); writeFileSync(`${out}/weights.bin`, Buffer.from(r.weights, 'base64')); writeFileSync(`${out}/scores.json`, JSON.stringify(r.scores))
  writeFileSync(`${out}/model.json`, JSON.stringify({ modelTopology: r.topology, weightsManifest: [{ paths: ['weights.bin'], weights: r.specs }] }))
  console.log(out, JSON.stringify(r.scores))
} finally { await browser.close(); await server.close() }
