// Clicks through the built page in Chrome with every other website blocked. Run `npm run build` first.
import { chromium, type Page } from '@playwright/test'
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import assert from 'node:assert/strict'
import { preview } from 'vite'

const server = await preview({ logLevel: 'warn', preview: { port: 0 } }), home = server.resolvedUrls!.local[0]
const browser = await chromium.launch({ channel: 'chrome' }), dir = mkdtempSync(join(tmpdir(), 'field-check-'))
const folder = (name: string, files: string[]) => {
  for (const f of files) { mkdirSync(join(dir, name, f, '..'), { recursive: true }); writeFileSync(join(dir, name, f), 'not a photo') }
  return join(dir, name)
}
const ZIP = Buffer.from('UEsDBBQAAAAAAAAAIQCDFtyMAQAAAAEAAAAFAAAAMC5qcGd4UEsBAhQDFAAAAAAAAAAhAIMW3IwBAAAAAQAAAAUAAAAAAAAAAAAAAIABAAAAADAuanBnUEsFBgAAAAABAAEAMwAAACQAAAAAAA==', 'base64')   // one file, 0.jpg
let failed = 0
async function check(name: string, body: (page: Page) => Promise<void>, width = 1200) {
  const page = await browser.newPage({ viewport: { width, height: 800 } }), problems: string[] = []
  await page.route(u => !u.href.startsWith(home) && u.protocol !== 'data:' && u.protocol !== 'blob:', r => r.abort())
  page.on('pageerror', e => problems.push(e.message))
  try { await page.goto(home); await body(page); assert.deepEqual(problems, []); console.log('pass', name) }
  catch (e) { failed++; console.log('FAIL', name, '\n    ', (e as Error).message.split('\n').slice(0, 4).join('\n     ')) }
  await page.close()
}
const error = (page: Page) => page.textContent('#error')
const says = (page: Page, text: RegExp) => page.locator('#report', { hasText: text }).waitFor({ timeout: 3000 })

const answer = async (page: Page) => { await page.waitForTimeout(700); return page.innerText('#mark') }
await check('the demo leaf is right as photographed, and wrong on grass', async page => {
  await page.locator('#mark', { hasText: 'Right' }).waitFor({ timeout: 15_000 })
  await page.check('input[value=grass]', { force: true }); assert.match(await answer(page), /^Wrong, .*still the same leaf: Raspberry, healthy/)
  await page.check('input[name=leaf][value="1"]', { force: true }); await answer(page)
  assert.match((await page.getAttribute('#stage', 'aria-label'))!, /^Grape, black rot leaf, on grass$/)
})
await check('the demo works from the keyboard', async page => {
  await page.locator('#mark', { hasText: 'Right' }).waitFor({ timeout: 15_000 })
  await page.focus('input[name=place]:checked'); await page.keyboard.press('ArrowRight'); await answer(page)
  assert.match((await page.getAttribute('#stage', 'aria-label'))!, /on grass$/)
})
for (const [id, title] of [['saved', 'Our sample AI, tested'], ['cheat', 'An AI we made cheat']])
  await check(`"${title}" opens within 3 seconds with the model blocked`, async page => {
    await page.click(`#${id}`)
    await page.locator('#report h1', { hasText: title }).waitFor({ timeout: 3000 })
    await says(page, /What to do next/); await says(page, /PlantVillage .* PlantDoc/)
    assert.equal(await page.locator('#report .squares').count(), 2)
    assert.equal(await page.locator('#report .photos.three img').count(), 3)
    assert.equal(await page.evaluate(() => document.activeElement?.textContent), title)
    await page.click('summary'); assert.ok(!/null|undefined|NaN/.test(await page.innerText('#report')))
    assert.equal(await page.locator('h1:visible').count(), 1)
  })
await check('the live run judges every sample photo, even before the vision model arrives', async page => {
  await page.route('https://huggingface.co/**', () => {})   // never answers
  await page.click('#live'); await page.waitForFunction(() => document.querySelectorAll('#train-wall span').length === 240, null, { timeout: 60_000 })
  assert.equal(await page.locator('#real-wall span').count(), 120)
  assert.match(await page.innerText('#real-count'), /^\d\d of 120 right$/)
})
await check('your own AI: a missing file, a wrong link and unknown classes are explained', async page => {
  const ai = (names: string[]) => page.setInputFiles('#ai', names.map(n => `public/demo/ai/${n}`)), failed = async () => {
    await page.click('text=Test it'); await page.waitForFunction(() => document.querySelector('#error')!.textContent, null, { timeout: 15_000 }); return (await error(page))!
  }
  await page.setInputFiles('#train', folder('mine', ['rust/a.jpg', 'healthy/b.jpg']))
  await ai(['model.json', 'metadata.json']); assert.match(await failed(), /weights.bin is missing/)
  await page.setInputFiles('#ai', []); await page.fill('#link', 'https://example.com/models/abc'); assert.match(await failed(), /not a Teachable Machine model/)
  await ai(['model.json', 'metadata.json', 'weights.bin']); assert.match(await failed(), /need to match your AI's class names.*Apple - apple scab/)
})
for (const width of [360, 820]) await check(`nothing is cut off at ${width} wide`, async page => {
  const fits = () => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)
  await page.locator('#mark', { hasText: 'Right' }).waitFor({ timeout: 15_000 }); assert.ok(await fits(), 'opening page')
  await page.click('#saved'); await says(page, /What to do next/); assert.ok(await fits(), 'report')
}, width)
await check('no folder chosen: says what to do', async page => {
  await page.click('text=Test it'); assert.equal(await error(page), 'Choose your training photos first.')
})
await check('loose photos: shows the shape we need', async page => {
  await page.setInputFiles('#train', folder('loose', ['a.jpg', 'b.jpg'])); await page.click('text=Test it')
  assert.match((await error(page))!, /own folder/)
})
await check('one level too high: says so', async page => {
  await page.setInputFiles('#train', folder('high', ['train/rust/a.jpg', 'train/healthy/b.jpg'])); await page.click('text=Test it')
  assert.match((await error(page))!, /one level too high/)
})
await check('model cannot be downloaded: says so in plain words', async page => {
  await page.setInputFiles('#train', folder('fine', ['rust/a.jpg', 'healthy/b.jpg'])); await page.click('text=Test it')
  await page.waitForFunction(() => document.querySelector('#error')!.textContent, null, { timeout: 15_000 })
  assert.match((await error(page))!, /internet connection/)
  assert.ok(await page.isHidden('#working'))
})
await check('zips: the same class twice, or a broken zip, is explained', async page => {
  const zip = (name: string) => { folder('zips', [name]); return join(dir, 'zips', name) }
  await page.setInputFiles('#train-zips', zip('pen-samples.zip')); await page.click('text=Test it')
  await page.locator('#error', { hasText: "Couldn't open pen-samples.zip" }).waitFor({ timeout: 3000 })
  await page.setInputFiles('#train-zips', ['pen-samples.zip', 'pen-samples (1).zip'].map(name => ({ name, mimeType: 'application/zip', buffer: ZIP }))); await page.click('text=Test it')
  await page.locator('#error', { hasText: '“pen” is in two zips' }).waitFor({ timeout: 3000 })
})
await check('leaving during a run asks first', async page => {
  await page.route('https://huggingface.co/**', () => {})   // never answers, so the run stays at its first step
  await page.setInputFiles('#train', folder('busy', ['rust/a.jpg', 'healthy/b.jpg'])); await page.click('text=Test it')
  await page.waitForSelector('#working:visible')
  const asked = page.waitForEvent('dialog', { timeout: 5000 }); page.click('text=Field Check').catch(() => {})   // the click waits for the dialog
  const dialog = await asked; assert.equal(dialog.type(), 'beforeunload'); await dialog.dismiss()
  assert.ok(await page.isVisible('#working'))
})
await browser.close(); await server.close()
process.exit(failed ? 1 : 0)
