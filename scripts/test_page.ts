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

for (const [button, title] of [['Try the crop example', 'Crop example'], ['See a cheating AI', 'A cheating AI']])
  await check(`"${button}" draws a report within 3 seconds with the model blocked`, async page => {
    await page.click(`text=${button}`)
    await page.locator('#report h1', { hasText: title }).waitFor({ timeout: 3000 })
    await says(page, /What to do next/); await says(page, /PlantVillage .* PlantDoc/)
    assert.equal(await page.locator('#report .squares').count(), 2)
    assert.equal(await page.locator('#report .photos.three img').count(), 3)
    assert.ok(!/null|undefined|NaN/.test(await page.innerText('#report')))
  })
await check('the cheating example says we planted it', async page => { await page.click('text=See a cheating AI'); await says(page, /We planted this one/) })
await check('both examples stay one click away from each other', async page => {
  await page.click('text=Try the crop example'); await says(page, /What to do next/)
  await page.click('text=See a cheating AI'); await says(page, /We planted this one/)
  assert.equal(await page.locator('h1:visible').count(), 1)
})
await check('works from the keyboard, and the report takes focus', async page => {
  await page.focus('#crops'); await page.keyboard.press('Enter')
  await page.waitForFunction(() => document.activeElement?.textContent === 'Crop example', null, { timeout: 3000 })
})
await check('nothing is cut off on a phone', async page => {
  await page.click('text=Try the crop example'); await says(page, /What to do next/)
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
}, 360)
await check('no folder chosen: says what to do', async page => {
  await page.click('text=Check my photos'); assert.equal(await error(page), 'Choose your training photos first.')
})
await check('loose photos: shows the shape we need', async page => {
  await page.setInputFiles('#train', folder('loose', ['a.jpg', 'b.jpg'])); await page.click('text=Check my photos')
  assert.match((await error(page))!, /own folder/)
})
await check('one level too high: says so', async page => {
  await page.setInputFiles('#train', folder('high', ['train/rust/a.jpg', 'train/healthy/b.jpg'])); await page.click('text=Check my photos')
  assert.match((await error(page))!, /one level too high/)
})
await check('model cannot be downloaded: says so in plain words', async page => {
  await page.setInputFiles('#train', folder('fine', ['rust/a.jpg', 'healthy/b.jpg'])); await page.click('text=Check my photos')
  await page.waitForFunction(() => document.querySelector('#error')!.textContent, null, { timeout: 15_000 })
  assert.match((await error(page))!, /internet connection/)
  assert.ok(await page.isHidden('#working'))
})
await check('leaving during a run asks first', async page => {
  await page.route('https://huggingface.co/**', () => {})   // never answers, so the run stays at its first step
  await page.setInputFiles('#train', folder('busy', ['rust/a.jpg', 'healthy/b.jpg'])); await page.click('text=Check my photos')
  await page.waitForSelector('#working:visible')
  const asked = page.waitForEvent('dialog', { timeout: 5000 }); page.click('text=Field Check').catch(() => {})   // the click waits for the dialog
  const dialog = await asked; assert.equal(dialog.type(), 'beforeunload'); await dialog.dismiss()
  assert.ok(await page.isVisible('#working'))
})
await browser.close(); await server.close()
process.exit(failed ? 1 : 0)
