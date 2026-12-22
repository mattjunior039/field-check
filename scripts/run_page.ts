// Drives the real page in the installed Chrome. usage: node scripts/run_page.ts bench <folder> <out.json> [query]
import { chromium } from '@playwright/test'
import { createServer } from 'vite'
import { writeFileSync } from 'node:fs'

const [mode, folder, out, query = ''] = process.argv.slice(2)
if (mode !== 'bench') throw new Error(`unknown mode ${mode}`)
const server = await (await createServer({ logLevel: 'warn', server: { port: 0 } })).listen()
const browser = await chromium.launch({ channel: 'chrome', headless: false })
try {
  const page = await browser.newPage()
  page.on('console', m => m.type() === 'error' && console.error('page:', m.text()))
  page.on('pageerror', e => console.error('page error:', e.message))
  await page.goto(`${server.resolvedUrls!.local[0]}bench.html?${query}`)
  await page.setInputFiles('#photos', folder)
  await page.waitForFunction(() => (window as any).result, null, { timeout: 280_000 })
  console.log(await page.textContent('#out'))
  writeFileSync(out, JSON.stringify(await page.evaluate(() => (window as any).result)))
} finally { await browser.close(); await server.close() }
