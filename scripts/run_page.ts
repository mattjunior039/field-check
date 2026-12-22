// Drives the real page in the installed Chrome. Run `npm run build` first.
//   node scripts/run_page.ts bench <folder> <out.json> [query]
//   node scripts/run_page.ts sample - <out.json>   (presses the page's own button)
//   node scripts/run_page.ts report <set folder holding train/ and real/> <out.json> [query] [folder with a Teachable Machine AI]
import { chromium } from '@playwright/test'
import { createServer, preview } from 'vite'
import { existsSync, writeFileSync } from 'node:fs'

const [mode, folder, out, query = '', ai] = process.argv.slice(2)
// Reports run on the built page (npm run build), which is what people get. The speed test is only in the dev server.
const server = mode === 'bench' ? await (await createServer({ logLevel: 'warn', server: { port: 0 } })).listen() : await preview({ logLevel: 'warn', preview: { port: 0 } })
const browser = await chromium.launch({ channel: 'chrome' })
try {
  const context = await browser.newContext(), page = await context.newPage(), leaks: string[] = [], hosts = new Set<string>()
  context.on('request', r => {
    hosts.add(new URL(r.url()).host)
    if (!['GET', 'HEAD'].includes(r.method()) || r.postData()) leaks.push(`${r.method()} ${r.url()}`)
  })
  page.on('console', m => m.type() === 'error' && console.error('page:', m.text()))
  page.on('pageerror', e => console.error('page error:', e.message))
  await page.goto(`${server.resolvedUrls!.local[0]}${mode === 'bench' ? 'bench.html' : ''}?debug=1&${query}`)
  const wait = (test: () => unknown) => page.waitForFunction(test, null, { timeout: query.includes('wasm') ? 3_600_000 : 280_000 })
  if (mode === 'bench') {
    await page.setInputFiles('#photos', folder)
    await wait(() => (window as any).result)
    console.log(await page.textContent('#out'))
    writeFileSync(out, JSON.stringify(await page.evaluate(() => (window as any).result)))
  } else {
    if (mode === 'sample') await page.click('#live')
    else {
    await page.setInputFiles('#train', `${folder}/train`)
    if (existsSync(`${folder}/real`)) await page.setInputFiles('#real', `${folder}/real`)
    if (ai) await page.setInputFiles('#ai', ['model.json', 'metadata.json', 'weights.bin'].map(f => `${ai}/${f}`))
    await page.click('text=Test it')
    }
    await wait(() => (window as any).fieldCheck.report || (window as any).fieldCheck.failed)
    const { report, details, failed } = await page.evaluate(() => (window as any).fieldCheck)
    if (failed) throw new Error(`the page said: ${failed}`)
    writeFileSync(out, JSON.stringify({ report, details }))
    const pc = (s: any) => s ? `${(s.value * 100).toFixed(1)}% (${(s.lo * 100).toFixed(1)}-${(s.hi * 100).toFixed(1)})` : 'none'
    console.log(`${folder}: ${report.groups.length} groups, ${report.trainCount}+${report.realCount} photos, ${report.seconds.toFixed(0)} s on ${report.device}`)
    console.log(`  own ${pc(report.own)}  real ${pc(report.real)}  guess ${(report.own.guess * 100).toFixed(1)}%`)
    console.log(`  background ${report.background.state} ${pc(report.background.score)} used ${report.background.used} skipped ${report.background.skipped}`)
    console.log(`  swap ${report.swap.state} same ${pc(report.swap.same)} other ${pc(report.swap.other)} drop ${pc(report.swap.drop)}`)
    console.log(`  curve ${report.curve.map((c: any) => `+${c.added}: ${pc(c.score)}`).join('  ')}`)
    for (const n of report.notes) console.log(`  note: ${n}`)
  }
  console.log('  downloaded from:', [...hosts].join(', '))
  if (leaks.length) throw new Error(`requests that send data: ${leaks.join('; ')}`)
} finally { await browser.close(); await server.close() }
