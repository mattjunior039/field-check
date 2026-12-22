// Saves the page's two finished reports. Both come from the real page: the first by pressing its own button.
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
mkdirSync('public/examples', { recursive: true })
for (const [name, args] of [['sample', ['sample', '-', 'out/sample.json']], ['cheat', ['report', 'sets/demo', 'out/demo.json', '', 'sets/ai/1_cheat']]] as const) {
  execFileSync('node', ['scripts/run_page.ts', ...args], { stdio: 'inherit' })
  writeFileSync(`public/examples/${name}.json`, JSON.stringify(JSON.parse(readFileSync(args[2], 'utf8')).report))
}
