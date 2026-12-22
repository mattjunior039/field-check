// Saves the page's two example reports from the last `npm run checks`, so they always come from the real page.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
mkdirSync('public/examples', { recursive: true })
for (const name of ['crops', 'cheat']) writeFileSync(`public/examples/${name}.json`, JSON.stringify(JSON.parse(readFileSync(`out/${name}.json`, 'utf8')).report))
