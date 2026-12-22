import '@fontsource-variable/atkinson-hyperlegible-next/wght.css'
import './style.css'
import { FolderError, prepare } from './files.ts'
import { drawReport, h, type About } from './report.ts'
import { spoken, startToy } from './toy.ts'
import type { Source } from './tm.ts'
import { fromZips, unzip } from './zip.ts'
import type { Report } from './types.ts'
import type { Job, Live } from './worker.ts'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const query = new URLSearchParams(location.search), debug: any = query.has('debug') ? (window as any).fieldCheck = {} : {}
const CREDIT = 'Photos: PlantVillage (Hughes and Salathé, CC BY-SA 3.0) for training, PlantDoc (Singh et al., CC BY 4.0) for the real world. PlantDoc’s photos were found online. We picked ones that mostly show leaves, with no caption or watermark.'
const SAMPLE: About = { sample: true, title: 'Our sample AI, tested', credit: CREDIT,
  intro: 'It learned crop diseases from single leaves on a lab bench. On lab leaves it had never seen, it got 89% right. Then we showed it 120 photos from the real world.' }
const CHEAT: About = { sample: true, title: 'An AI we made cheat', credit: `${CREDIT} We changed the training backgrounds.`,
  intro: 'We planted this one to check that Field Check works. Each disease got its own background, so the AI could learn the background and skip the leaf.' }
let worker: Worker | null = null

function show(report: Report, about: About) {
  $('intro').hidden = true; $('report').hidden = false; $('error').textContent = ''
  drawReport(report, $('report'), about)
}
const saved = (name: string, about: About) => async () => {
  const reply = await fetch(`./examples/${name}.json`).catch(() => null)
  if (!reply?.ok) return fail("Couldn't open that report. Check your internet connection.")
  show(await reply.json(), about)
}
$('saved').onclick = saved('sample', SAMPLE); $('cheat').onclick = saved('cheat', CHEAT)

const demo: Promise<{ leaves: string[]; photos: [string, number, number][] }> = fetch('./demo/demo.json').then(r => r.json())
demo.then(d => startToy(d.leaves)).catch(e => { console.error(e); $('says').textContent = 'The demo couldn’t start in this browser.' })

$('live').onclick = async () => {
  begin('Getting the sample photos')
  try {
    const [{ photos }, reply] = await Promise.all([demo, fetch('./demo/photos.bin')]), all = await reply.arrayBuffer()
    if (!reply.ok) throw new Error(`${reply.status}`)
    const files = photos.map(([path, from, to]) => Object.defineProperty(new File([all.slice(from, to)], path.split('/').pop()!, { type: 'image/jpeg' }), 'webkitRelativePath', { value: path }))
    const of = (kind: string) => files.filter(f => f.webkitRelativePath.startsWith(kind))
    run({ ...prepare(of('train/'), of('real/')), yours: { ours: new URL('./demo/ai', location.href).href } }, SAMPLE)
  } catch (e) { console.error(e); fail('Couldn’t get the sample photos. Check your internet connection, then try again.') }
}

$<HTMLFormElement>('form').onsubmit = async e => {
  e.preventDefault()
  const files = (id: string) => [...$<HTMLInputElement>(id).files!], link = $<HTMLInputElement>('link').value.trim()
  try {
    const photos = async (id: string) => [...await fromZips(files(`${id}-zips`)), ...files(id)]
    const ai = (await Promise.all(files('ai').map(f => /\.zip$/i.test(f.name) ? unzip(f) : [f]))).flat()
    const yours: Source | undefined = ai.length ? ai : link || undefined, train = await photos('train')
    if (!train.length) return fail('Choose your training photos first.')
    run({ ...prepare(train, await photos('real')), yours }, { title: yours ? 'Your AI, tested' : 'Your report' })
  } catch (e) {
    if (!(e instanceof FolderError)) throw e
    fail(e.message)
  }
}

function begin(doing: string) {
  worker?.terminate(); worker = null
  $('error').textContent = ''; $('slow').textContent = ''; $('doing').textContent = doing; $<HTMLProgressElement>('bar').value = 0
  $('intro').hidden = true; $('setup').hidden = true; $('report').hidden = true; $('wall').hidden = true; $('working').hidden = false
  for (const kind of ['real', 'train']) { $(`${kind}-wall`).replaceChildren(); $(`${kind}-count`).textContent = 'Waiting' }
  $('working').scrollIntoView({ block: 'start' })
}

function run(job: Job, about: About) {
  begin('Starting')
  const tally = { real: [0, 0], train: [0, 0] }
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  worker.onerror = () => fail('Something went wrong while starting. Reload the page and try again.')
  worker.onmessage = ({ data }) => {
    if (data.doing) {
      $<HTMLProgressElement>('bar').value = data.fraction
      if ($('doing').textContent !== data.doing) $('doing').textContent = data.doing
    }
    if (data.live) {
      $('wall').hidden = false
      for (const { picture, right, said, group, kind } of data.live as Live[]) {
        tally[kind][0] += +right; tally[kind][1]++
        $(`${kind}-wall`).append(h('span', { class: right ? 'right' : 'wrong', title: right ? spoken(group) : `Said “${spoken(said)}”. It’s ${spoken(group)}.` }, h('img', { src: picture, alt: '' })))
        $(`${kind}-count`).textContent = `${tally[kind][0]} of ${tally[kind][1]} right`
      }
    }
    if (data.slow) $('slow').textContent = 'This browser can’t use your graphics card, so this will be much slower. A few hundred photos can take half an hour or more. Keep this tab open.'
    if (data.details) debug.details = data.details
    if (data.error) fail(data.error)
    if (data.report) {
      $('working').hidden = true; $('setup').hidden = false
      debug.report = data.report
      show(data.report, about)
    }
  }
  worker.postMessage({ ...job, device: query.get('device') ?? undefined })
}

onbeforeunload = e => { if (!$('working').hidden) e.preventDefault() }   // a run would be lost

function fail(message: string) {
  $('working').hidden = true; $('setup').hidden = false; $('error').textContent = message; debug.failed = message
  if ($('report').hidden) $('intro').hidden = false
  $('error').scrollIntoView({ block: 'center' })
}
