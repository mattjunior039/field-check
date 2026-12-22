import '@fontsource-variable/atkinson-hyperlegible-next/wght.css'
import './style.css'
import { FolderError, prepare } from './files.ts'
import { drawReport, sheet, type About } from './report.ts'
import type { Report } from './types.ts'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const query = new URLSearchParams(location.search), debug: any = query.has('debug') ? (window as any).fieldCheck = {} : {}
const CREDIT = 'Photos: PlantVillage (Hughes and Salathé, CC BY-SA 3.0) for training, PlantDoc (Singh et al., CC BY 4.0) for the real world.'
const EXAMPLES: Record<string, About> = {
  crops: { title: 'Crop example', credit: CREDIT,
    intro: 'Can an AI tell crop diseases apart from a photo of a leaf? It learned from single leaves on a lab bench. The real-world photos were found online.' },
  cheat: { title: 'A cheating AI', credit: `${CREDIT} We changed the training backgrounds.`,
    intro: 'We planted this one. Each disease got its own background, so an AI can learn the background and skip the leaf. Its score on its own photos looks better than ever.' },
}
let worker: Worker | null = null

function show(report: Report, about: About) {
  $('intro').hidden = true; $('report').hidden = false
  drawReport(report, $('report'), about)
}

const example = async (name: string): Promise<Report> => (await fetch(`./examples/${name}.json`)).json()
for (const name of ['crops', 'cheat']) $(name).onclick = async () => show(await example(name), EXAMPLES[name])
example('crops').then(r => {
  const sheets = document.createElement('div')
  sheets.className = 'sheets'
  sheets.append(sheet(r.own, 'lab', 'on lab photos, like the ones this crop-disease AI learned from'), sheet(r.real!, 'field', 'on photos from the real world'))
  $('hero').append(sheets)
})

$<HTMLFormElement>('form').onsubmit = e => {
  e.preventDefault()
  worker?.terminate()
  $('error').textContent = ''
  const files = (id: string) => [...$<HTMLInputElement>(id).files!]
  if (!files('train').length) return fail('Choose your training photos first.')
  let photos
  try { photos = prepare(files('train'), files('real')) } catch (e) {
    if (!(e instanceof FolderError)) throw e
    return fail(e.message)
  }
  $('working').hidden = false; $('slow').textContent = ''
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  worker.onerror = () => fail('Something went wrong while starting. Reload the page and try again.')
  worker.onmessage = ({ data }) => {
    if (data.doing) {
      $<HTMLProgressElement>('bar').value = data.fraction
      if ($('doing').textContent !== data.doing) $('doing').textContent = data.doing
    }
    if (data.slow) $('slow').textContent = 'This browser can’t use your graphics card, so this will be much slower. A few hundred photos can take half an hour or more. Keep this tab open.'
    if (data.details) debug.details = data.details
    if (data.error) fail(data.error)
    if (data.report) {
      $('working').hidden = true
      debug.report = data.report
      show(data.report, { title: 'Your report' })
    }
  }
  worker.postMessage({ ...photos, device: query.get('device') ?? undefined })
}

onbeforeunload = e => { if (!$('working').hidden) e.preventDefault() }   // a run would be lost

function fail(message: string) {
  $('working').hidden = true; $('error').textContent = message; debug.failed = message
}
