import { FolderError, prepare } from './files.ts'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const query = new URLSearchParams(location.search), debug: any = query.has('debug') ? (window as any).fieldCheck = {} : {}
let worker: Worker | null = null

$<HTMLFormElement>('form').onsubmit = e => {
  e.preventDefault()
  worker?.terminate()
  $('error').textContent = ''; $('report').textContent = ''
  const files = (id: string) => [...$<HTMLInputElement>(id).files!]
  let photos
  try { photos = prepare(files('train'), files('real')) } catch (e) {
    if (!(e instanceof FolderError)) throw e
    return fail(e.message)
  }
  $('working').hidden = false
  worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  worker.onerror = () => fail('Something went wrong while starting. Please reload the page and try again.')
  worker.onmessage = ({ data }) => {
    if (data.doing) { $<HTMLProgressElement>('bar').value = data.fraction; $('doing').textContent = data.doing }
    if (data.details) debug.details = data.details
    if (data.error) fail(data.error)
    if (data.report) {
      $('working').hidden = true
      $('report').textContent = JSON.stringify({ ...data.report, weakest: undefined }, null, 1)
      debug.report = data.report
    }
  }
  worker.postMessage({ ...photos, device: query.get('device') ?? undefined })
}

function fail(message: string) {
  $('working').hidden = true; $('error').textContent = message; debug.failed = message
}
