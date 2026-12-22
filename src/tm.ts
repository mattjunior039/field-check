import { io, setBackend, ready, tensor4d, tidy, type Tensor2D } from '@tensorflow/tfjs-core'
import '@tensorflow/tfjs-backend-cpu'
import '@tensorflow/tfjs-backend-webgl'
import { loadLayersModel } from '@tensorflow/tfjs-layers'
import { FolderError } from './files.ts'
import type { Pixels } from './types.ts'

const SIZE = 224, BATCH = 16
export type Answer = { best: number; sure: number }
export type Classifier = { labels: string[]; answer(photos: Pixels[]): Promise<Answer[]> }
/** Teachable Machine's three exported files, the link it gives when you upload a model, or our own sample at `ours`. */
export type Source = File[] | string | { ours: string }

const WHERE = 'In Teachable Machine, choose Export Model, then TensorFlow.js.'

/** A reader for the three files, wherever they are. */
function open(from: Source): (name: string) => Promise<Blob> {
  if (Array.isArray(from)) return async name => {
    const file = from.find(f => f.name === name) ?? (name.endsWith('.bin') ? from.find(f => f.name.endsWith('.bin')) : undefined)
    if (!file) throw new FolderError(`${name} is missing. Choose all three files: model.json, metadata.json and the one ending in .bin. ${WHERE}`)
    return file
  }
  const link = typeof from !== 'string' ? from.ours : /^https:\/\/teachablemachine\.withgoogle\.com\/models\/[\w-]+/.exec(from.trim())?.[0]
  if (!link) throw new FolderError('That link is not a Teachable Machine model. It should start with https://teachablemachine.withgoogle.com/models/')
  return async name => {
    const reply = await fetch(`${link}/${name}`).catch(() => null)
    if (!reply?.ok) throw new FolderError("Couldn't get your AI from that link. Check the link and your internet connection.")
    return reply.blob()
  }
}

export async function loadTeachableMachine(from: Source): Promise<Classifier> {
  const read = open(from), json = async (name: string) => { try { return JSON.parse(await (await read(name)).text()) } catch (e) {
    if (e instanceof FolderError) throw e
    throw new FolderError(`Couldn't read ${name}. ${WHERE}`)
  } }
  const [meta, model] = [await json('metadata.json'), await json('model.json')]
  if (!Array.isArray(meta.labels) || !model.modelTopology || !model.weightsManifest) throw new FolderError(`Those files are not a Teachable Machine image model. ${WHERE}`)
  if ((meta.imageSize ?? SIZE) !== SIZE || meta.grayscale) throw new FolderError('This only works with standard image models from Teachable Machine, not the small "embedded" kind.')
  const path = model.weightsManifest[0]?.paths?.[0]
  const weights = await (await read(typeof path === 'string' ? path.split('/').pop()! : 'weights.bin')).arrayBuffer()
  if (!await setBackend('webgl').catch(() => false)) await setBackend('cpu')
  await ready()
  const net = await loadLayersModel({
    load: async () => ({ modelTopology: model.modelTopology, weightSpecs: model.weightsManifest.flatMap((g: io.WeightsManifestConfig[number]) => g.weights), weightData: weights }),
  }).catch(e => { console.error(e); throw new FolderError(`Couldn't open that AI. ${WHERE}`) })
  return {
    labels: meta.labels,
    async answer(photos) {
      const out: Answer[] = []
      for (let i = 0; i < photos.length; i += BATCH) {
        const batch = photos.slice(i, i + BATCH), input = new Float32Array(batch.length * SIZE * SIZE * 3)
        batch.forEach((p, n) => { for (let q = 0, at = n * SIZE * SIZE * 3; q < p.length; q += 4) for (let c = 0; c < 3; c++) input[at++] = p[q + c] / 127.5 - 1 })
        const said = tidy(() => net.predict(tensor4d(input, [batch.length, SIZE, SIZE, 3])) as Tensor2D), values = await said.data()
        said.dispose()
        const k = meta.labels.length
        batch.forEach((_, n) => { const row = values.subarray(n * k, (n + 1) * k), best = row.indexOf(Math.max(...row)); out.push({ best, sure: row[best] }) })
      }
      return out
    },
  }
}
