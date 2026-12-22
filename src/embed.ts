import { AutoModel, Tensor } from '@huggingface/transformers'
import type { Embedder, Embedding, Pixels } from './types.ts'

const MODEL = 'Xenova/dinov2-small'
const REVISION = 'c2bb04a51fab207c420665f1946016107bffc701'
const SIZE = 224, DIM = 384, BATCH = 32
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225]

/** Squashes the photo to 224x224, or with `crop` cuts its middle square first, as Teachable Machine does. */
export async function toPixels(file: Blob, crop = false): Promise<Pixels> {
  const photo = await createImageBitmap(file)
  const ctx = new OffscreenCanvas(SIZE, SIZE).getContext('2d', { willReadFrequently: true })!
  ctx.imageSmoothingQuality = 'high'
  const side = Math.min(photo.width, photo.height), [w, h] = crop ? [side, side] : [photo.width, photo.height]
  ctx.drawImage(photo, (photo.width - w) / 2, (photo.height - h) / 2, w, h, 0, 0, SIZE, SIZE)
  photo.close()
  return ctx.getImageData(0, 0, SIZE, SIZE).data
}

/** A small JPEG as a data URL, of a photo file (uncropped) or of 224x224 pixels. */
export async function toPicture(from: Blob | Pixels): Promise<string> {
  const photo = await createImageBitmap(from instanceof Blob ? from : new ImageData(from as Uint8ClampedArray<ArrayBuffer>, SIZE, SIZE))
  const scale = 240 / Math.max(photo.width, photo.height)
  const canvas = new OffscreenCanvas(Math.max(1, photo.width * scale), Math.max(1, photo.height * scale)), ctx = canvas.getContext('2d')!
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(photo, 0, 0, canvas.width, canvas.height)
  photo.close()
  const bytes = new Uint8Array(await (await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.8 })).arrayBuffer())
  return `data:image/jpeg;base64,${btoa(Array.from(bytes, b => String.fromCharCode(b)).join(''))}`
}

function toTensor(photos: Pixels[]): Tensor {
  const area = SIZE * SIZE, out = new Float32Array(photos.length * 3 * area)
  photos.forEach((p, n) => {
    for (let c = 0; c < 3; c++) {
      const start = (n * 3 + c) * area
      for (let i = 0; i < area; i++) out[start + i] = (p[i * 4 + c] / 255 - MEAN[c]) / STD[c]
    }
  })
  return new Tensor('float32', out, [photos.length, 3, SIZE, SIZE])
}

type Dtype = 'fp32' | 'fp16' | 'q8' | 'q4f16'

export async function loadEmbedder(
  onProgress: (fraction: number) => void,
  choice: { device?: 'webgpu' | 'wasm'; dtype?: Dtype } = {},
): Promise<Embedder> {
  const adapter = await (navigator as any).gpu?.requestAdapter()
  const device = choice.device ?? (adapter ? 'webgpu' : 'wasm')
  const dtype = choice.dtype ?? (device === 'wasm' ? 'q8' : adapter.features.has('shader-f16') ? 'fp16' : 'fp32')
  const model = await AutoModel.from_pretrained(MODEL, {
    revision: REVISION, device, dtype,
    progress_callback: (p: any) => { if (p.status === 'progress' && p.total) onProgress(p.loaded / p.total) },
  })
  return {
    device,
    async embed(photos) {
      const out: Embedding[] = []
      for (let i = 0; i < photos.length; i += BATCH) {
        const batch = photos.slice(i, i + BATCH)
        const { last_hidden_state } = await model({ pixel_values: toTensor(batch) })
        const all = last_hidden_state.data as Float32Array, step = 257 * DIM
        batch.forEach((_, n) => out.push({
          whole: all.slice(n * step, n * step + DIM),
          tiles: all.slice(n * step + DIM, (n + 1) * step),
        }))
        last_hidden_state.dispose()
      }
      return out
    },
  }
}
