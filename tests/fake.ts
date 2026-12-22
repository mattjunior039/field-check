import type { Embedder, Photo, Pixels } from '../src/types.ts'

export const SIZE = 224 * 224 * 4
/** Describes a photo by 384 of its own bytes starting at `from`, and each tile by the pixels at that tile's top-left corner. */
export const fake = (device: 'webgpu' | 'wasm' = 'webgpu', from = 0): Embedder => ({
  device,
  async embed(photos) {
    return photos.map(p => {
      const tiles = new Float32Array(256 * 384)
      for (let t = 0; t < 256; t++) for (let j = 0; j < 384; j++)
        tiles[t * 384 + j] = p[((t >> 4) * 14 * 224 + (t & 15) * 14) * 4 + j % 3] / 255 - 0.5
      return { whole: Float32Array.from(p.subarray(from, from + 384), v => v / 255), tiles }
    })
  },
})
/** A photo whose first 384 bytes are `code`. */
export const photo = (name: string, group: number, code: ArrayLike<number>): Photo => ({
  name, group,
  async pixels() { const p: Pixels = new Uint8ClampedArray(SIZE); p.set(code); return p },
  async picture(p) { return p ? `made:${name}` : `pic:${name}` },
})
export const broken = (name: string, group: number): Photo =>
  ({ name, group, pixels: () => Promise.reject(new Error('bad file')), picture: () => Promise.reject(new Error('bad file')) })

type Colour = [number, number, number]
/** Offset of a pixel in the middle of a scene's subject, for a fake AI that looks only at the subject. */
export const MIDDLE = (112 * 224 + 72) * 4
/** A subject (tiles 5 to 10 in both directions) on a plain background. Without a subject it is background all over. */
export const scene = (name: string, group: number, background: Colour, subject: Colour | null): Photo => ({
  name, group,
  async pixels() {
    const p: Pixels = new Uint8ClampedArray(SIZE)
    for (let i = 0; i < 224 * 224; i++) {
      const row = i / 224 / 14 | 0, col = (i % 224) / 14 | 0
      p.set(subject && row >= 5 && row < 11 && col >= 5 && col < 11 ? subject : background, i * 4)
    }
    return p
  },
  async picture(p) { return p ? `made:${p[0]}` : `pic:${name}` },
})
