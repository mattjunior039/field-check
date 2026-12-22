import type { Embedder, Photo, Pixels } from '../src/types.ts'

export const SIZE = 224 * 224 * 4
/** Describes a photo by its own first 384 bytes, and each tile by the pixels at that tile's top-left corner. */
export const fake = (device: 'webgpu' | 'wasm' = 'webgpu'): Embedder => ({
  device,
  async embed(photos) {
    return photos.map(p => {
      const tiles = new Float32Array(256 * 384)
      for (let t = 0; t < 256; t++) for (let j = 0; j < 384; j++)
        tiles[t * 384 + j] = p[((t >> 4) * 14 * 224 + (t & 15) * 14) * 4 + j % 3] / 255 - 0.5
      return { whole: Float32Array.from(p.subarray(0, 384), v => v / 255), tiles }
    })
  },
})
/** A photo whose first 384 bytes are `code`. */
export const photo = (name: string, group: number, code: ArrayLike<number>): Photo => ({
  name, group,
  async pixels() { const p: Pixels = new Uint8ClampedArray(SIZE); p.set(code); return p },
  async picture() { return `pic:${name}` },
})
export const broken = (name: string, group: number): Photo =>
  ({ name, group, pixels: () => Promise.reject(new Error('bad file')), picture: () => Promise.reject(new Error('bad file')) })
