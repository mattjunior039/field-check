/** One photo squashed to 224x224, RGBA. */
export type Pixels = Uint8ClampedArray
/** `whole` describes the photo (384 numbers); `tiles` describes its 16x16 tiles, row by row (256 * 384). */
export type Embedding = { whole: Float32Array; tiles: Float32Array }
export interface Embedder {
  device: 'webgpu' | 'wasm'
  embed(photos: Pixels[]): Promise<Embedding[]>
}
/** Average of each group's accuracy, its 95% range, the photos behind it, and what guessing would score. */
export type Score = { value: number; lo: number; hi: number; n: number; guess: number }
