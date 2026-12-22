/** One photo squashed to 224x224, RGBA. */
export type Pixels = Uint8ClampedArray
/** `whole` describes the photo (384 numbers); `tiles` describes its 16x16 tiles, row by row (256 * 384). */
export type Embedding = { whole: Float32Array; tiles: Float32Array }
export interface Embedder {
  device: 'webgpu' | 'wasm'
  embed(photos: Pixels[]): Promise<Embedding[]>
}
/** `picture` is a small version for the report. Both functions reject if the file can't be read. */
export type Photo = { name: string; group: number; pixels(): Promise<Pixels>; picture(): Promise<string> }
/** Average of each group's accuracy, its 95% range, the photos behind it, and what guessing would score. */
export type Score = { value: number; lo: number; hi: number; n: number; guess: number }
export type State = 'flag' | 'no-flag' | 'cant-tell'
export type Report = {
  groups: string[]; trainCount: number; realCount: number
  own: Score; real: Score | null
  background: { state: State; score: Score | null; used: number; skipped: number }
  swap: { state: State; same: Score | null; other: Score | null; drop: { value: number; lo: number; hi: number } | null }
  curve: { added: number; score: Score }[]
  weakest: { group: string; value: number; examples: string[] }[]
  advice: string[]; notes: string[]; device: string; seconds: number
}
