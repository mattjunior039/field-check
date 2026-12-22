/** One photo squashed to 224x224, RGBA. */
export type Pixels = Uint8ClampedArray
/** `whole` describes the photo (384 numbers); `tiles` describes its 16x16 tiles, row by row (256 * 384). */
export type Embedding = { whole: Float32Array; tiles: Float32Array }
export interface Embedder {
  device: 'webgpu' | 'wasm'
  embed(photos: Pixels[]): Promise<Embedding[]>
}
/** `pixels(true)` cuts the middle square instead of squashing the photo. `picture` is a small version for the report, of the photo itself or of the pixels given. Both reject if the file can't be read. */
export type Photo = { name: string; group: number; pixels(crop?: boolean): Promise<Pixels>; picture(p?: Pixels): Promise<string> }
/** Someone's own AI. `ask` gives a group number per photo, or -1 for a class that has no folder. `answers` holds those for whole photos. */
export type YourAI = { ask(photos: Pixels[]): Promise<number[]>; answers: Map<Photo, number>; classes: number }
/** Average of each group's accuracy, its 95% range, the photos behind it, and what guessing would score. */
export type Score = { value: number; lo: number; hi: number; n: number; guess: number }
/** One photo from the swap test: as it was, on its own group's background, on another group's. `fooled`: right, then wrong. */
export type SwapExample = { group: string; from: string; pictures: string[]; fooled: boolean }
/** A change in score with its 95% range, comparing the same photos before and after. */
export type Change = { value: number; lo: number; hi: number }
/** `no-flag` means the whole range is below the cut-off. `cant-tell` means too few photos, or a range too wide to say. */
export type State = 'flag' | 'no-flag' | 'cant-tell'
export type Report = {
  yours: boolean   // scores come from the person's own AI, not our test AI
  groups: string[]; trainCount: number; realCount: number
  own: Score; real: Score | null
  background: { state: State; score: Score | null; used: number; skipped: number }
  swap: { state: State; same: Score | null; other: Score | null; drop: Change | null; example?: SwapExample }
  curve: { added: number; score: Score; gain?: Change; only?: Score }[]   // `only`: trained on just the added photos
  weakest: { group: string; value: number; examples: string[] }[]
  advice: string[]; notes: string[]; device: string; seconds: number
}
