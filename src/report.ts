import { percent, points } from './advice.ts'
import { count } from './files.ts'
import type { Report, Score, State } from './types.ts'

type Child = Node | string | null | false | undefined
export function h(tag: string, attrs: Record<string, string> = {}, ...children: Child[]): HTMLElement {
  const el = document.createElement(tag)
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v)
  el.append(...children.filter((c): c is Node | string => !!c))
  return el
}
const p = (text: string, cls = '') => h('p', cls ? { class: cls } : {}, text)
const whole = (n: number) => Math.round(n * 100)
const range = (s: { lo: number; hi: number }) => `Likely between ${percent(s.lo)} and ${percent(s.hi)}`

/** A sheet of 100 squares, one filled for each photo in 100 the test AI gets right. */
export function sheet(s: Score, kind: 'lab' | 'field', caption: string): HTMLElement {
  const right = whole(s.value)
  return h('figure', { class: `sheet ${kind}` },
    h('div', { class: 'squares', 'aria-hidden': 'true' }, ...Array.from({ length: 100 }, (_, i) => h('i', i < right ? { class: 'on' } : {}))),
    h('figcaption', {}, h('strong', {}, `${right} in 100 right`), h('span', {}, caption), h('small', {}, `${range(s)}, from ${count(s.n)}`)))
}

/** One score on a 0 to 100% line, with its range and a tick where guessing would land. */
function track(label: string, s: Score, kind: 'lab' | 'field'): HTMLElement {
  const at = (n: number) => `${(Math.min(1, Math.max(0, n)) * 100).toFixed(1)}%`
  return h('div', { class: `track ${kind}` },
    h('span', { class: 'label' }, label),
    h('span', { class: 'line', 'aria-hidden': 'true' },
      h('i', { class: 'range', style: `left:${at(s.lo)};right:${at(1 - s.hi)}` }),
      h('i', { class: 'guess', style: `left:${at(s.guess)}` }),
      h('i', { class: 'dot', style: `left:${at(s.value)}` })),
    h('span', { class: 'value' }, h('strong', {}, percent(s.value)), h('small', {}, `${percent(s.lo)} to ${percent(s.hi)}`)))
}
const key = (guess: number) => p(`The short upright line marks guessing: ${percent(guess)}. The shaded band is the likely range.`, 'key')

const VERDICT: Record<State, string> = { flag: 'Warning', 'no-flag': 'No warning', 'cant-tell': "Can't tell" }
const section = (title: string, state: State | null, ...children: Child[]) => h('section', {},
  h('header', {}, h('h2', {}, title), state && h('span', { class: `verdict ${state}` }, VERDICT[state])), ...children)
const tooFew = (used: number) => `Can't tell: too few photos with a clear background. This needs at least 50 across two or more groups, and we could use ${used}.`

export type About = { title: string; intro?: string; credit?: string }

export function drawReport(r: Report, el: HTMLElement, about: About): void {
  const { background: b, swap: w } = r, first = r.curve[0], last = r.curve.at(-1)
  const heading = h('h1', { tabindex: '-1' }, about.title)
  el.replaceChildren(...[
    heading,
    about.intro ? p(about.intro, 'lead') : null,
    h('div', { class: 'sheets' },
      sheet(r.own, 'lab', 'on photos like the ones it learned from'),
      r.real ? sheet(r.real, 'field', 'on real-world photos')
        : h('div', { class: 'missing' }, h('strong', {}, 'No real-world score yet'), p('Add a folder of real-world photos to see how the score holds up outside.'))),
    p(`This is a test AI we trained on ${about.credit ? 'these' : 'your'} photos, not ${about.credit ? 'an AI anyone uses' : 'the AI you already have'}. It sorts photos into ${count(r.groups.length, 'group')}, so guessing would get ${whole(r.own.guess)} in 100.`, 'plain'),
    h('div', { class: 'next' }, h('h2', {}, 'What to do next'), h('ul', {}, ...r.advice.map(a => h('li', {}, a)))),

    section('Does the background give away the answer?', b.state,
      b.score ? h('div', {},
        p(`We cut a square of background with no subject in it from ${count(b.used)}, and trained the test AI on those squares alone. It should do no better than guessing. ${{
          flag: 'It does much better.', 'no-flag': 'It does about as well as guessing, which is what you want.',
          'cant-tell': "The likely range is too wide to say whether it does. More photos would narrow it." }[b.state]}`),
        track('Background only', b.score, 'lab'), key(b.score.guess)) : p(tooFew(b.used)),
      b.skipped > 0 && p(`${count(b.skipped)} had no clear background around a subject in the middle, so we left ${b.skipped === 1 ? 'it' : 'them'} out of this test and the next.`, 'plain')),

    section('Does the test AI use it?', w.state,
      w.drop ? h('div', {},
        p('We moved each subject onto new backgrounds. If the AI only looks at the subject, it shouldn’t matter which group a background came from.'),
        w.example && h('div', { class: 'photos three' }, ...w.example.pictures.map((src, i) => h('figure', {},
          h('img', { src, alt: '' }), h('figcaption', {}, ['Original', 'Background from the same group', `Background from “${w.example!.from}”`][i])))),
        w.example && p(w.example.fooled ? `“${w.example.group}”. We picked a photo where the last background changed a right answer to a wrong one.`
          : `“${w.example.group}”. No background we tried turned a right answer into a wrong one in the photos we looked through.`, 'key'),
        track('Same group’s backgrounds', w.same!, 'lab'), track('Other groups’ backgrounds', w.other!, 'lab'),
        p({ flag: `This test AI leaned on the background. Its score fell by ${points(w.drop.value)} when backgrounds came from other groups (likely between ${whole(w.drop.lo)} and ${whole(w.drop.hi)}). Yours may lean on it more.`,
          'no-flag': `This test AI didn’t rely on it; yours still might. The score changed by ${points(w.drop.value)}.`,
          'cant-tell': `We can’t rule it out. The score changed by ${points(w.drop.value)}, but the likely fall is anywhere from ${whole(w.drop.lo)} to ${whole(w.drop.hi)} points. More photos would narrow it.`,
        }[w.state], 'result')) : p(tooFew(b.used))),

    r.curve.length > 1 ? section('Would more real photos help?', null,
      p(`We added a few real-world photos per group to the training photos and scored the test AI on different real-world photos.`),
      ...r.curve.map(c => track(c.added ? `${c.added} added per group` : 'None added', c.score, 'field')), key(first!.score.guess),
      p(`With ${last!.added} added per group, the score went from ${percent(first!.score.value)} to ${percent(last!.score.value)}.${last!.gain && last!.gain.lo <= 0 ? ' That could be luck: there are too few photos to be sure.' : ''}`, 'result')) : null,

    r.weakest.length ? section('Where it does worst', null, p(`Groups with the lowest scores on ${r.real ? 'real-world photos' : 'your photos'}, and photos it got wrong.`),
      ...r.weakest.map(g => h('div', { class: 'weak' }, h('p', {}, h('strong', {}, g.group), ` ${percent(g.value)} right`),
        h('div', { class: 'photos wrong' }, ...g.examples.map(src => h('img', { src, alt: `A ${g.group} photo it got wrong` })))))) : null,

    r.notes.length ? section('About this run', null, h('ul', { class: 'notes' }, ...r.notes.map(n => h('li', {}, n)))) : null,
    about.credit ? p(about.credit, 'plain') : null,
  ].filter(c => c !== null))
  heading.focus({ preventScroll: true }); el.scrollIntoView()
}
