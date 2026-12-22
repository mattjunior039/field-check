import { dropPoints, luck, percent } from './advice.ts'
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

/** A sheet of 100 squares, one filled for each photo in 100 the AI gets right. */
export function sheet(s: Score, kind: 'lab' | 'field', caption: string): HTMLElement {
  const right = whole(s.value)
  return h('figure', { class: `sheet ${kind}` },
    h('div', { class: 'squares', 'aria-hidden': 'true' }, ...Array.from({ length: 100 }, (_, i) => h('i', i < right ? { class: 'on' } : {}))),
    h('figcaption', {}, h('strong', {}, `${right} in 100 right`), h('span', {}, caption), h('small', {}, `Likely ${percent(s.lo)} to ${percent(s.hi)}, from ${count(s.n)}`)))
}

/** One score on a 0 to 100% line, with its range and a tick where guessing would land. */
function track(label: string, s: Score, kind: 'lab' | 'field', digits = 0): HTMLElement {
  const at = (n: number) => `${(Math.min(1, Math.max(0, n)) * 100).toFixed(1)}%`
  return h('div', { class: `track ${kind}` },
    h('span', { class: 'label' }, label),
    h('span', { class: 'line', 'aria-hidden': 'true' },
      h('i', { class: 'range', style: `left:${at(s.lo)};right:${at(1 - s.hi)}` }),
      h('i', { class: 'guess', style: `left:${at(s.guess)}` }),
      h('i', { class: 'dot', style: `left:${at(s.value)}` })),
    h('span', { class: 'value' }, h('strong', {}, `${(s.value * 100).toFixed(digits)}%`), h('small', {}, `${percent(s.lo)} to ${percent(s.hi)}`)))
}

const VERDICT: Record<State, string> = { flag: 'Warning', 'no-flag': 'No warning', 'cant-tell': "Can't tell" }
const section = (title: string, state: State | null, ...children: Child[]) => h('section', {},
  h('header', {}, h('h2', {}, title), state && h('span', { class: `verdict ${state}` }, VERDICT[state])), ...children)
const tooFew = (used: number) => p(`Can't tell: too few photos with a clear background. This needs at least 50 across two or more groups, and we could use ${used}.`)

/** `sample`: the photos and the AI are ours, not the reader's. */
export type About = { title: string; intro?: string; credit?: string; sample?: boolean }

export function drawReport(r: Report, el: HTMLElement, about: About): void {
  const { background: b, swap: w } = r, first = r.curve[0], last = r.curve.at(-1), who = r.yours ? (about.sample ? 'this AI' : 'your AI') : 'the test AI', Who = who[0].toUpperCase() + who.slice(1)
  const heading = h('h1', { tabindex: '-1' }, about.title)
  el.replaceChildren(...[
    heading,
    about.intro ? p(about.intro, 'lead') : null,
    h('div', { class: 'top' }, h('div', { class: 'sheets' },
      sheet(r.own, 'lab', r.yours ? 'on the photos it was trained with, which flatters it' : 'on photos like the ones it learned from'),
      r.real ? sheet(r.real, 'field', 'on real-world photos')
        : h('div', { class: 'missing' }, h('strong', {}, 'No real-world score yet'), p('Add a folder of real-world photos to see how the score holds up outside.'))),
    p(r.yours ? `Guessing would get ${whole(r.own.guess)} in 100.`
      : `This is a test AI we trained on ${about.sample ? 'these' : 'your'} photos, not ${about.sample ? 'an AI anyone uses' : 'the AI you already have'}. Guessing would get ${whole(r.own.guess)} in 100.`, 'plain'),
    h('div', { class: 'next' }, h('h2', {}, 'What to do next'), h('ul', {}, ...r.advice.map(a => h('li', {}, a))))),

    section(`Does ${who} look at the background?`, w.state,
      w.drop ? h('div', {},
        p(`We moved each subject onto other backgrounds. ${Who} should give the same answer every time.`),
        w.example && h('div', { class: 'photos three' }, ...w.example.pictures.map((src, i) => h('figure', {},
          h('img', { src, alt: '' }), h('figcaption', {}, ['Original', 'Background from the same group', `Background from “${w.example!.from}”`][i])))),
        w.example && p(w.example.fooled ? `“${w.example.group}”. We picked a photo where the last background turned a right answer into a wrong one.`
          : `“${w.example.group}”. No background we tried turned a right answer into a wrong one in the photos we looked through.`, 'key'),
        track('Same group’s backgrounds', w.same!, 'lab', 1), track('Other groups’ backgrounds', w.other!, 'lab', 1),
        p({ flag: `${Who} leans on the background. Its score fell ${dropPoints(r)} when backgrounds came from other groups (likely ${whole(w.drop.lo)} to ${whole(w.drop.hi)}).${r.yours ? '' : ' Yours may lean on it more.'}`,
          'no-flag': r.yours ? `${Who} kept its answers when we swapped backgrounds. The score changed by ${dropPoints(r)}.` : `This test AI didn’t rely on it; yours still might. The score changed by ${dropPoints(r)}.`,
          'cant-tell': `We can’t rule it out. The score changed by ${dropPoints(r)}, but the likely fall is anywhere from ${whole(w.drop.lo)} to ${whole(w.drop.hi)} points. More photos would narrow it.`,
        }[w.state], 'result')) : tooFew(b.used)),

    r.curve.length > 1 ? section('What would real-world photos change?', null,
      p('We trained quick test AIs with a few real-world photos per group, and scored them on other real-world photos.'),
      track(`All ${r.trainCount.toLocaleString('en')} training photos`, first!.score, 'lab'),
      track(`Those plus ${last!.added} real per group`, last!.score, 'field'),
      last!.only ? track(`Only the ${last!.added} real per group`, last!.only, 'field') : null,
      p(`The upright line marks guessing: ${percent(first!.score.guess)}. The shaded band is the likely range.${r.yours && r.own.guess < first!.score.guess ? ` Don’t compare these with the scores at the top: ${who} picks from ${Math.round(1 / r.own.guess)} classes, these from only ${r.groups.length}, which is easier.` : ''}`, 'key'),
      last!.gain && luck(last!.gain) ? p(luck(last!.gain)!, 'result') : null) : null,

    h('details', {}, h('summary', {}, 'Show the other tests'),
      section('Does the background give away the answer?', b.state,
        b.score ? h('div', {},
          p(`We cut a square of background with no subject in it from ${count(b.used)}, and trained a test AI on those squares alone. It should do no better than guessing. ${{
            flag: 'It does much better.', 'no-flag': 'It does about as well as guessing, which is what you want.',
            'cant-tell': 'The likely range is too wide to say whether it does. More photos would narrow it.' }[b.state]}`),
          track('Background only', b.score, 'lab')) : tooFew(b.used),
        b.skipped > 0 && p(`${count(b.skipped)} had no clear background around a subject in the middle, so we left ${b.skipped === 1 ? 'it' : 'them'} out of the background tests.`, 'plain')),
      r.weakest.length ? section('Where it does worst', null, p(`Groups with the lowest scores on ${r.real ? 'real-world photos' : 'your photos'}, and photos it got wrong.`),
        ...r.weakest.map(g => h('div', { class: 'weak' }, h('p', {}, h('strong', {}, g.group), ` ${percent(g.value)} right`),
          h('div', { class: 'photos wrong' }, ...g.examples.map(src => h('img', { src, alt: `A ${g.group} photo it got wrong` })))))) : null,
      r.notes.length ? section('About this run', null, h('ul', { class: 'notes' }, ...r.notes.map(n => h('li', {}, n)))) : null),
    about.credit ? p(about.credit, 'plain') : null,
  ].filter(c => c !== null))
  heading.focus({ preventScroll: true }); el.scrollIntoView()
}
