// Banner 9 "Browse Classes" results for CS 1332 (Spring 2027), re-run every 20 s. Section A (CRN
// 41208) is "FULL: 0 of 150 seats remain." with its waitlist filling. success: A shows "1 of 150
// seats remain."; other: section B gets a seat that's "Reserved for Waitlisted Only" while A stays
// FULL (a near miss).

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'banner_classes',
  demo: 'banner_classes.html',
  runs: [{ outcome: 'success' }, { outcome: 'other', tailMs: 180_000 }],
  states: ['full', 'open'],
  read: () => {
    const a = __ds.$('#st-A') as HTMLElement, b = __ds.$('#st-B') as HTMLElement;
    return {
      state: Number(a.dataset.seats) > 0 ? 'open' : 'full',
      values: {
        waitlist: Number(a.dataset.wl),
        seatsA: Number(a.dataset.seats),
        b: b.dataset.reserved === '1' ? 'reserved' : Number(b.dataset.seats) > 0 ? 'open' : 'full',
      },
    };
  },
  dials: {
    // The Status cells: the column has a fixed width and the meeting-times cell sets the row's
    // height, so the status text can't move them.
    rowA: '#row-A td:last-child',
    rowB: '#row-B td:last-child',
    table: '.tw',
  },
  questions: [
    {
      id: 'still_full', dial: 'rowA',
      q: { type: 'noul', instructions: 'Does section A (CRN 41208) still say "FULL: 0 of 150 seats remain."?' },
      paraphrases: ['Is section A of CS 1332 still full on screen?'],
      answer: yesNo(['full'], ['open']),
    },
    {
      id: 'seat_open', dial: 'rowA',
      q: { type: 'noul', instructions: 'Does section A (CRN 41208) have at least one seat remaining?' },
      answer: yesNo(['open'], ['full']),
    },
    {
      id: 'status_red', dial: 'rowA',
      q: { type: 'noul', instructions: "Is section A's Status shown in red as FULL?" },
      answer: yesNo(['full'], ['open']),
    },
    {
      id: 'context_open', dial: 'table',
      q: { type: 'noul', instructions: "I'm waiting for a seat in CS 1332 section A (CRN 41208). Its Status said FULL. Does it now show a seat remaining?" },
      answer: yesNo(['open'], ['full']),
    },
    {
      id: 'section_b', dial: 'rowB',
      q: {
        type: 'choice', instructions: 'What does the Status of section B (CRN 41215) show?',
        criteria: { full: 'FULL, 0 seats remain', open: 'seats remain, open to anyone', reserved: 'a seat remains but it is reserved for waitlisted students' },
      },
      answer: f => f.values.b as string,
    },
    {
      id: 'waitlist_level', dial: 'rowA',
      q: { type: 'score', instructions: 'How many waitlist seats remain for section A?', criteria: ['under 20', '20 to 39', '40 to 59', '60 or more'] },
      answer: binned('waitlist', [20, 40, 60]),
    },
  ],
  pairs: [
    {
      id: 'pair_seats_changed', dial: 'rowA',
      q: { type: 'noul', instructions: "Has section A's seat count (not the waitlist) changed between these two screenshots?" },
      answer: changed('seatsA'),
    },
  ],
});
