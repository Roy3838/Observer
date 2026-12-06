// The DMV's appointment finder, refreshing itself every ~15 s: five offices, each "No appointments
// available". success: a cancellation opens a slot at Daly City ("1 appointment available · Fri,
// Nov 7 · 9:20 AM" and "Book this appointment"); fail (still_full): it never does (silence).
// While a refresh blanks the page the frame shows nothing: not labelled.

import { defineUi, seesItem } from '../lib/spec.ts';

export default defineUi({
  id: 'dmv_appointments',
  demo: 'dmv_appointments.html',
  useCases: ['dmv_slot'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['full', 'slot_open'],
  read: () => ({
    state: __ds.$('#reload-veil.on') || !__ds.$('#offices .office') ? null : __ds.$('#offices .office.open') ? 'slot_open' : 'full',
    items: { slot: __ds.box('#offices .office.open .slot') },
  }),
  dials: {
    offices: '#offices',
    daly: '#offices .office:nth-child(2)',
    top: '#offices .office:nth-child(-n+2)',
  },
  // The Daly City row grows taller when its slot opens (the list with it).
  growing: ['offices', 'daly', 'top'],
  questions: [
    {
      id: 'e2e_slot_opens', dial: 'offices', e2e: 'dmv_slot slot_opens',
      q: { type: 'noul', instructions: 'All offices currently show "No appointments available". Is there any office showing an available appointment slot instead of "No appointments available"?' },
      answer: f => f.state === 'full' ? 'no' : seesItem('slot')(f),
    },
    {
      id: 'e2e_still_full', dial: 'top', e2e: 'dmv_slot still_full',
      q: { type: 'noul', instructions: 'All locations currently show "No appointments available". Is there any available appointment slot or bookable button shown on screen instead?' },
      answer: f => f.state === 'full' ? 'no' : seesItem('slot')(f),
    },
    {
      id: 'daly_available', dial: 'daly',
      q: { type: 'noul', instructions: 'Does the Daly City office show "1 appointment available" on screen?' },
      answer: f => f.state === 'full' ? 'no' : seesItem('slot')(f),
    },
    {
      id: 'book_button', dial: 'daly',
      q: { type: 'noul', instructions: 'Is there a "Book this appointment" button on screen?' },
      answer: f => f.state === 'full' ? 'no' : seesItem('slot')(f),
    },
    {
      id: 'all_none', dial: 'offices',
      q: { type: 'noul', instructions: 'Do all the offices still say "No appointments available"?' },
      paraphrases: ['Does every office on screen still say "No appointments available"?'],
      answer: f => f.state === 'full' ? 'yes' : f.sees('slot') ? 'no' : null,
    },
  ],
});
