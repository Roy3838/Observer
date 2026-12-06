// The Valorant client in a competitive queue: a red "FINDING MATCH" bar near the bottom with ELAPSED
// counting up. Along the way a party invite toast and a "queue times are longer than usual" notice
// pop up (neither is the match). success: MATCH FOUND fills the screen, then agent select; fail: a
// MATCHMAKING ERROR box drops you out of the queue (the bar still shows dimly behind it).

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'valorant_queue',
  demo: 'valorant_queue.html',
  useCases: ['valorant_match'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['queue', 'found', 'select', 'error'],
  read: () => ({
    state: __ds.$('#select.show') ? 'select' : __ds.$('#found.show') ? 'found' : __ds.$('#err.show') ? 'error' : 'queue',
    items: { band: __ds.box('#found.show .band'), error: __ds.box('#err.show .box') },
  }),
  dials: {
    queue: '.queue',
    bar: '.queue .bar',
    // The whole client: MATCH FOUND is a band across the middle of the screen.
    screen: '.top, .queue',
    // The MATCHMAKING ERROR box, a modal only on the error run: a crop around where it opens.
    err: '#err.show .box',
  },
  questions: [
    {
      id: 'e2e_finding_match', dial: 'bar', e2e: 'valorant_match match_found',
      q: { type: 'noul', instructions: 'Is there a FINDING MATCH indicator on screen?' },
      // Behind the error box the bar is still there, dimmed: either answer is defensible.
      answer: f => f.state === 'error' ? null : f.state === 'queue' ? 'yes' : 'no',
    },
    {
      id: 'still_queue', dial: 'queue',
      q: { type: 'noul', instructions: 'Is the queue still searching, with the "ELAPSED" timer under the red "Finding match" bar?' },
      paraphrases: ['Is Valorant still looking for a match?', 'Is "Finding match" still showing on screen, with the elapsed timer?'],
      answer: f => f.state === 'error' ? null : yesNo(['queue'], ['found', 'select'])(f),
    },
    {
      id: 'match_found', dial: 'screen',
      q: { type: 'noul', instructions: 'Does it say "MATCH FOUND" on screen?' },
      answer: seesItem('band'),
    },
    {
      id: 'mm_error', dial: 'err',
      q: { type: 'noul', instructions: 'Is there a "MATCHMAKING ERROR" box on screen?' },
      answer: seesItem('error'),
    },
    {
      id: 'client_state', dial: 'screen',
      q: {
        type: 'choice', instructions: 'What does the Valorant client show?',
        criteria: { searching: 'still finding a match', found: 'match found or choosing an agent', error: 'a matchmaking error, out of the queue' },
      },
      answer: f => f.state === 'queue' ? 'searching' : f.state === 'error' ? (f.sees('error') ? 'error' : null) : 'found',
    },
  ],
});
