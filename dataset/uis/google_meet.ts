// Google Meet's waiting screen after "Ask to join": a spinner and "Asking to be let in…". success:
// someone admits you and the call fills the screen ("Ana Torres let you in"); fail: "You can't join
// this call" (denied).

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'google_meet',
  demo: 'google_meet.html',
  useCases: ['meet_let_in'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['asking', 'in_call', 'denied'],
  read: () => {
    const body = __ds.$('#body');
    return {
      state: body?.classList.contains('in-call') ? 'in_call' : body?.classList.contains('is-denied') ? 'denied' : 'asking',
      items: { denied: __ds.box('.denied .t') },
    };
  },
  dials: {
    asking: '.asking',
    side: '.side',
  },
  questions: [
    {
      id: 'e2e_still_asking', dial: 'asking', e2e: 'meet_let_in let_in',
      q: { type: 'noul', instructions: 'Does it still say "Asking to be let in..." on screen?' },
      answer: yesNo(['asking'], ['in_call', 'denied']),
    },
    {
      id: 'spinner', dial: 'asking',
      q: { type: 'noul', instructions: 'Is the spinner next to "Asking to be let in…" still showing?' },
      paraphrases: ['Are you still waiting to be let into the Meet call?', 'Is the call still "Asking to be let in…" on screen, with a spinner?'],
      answer: yesNo(['asking'], ['in_call', 'denied']),
    },
    {
      id: 'denied', dial: 'side',
      q: { type: 'noul', instructions: `Does it say "You can't join this call" on screen?` },
      answer: f => f.state === 'denied' ? seesItem('denied')(f) : 'no',
    },
    {
      id: 'meet_status', dial: 'side',
      q: {
        type: 'choice', instructions: 'What does Google Meet show?',
        criteria: { waiting: 'asking to be let in, waiting', in_call: 'the call with the participants', denied: "you can't join, the request was denied" },
      },
      answer: f => f.state === 'asking' ? 'waiting' : f.state === 'in_call' ? 'in_call' : f.sees('denied') ? 'denied' : null,
    },
  ],
});
