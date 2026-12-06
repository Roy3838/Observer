// A passport application status page, refreshing itself every 15 s: steps Received → In Process →
// Approved → Mailed, with "In Process" current and its explanation below. The "last updated" time moves
// on every refresh (not a change of status). success (approved): "Approved" with the mailing note; fail
// (still_in_process): it stays In Process (silence). Refresh blanks: not labelled.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'passport_status',
  demo: 'passport_status.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['in_process', 'approved'],
  read: () => {
    const h = __ds.text('#status .status h2');
    return { state: __ds.$('#reload-veil.on') || !h ? null : h === 'Approved' ? 'approved' : h === 'In Process' ? 'in_process' : null };
  },
  dials: {
    status: '#status .status',
    steps: '#status .steps',
  },
  // The Approved message is longer than In Process's.
  growing: ['status'],
  questions: [
    {
      id: 'approved', dial: 'status',
      q: { type: 'noul', instructions: 'Does the passport status say "Approved"?' },
      paraphrases: ['Has my passport been approved?'],
      answer: yesNo(['approved'], ['in_process']),
    },
    {
      id: 'in_process', dial: 'status',
      q: { type: 'noul', instructions: 'Is the application still "In Process" on screen?' },
      paraphrases: ['Does the passport status on screen still say "In Process"?'],
      answer: yesNo(['in_process'], ['approved']),
    },
    {
      id: 'context_changed', dial: 'status',
      q: { type: 'noul', instructions: 'The status says "In Process: We are reviewing your application." Has it changed to something else?' },
      answer: yesNo(['approved'], ['in_process']),
    },
    {
      id: 'current_step', dial: 'steps',
      q: {
        type: 'choice', instructions: 'Which step is the passport application on?',
        criteria: { received: 'Received', in_process: 'In Process', approved: 'Approved', mailed: 'Mailed' },
      },
      answer: f => f.state,
    },
  ],
});
