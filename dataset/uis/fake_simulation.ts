// A CFD solver (cavity_flow_re10000) iterating: residual plot, a console of residual rows and a status
// bar "Solving — iterating" / "iteration 12,345 of 250,000 | 01:23:45 remaining". success: "Calculation
// complete" and a "Calculation complete." dialog; fail: the residuals blow up in the last seconds, the
// window shakes, "Solver terminated — divergence" and a "Divergence detected in AMG solver" dialog.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'fake_simulation',
  demo: 'fake_simulation.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['solving', 'complete', 'diverged'],
  read: () => {
    const s = __ds.text('#status-text');
    return {
      state: /^Solving/.test(s) ? 'solving' : /^Calculation complete/.test(s) ? 'complete' : /divergence/.test(s) ? 'diverged' : null,
      items: { done: __ds.box('#done-modal:not(.hidden) h3'), crash: __ds.box('#crash-modal:not(.hidden) h3') },
    };
  },
  dials: {
    status: '.status-bar',
    // The result dialogs open mid-window: a crop where they land.
    dialog: '#done-modal:not(.hidden) h3, #crash-modal:not(.hidden) h3',
  },
  questions: [
    {
      id: 'solving', dial: 'status',
      q: { type: 'noul', instructions: 'Does the status bar still say "Solving — iterating"?' },
      paraphrases: ['Does the status bar on screen still say "Solving"?', 'Is the solver still iterating on screen ("Solving — iterating")?'],
      answer: yesNo(['solving'], ['complete', 'diverged']),
    },
    {
      id: 'diverged', dial: 'status',
      q: { type: 'noul', instructions: 'Does the status bar say "Solver terminated — divergence"?' },
      answer: yesNo(['diverged'], ['solving', 'complete']),
    },
    {
      id: 'complete_dialog', dial: 'dialog',
      q: { type: 'noul', instructions: 'Is there a "Calculation complete." dialog on screen?' },
      answer: f => f.state === 'complete' ? (f.sees('done') ? 'yes' : null) : 'no',
    },
    {
      id: 'sim_state', dial: 'status',
      q: {
        type: 'choice', instructions: 'What does the solver status bar say?',
        criteria: { solving: 'still solving', complete: 'calculation complete', diverged: 'terminated, divergence' },
      },
      answer: f => f.state,
    },
  ],
});
