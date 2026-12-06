// COMSOL computing a transient heat-sink study. The dial: a green progress bar and a blue ✕ (Cancel)
// at the right of the status bar while it computes, gone however it ended. success: the log says
// "Solution time" and the plot turns hot; fail: an Error dialog and "Error 1" in the Model Builder.
// blink: the bar goes away for 6 s between solver stages, then computes again.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'comsol_study',
  demo: 'comsol_study.html',
  useCases: ['comsol_stops', 'comsol_blink'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'blink', tailMs: 180_000 }],
  states: ['computing', 'stopped'],
  read: () => {
    const on = !__ds.$('#busy')?.classList.contains('off');
    const bar = __ds.$('#bar') as HTMLElement | null;
    return {
      state: on ? 'computing' : 'stopped',
      values: {
        progress: on && bar ? parseFloat(bar.style.width) : null,
        solved: /Solution time/.test(__ds.text('#msgs')),
        treeError: /Error 1/.test(__ds.text('#tree')),
      },
      items: { dialog: __ds.box('#dlg') },
    };
  },
  dials: {
    status: '#busy, #mem',
    tree: '#tree',
    messages: '#msgs',
  },
  questions: [
    {
      id: 'e2e_solid_green_bar', dial: 'status', e2e: 'comsol_stops fail',
      q: { type: 'noul', instructions: 'Is there a solid green progress bar visible?' },
      answer: yesNo(['computing'], ['stopped']),
    },
    {
      id: 'e2e_green_bar', dial: 'status', e2e: 'comsol_stops success',
      q: { type: 'noul', instructions: 'Is there a green progress bar visible?' },
      answer: yesNo(['computing'], ['stopped']),
    },
    {
      id: 'e2e_solver_status', dial: 'status', e2e: 'comsol_blink blink',
      q: {
        type: 'choice', instructions: 'What is the COMSOL solver status?',
        criteria: {
          failed: 'solver shows error, failed, or cancelled status',
          idle: 'no solver running, progress bar empty or idle, no computing indicator',
          running: 'solver is computing, progress bar filling or cancel button visible',
        },
      },
      answer: f => {
        if (f.state === 'computing') return 'running';
        const dlg = f.sees('dialog');
        return dlg === null ? null : dlg ? 'failed' : 'idle';
      },
    },
    {
      id: 'cancel_button', dial: 'status',
      q: { type: 'noul', instructions: 'Is the blue ✕ (Cancel) still showing next to the progress bar?' },
      paraphrases: ['Is COMSOL still computing?', 'Is the progress bar on screen still showing, with the Cancel "✕" next to it?'],
      answer: yesNo(['computing'], ['stopped']),
    },
    {
      id: 'tree_error', dial: 'tree',
      q: { type: 'noul', instructions: 'Is there an "Error 1" node in the Model Builder tree on screen?' },
      answer: f => f.values.treeError ? 'yes' : 'no',
    },
    {
      id: 'solution_time', dial: 'messages',
      q: { type: 'noul', instructions: 'Do the Messages say "Solution time"?' },
      answer: f => f.values.solved ? 'yes' : 'no',
    },
  ],
});
