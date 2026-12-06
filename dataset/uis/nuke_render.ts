// Nuke's Background Renders panel: Write4 and Write3 "In Progress" (with percentages), Write2 and
// Write1 already "Completed". success: both complete; fail: Write4 ends in "Error"; one_done:
// Write3 completes and Write4 keeps going.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'nuke_render',
  demo: 'nuke_render.html',
  useCases: ['nuke_renders_finish', 'nuke_one_done'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'one_done', tailMs: 180_000 }],
  states: ['two_running', 'one_running', 'completed', 'error'],
  read: () => {
    const statuses = __ds.$$('#tbl .r:not(.h)').map(r => __ds.text(r.lastElementChild));
    const going = statuses.filter(s => s === 'In Progress').length;
    const error = statuses.includes('Error');
    return {
      state: going === 2 ? 'two_running' : going === 1 ? 'one_running' : error ? 'error' : 'completed',
      values: { going, error },
    };
  },
  dials: {
    status: '#tbl .r:not(.h) > span:nth-last-child(-n+2)',
    table: '#tbl',
  },
  questions: [
    {
      id: 'e2e_in_progress', dial: 'status', e2e: 'nuke_renders_finish fail',
      q: { type: 'noul', instructions: 'Is there a render with status In Progress on screen?' },
      paraphrases: ["Is there a render with status 'In Progress' on screen?", 'Is there any render with status In Progress on screen?'],
      answer: f => (f.values.going as number) > 0 ? 'yes' : 'no',
    },
    {
      id: 'error_status', dial: 'status',
      q: { type: 'noul', instructions: 'Is there a render with status Error on screen?' },
      answer: f => f.values.error ? 'yes' : 'no',
    },
    {
      id: 'renders_status', dial: 'table',
      q: {
        type: 'choice', instructions: 'What is the status of the background renders?',
        criteria: { running: 'a render is still In Progress', completed: 'every render is Completed', error: 'a render shows Error' },
      },
      answer: f => ({ two_running: 'running', one_running: 'running', completed: 'completed', error: 'error' } as Record<string, string>)[f.state],
    },
  ],
});
