// DataAnnotation's side-by-side task: six model runs, each "Working…" with a blue dot until a green
// check. Runs 3 and 5 are done on load; 1, 4 and 2 finish along the way, 6 last. fail: run 6 fails
// ("Run failed: sandbox timed out"). The summary under the list counts them.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'dataannotation_runs',
  demo: 'dataannotation_runs.html',
  useCases: ['annotation_done'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['working', 'all_done', 'failed'],
  read: () => {
    const runs = __ds.$$('#runs .run');
    const count = (c: string) => runs.filter(r => r.classList.contains(c)).length;
    const working = count('working'), done = count('done'), failed = count('failed');
    return {
      state: working ? 'working' : failed ? 'failed' : done === 6 ? 'all_done' : null,
      values: { working, done, failed, enabled: !(__ds.$('#next') as HTMLButtonElement | null)?.disabled },
    };
  },
  dials: {
    runs: '#runs',
    summary: '.end',  // the row, not the text: the text widens when a run fails
    button: '#next',
  },
  questions: [
    {
      id: 'e2e_working', dial: 'runs', e2e: 'annotation_done fail',
      q: { type: 'noul', instructions: "Is there any run still showing 'Working...' on screen?" },
      paraphrases: ['Is there a run still showing "Working..." on screen?'],
      answer: yesNo(['working'], ['all_done', 'failed']),
    },
    {
      id: 'e2e_all_complete', dial: 'summary', e2e: 'annotation_done success',
      q: { type: 'noul', instructions: 'Does it show that all 6 runs are complete ("6 of 6 runs complete" with no runs still Working)?' },
      answer: yesNo(['all_done'], ['working', 'failed']),
    },
    {
      id: 'run_failed', dial: 'summary',
      q: { type: 'noul', instructions: 'Is "1 run failed" shown on screen?' },
      answer: f => (f.values.failed as number) > 0 ? 'yes' : 'no',
    },
    {
      id: 'start_rating', dial: 'button',
      q: { type: 'noul', instructions: 'Is the "Start rating" button enabled?' },
      answer: f => f.values.enabled ? 'yes' : 'no',
    },
    {
      id: 'runs_status', dial: 'runs',
      q: {
        type: 'choice', instructions: 'What is the status of the runs?',
        criteria: { working: 'some runs still say Working…', all_done: 'all six runs are complete with green checks', failed: 'a run failed with an error' },
      },
      answer: f => f.state,
    },
  ],
});
