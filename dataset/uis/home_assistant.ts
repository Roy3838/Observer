// Home Assistant's default dashboard (light, tile cards): the washer's "Operation state" says
// "Running" with "Program progress" (61 %) and "Program finish time" ("In 23 minutes"); the
// dishwasher already says "Finished" (a decoy) and the front door opens and closes now and then.
// success: the washer says "Finished"; fail: "Error"; pause: "Paused" for ~40 s, then "Running" again.

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

const ALL = ['running', 'paused', 'finished', 'error'];
const but = (...yes: string[]) => yesNo(yes, ALL.filter(s => !yes.includes(s)));

export default defineUi({
  id: 'home_assistant',
  demo: 'home_assistant.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'pause', tailMs: 180_000 }],
  states: ALL,
  read: () => {
    const st = __ds.text('#t-washer .st');
    return {
      state: ({ Running: 'running', Paused: 'paused', Finished: 'finished', Error: 'error' } as Record<string, string>)[st] ?? null,
      values: {
        progress: parseInt(__ds.text('#t-progress .st')),
        doorOpen: __ds.text('#t-door .st') === 'Open',
      },
    };
  },
  dials: {
    washer: '#t-washer',
    laundry: '#sec-laundry',
    progress: '#t-progress',
    door: '#t-door',
  },
  questions: [
    {
      id: 'still_running', dial: 'washer',
      q: { type: 'noul', instructions: 'Does the washer tile on screen still say "Running"?' },
      paraphrases: ['Is the washing machine still running on screen?'],
      answer: but('running'),
    },
    {
      id: 'washer_finished', dial: 'washer',
      q: { type: 'noul', instructions: 'Does the Washer Operation state say "Finished"?' },
      answer: but('finished'),
    },
    {
      id: 'context_finished', dial: 'laundry',
      q: { type: 'noul', instructions: 'The Home Assistant dashboard showed the Washer Operation state as "Running". Has it changed to "Finished"?' },
      answer: but('finished'),
    },
    {
      id: 'washer_error', dial: 'washer',
      q: { type: 'noul', instructions: 'Does the Washer Operation state say "Error"?' },
      answer: but('error'),
    },
    {
      id: 'washer_state', dial: 'laundry',
      q: {
        type: 'choice', instructions: 'What does the washer\'s Operation state show?',
        criteria: { running: 'Running', paused: 'Paused', finished: 'Finished', error: 'Error' },
      },
      answer: f => f.state,
    },
    {
      id: 'progress_level', dial: 'progress',
      q: { type: 'score', instructions: 'How far along is the washer program, by its progress?', criteria: ['under 25%', '25% to 50%', '50% to 75%', '75% or more'] },
      answer: binned('progress', [25, 50, 75]),
    },
    {
      id: 'door_open', dial: 'door',
      q: { type: 'noul', instructions: 'Does the Front Door tile on screen say "Open"?' },
      answer: f => f.values.doorOpen ? 'yes' : 'no',
    },
  ],
  pairs: [
    {
      id: 'pair_progress_moved', dial: 'progress',
      q: { type: 'noul', instructions: 'Has the washer\'s Program progress changed between these two screenshots?' },
      answer: changed('progress'),
    },
  ],
});
