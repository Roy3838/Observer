// A Weights & Biases run workspace (glowing-sunset-42): the run's state pill says "Running" with a dot
// while the charts extend. success: "Finished" with a check; fail: it dies mid-epoch, "Crashed".

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'wandb_run',
  demo: 'wandb_run.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['running', 'finished', 'crashed'],
  read: () => {
    const c = __ds.$('#state')?.classList;
    return { state: c?.contains('running') ? 'running' : c?.contains('finished') ? 'finished' : c?.contains('crashed') ? 'crashed' : null };
  },
  dials: {
    title: '.rtitle',
  },
  questions: [
    {
      id: 'running', dial: 'title',
      q: { type: 'noul', instructions: 'Does the run say "Running" next to its name?' },
      paraphrases: ['Is the run still showing "Running" on screen?', 'Does the run on screen still say "Running" next to its name?'],
      answer: yesNo(['running'], ['finished', 'crashed']),
    },
    {
      id: 'finished', dial: 'title',
      q: { type: 'noul', instructions: 'Does the run say "Finished" on screen?' },
      answer: yesNo(['finished'], ['running', 'crashed']),
    },
    {
      id: 'crashed', dial: 'title',
      q: { type: 'noul', instructions: 'Does the run say "Crashed"?' },
      answer: yesNo(['crashed'], ['running', 'finished']),
    },
    {
      id: 'run_state', dial: 'title',
      q: {
        type: 'choice', instructions: 'What state is the W&B run in?',
        criteria: { running: 'Running', finished: 'Finished', crashed: 'Crashed or failed' },
      },
      answer: f => f.state,
    },
  ],
});
