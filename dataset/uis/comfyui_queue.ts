// ComfyUI (classic canvas, dark) working through a queue of Z-Image Turbo jobs: the running node
// has a green outline (KSampler also a green progress strip), the action bar says "38 active", and
// the Save Image preview changes with each job. success: the queue drains ("0 active", "40 jobs
// completed"); fail: KSampler runs out of GPU memory: red outline and a "Generation failed" toast.

import { binned, changed, defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'comfyui_queue',
  demo: 'comfyui_queue.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['running', 'done', 'error'],
  read: () => {
    const toast = __ds.$('#toast.show');
    const run = __ds.$('.node.run');
    return {
      state: !toast ? 'running' : toast.classList.contains('ok') ? 'done' : 'error',
      values: {
        active: parseInt(__ds.text('#active-n')),
        node: run ? run.id.replace('n-', '') : null,
        image: __ds.text('#cap'),
      },
      items: { toast: toast ? __ds.box(toast) : null },
    };
  },
  dials: {
    bar: '#actionbar',
    ks: '#n-ks',
    save: '#n-save',
    // The toast only shows at the end (either one): a crop where it lands.
    toast: '#toast',
  },
  questions: [
    {
      id: 'still_running', dial: 'bar',
      q: { type: 'noul', instructions: 'Is the ComfyUI queue still running on screen, with jobs "active"?' },
      paraphrases: ['Does the queue button on screen still show a number of jobs "active" with a green dot?'],
      answer: yesNo(['running'], ['done', 'error']),
    },
    {
      id: 'ks_green', dial: 'ks',
      q: { type: 'noul', instructions: 'Is the KSampler node outlined in green, running?' },
      answer: f => f.values.node === 'ks' ? 'yes' : 'no',
    },
    {
      id: 'ks_red', dial: 'ks',
      q: { type: 'noul', instructions: 'Is the KSampler node outlined in red, with an error?' },
      answer: yesNo(['error'], ['running', 'done']),
    },
    {
      id: 'generation_failed', dial: 'toast',
      q: { type: 'noul', instructions: 'Is there a "Generation failed" message on screen?' },
      answer: f => f.state === 'error' ? seesItem('toast')(f) : 'no',
    },
    {
      id: 'jobs_completed', dial: 'toast',
      q: { type: 'noul', instructions: 'Does a message on screen say the jobs completed?' },
      answer: f => f.state === 'done' ? seesItem('toast')(f) : 'no',
    },
    {
      id: 'ks_status', dial: 'ks',
      q: {
        type: 'choice', instructions: 'What is the KSampler node doing?',
        criteria: { running: 'running: green outline and progress bar', error: 'failed: red outline', idle: 'idle: no outline' },
      },
      answer: f => f.state === 'error' ? 'error' : f.values.node === 'ks' ? 'running' : 'idle',
    },
    {
      id: 'jobs_left', dial: 'bar',
      q: { type: 'score', instructions: 'How many jobs are still active in the queue?', criteria: ['none', '1 to 4', '5 to 19', '20 or more'] },
      answer: binned('active', [1, 5, 20]),
    },
  ],
  pairs: [
    {
      id: 'pair_new_image', dial: 'save',
      q: { type: 'noul', instructions: 'Is the image in the Save Image node different between these two screenshots?' },
      answer: changed('image'),
    },
  ],
});
