// LM Studio 0.4 (dark) with the Downloads panel open: under "Ongoing", Qwen3 Coder 30B downloading
// ("16.77 GB of 24.82 GB • 6.57 MB/s • 20 mins left", a thin violet bar); "Completed" lists two
// earlier models. success: the row moves to Completed and a "Download Completed!" toast appears;
// fail: the speed drops to 0 and red text says "Timed-out. Please try to resume."

import { binned, changed, defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'lmstudio_download',
  demo: 'lmstudio_download.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['downloading', 'completed', 'failed'],
  read: () => {
    const toast = __ds.$('#toast.show');
    const m = __ds.text('#sub').match(/^([\d.]+) GB of ([\d.]+) GB/);
    return {
      state: toast ? 'completed' : __ds.$('#err.show') ? 'failed' : 'downloading',
      values: m ? { gb: Number(m[1]), pct: Number(m[1]) / Number(m[2]) * 100 } : { gb: null, pct: null },
      items: { toast: toast ? __ds.box(toast) : null },
    };
  },
  dials: {
    // The ongoing download's row (gone once it completes: the crop then shows it's gone).
    row: '#ongoing',
    panel: '#dlp',
    // The toast only shows on success: a crop where it lands.
    toast: '#toast',
  },
  questions: [
    {
      id: 'still_downloading', dial: 'row',
      q: { type: 'noul', instructions: 'Is the model still downloading on screen, with GB, MB/s and time left?' },
      paraphrases: ['Is there a download still "Ongoing" in the Downloads panel on screen?'],
      answer: yesNo(['downloading'], ['completed', 'failed']),
    },
    {
      id: 'timed_out', dial: 'row',
      q: { type: 'noul', instructions: 'Does the download say "Timed-out. Please try to resume."?' },
      answer: yesNo(['failed'], ['downloading', 'completed']),
    },
    {
      id: 'completed_toast', dial: 'toast',
      q: { type: 'noul', instructions: 'Is there a "Download Completed!" message on screen?' },
      answer: f => f.state === 'completed' ? seesItem('toast')(f) : 'no',
    },
    {
      id: 'context_completed', dial: 'panel',
      q: { type: 'noul', instructions: 'The LM Studio Downloads panel showed Qwen3 Coder 30B downloading under "Ongoing". Is it now listed under "Completed"?' },
      answer: yesNo(['completed'], ['downloading', 'failed']),
    },
    {
      id: 'download_state', dial: 'panel',
      q: {
        type: 'choice', instructions: 'What does the Downloads panel show for the Qwen3 Coder download?',
        criteria: { downloading: 'still downloading', done: 'finished, listed under Completed', failed: 'stopped with an error' },
      },
      answer: f => ({ downloading: 'downloading', completed: 'done', failed: 'failed' } as Record<string, string>)[f.state],
    },
    {
      id: 'progress_level', dial: 'row',
      q: { type: 'score', instructions: 'How far along is the download?', criteria: ['under 50%', '50% to 75%', '75% to 90%', '90% or more'] },
      answer: binned('pct', [50, 75, 90]),
    },
  ],
  pairs: [
    {
      id: 'pair_gb_up', dial: 'row',
      q: { type: 'noul', instructions: 'Has the downloaded amount (GB) gone up between these two screenshots?' },
      answer: changed('gb'),
    },
  ],
});
