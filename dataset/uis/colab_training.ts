// A Colab notebook training a model: epoch lines printing and a tqdm bar ("Epoch 10/20: 12%"), with
// "Executing (41m 12s)" in the status bar. success: "Training complete." and a green check;
// fail: CUDA OutOfMemoryError traceback and a red error icon.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'colab_training',
  demo: 'colab_training.html',
  useCases: ['colab_ends', 'colab_crashes'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['training', 'complete', 'crashed'],
  read: () => {
    const executing = /^Executing/.test(__ds.text('#status'));
    const ok = !!__ds.$('#status .ms.ok'), bad = !!__ds.$('#status .ms.bad');
    const epoch = __ds.text('#tq-l').match(/Epoch (\d+)\/20/);
    // The line that shows how it ended: "Training complete." (a text range) or the traceback's header.
    let complete = null;
    const node = [...(__ds.$('#epochs')?.childNodes ?? [])].find(n => n.textContent?.includes('Training complete.'));
    if (node) {
      const r = document.createRange(), i = node.textContent!.indexOf('Training complete.');
      r.setStart(node, i); r.setEnd(node, i + 'Training complete.'.length);
      const b = r.getBoundingClientRect();
      complete = { x: b.x, y: b.y, w: b.width, h: b.height };
    }
    return {
      state: executing ? 'training' : ok ? 'complete' : bad ? 'crashed' : null,
      values: { epoch: executing && epoch ? Number(epoch[1]) : null },
      items: { complete, error: __ds.box('#end .tb .e') },
    };
  },
  dials: {
    status: 'text:#status',
    output: '#epochs, #tqdm, #end',
    gutter: '#gutter',
  },
  // The traceback prints under the epochs and the notebook scrolls to it; the centered status text
  // shrinks when the cell ends ("Executing" is gone either way).
  growing: ['output', 'status'],
  questions: [
    {
      id: 'e2e_executing', dial: 'status', e2e: 'colab_ends fail',
      q: { type: 'noul', instructions: 'Is there an "Executing" status text showing the cell is still running?' },
      answer: yesNo(['training'], ['complete', 'crashed']),
    },
    {
      id: 'e2e_training_status', dial: 'output', e2e: 'colab_crashes fail',
      q: {
        type: 'choice', instructions: 'What is the training status shown?',
        criteria: {
          crashed: 'training error, traceback, exception, error message, or red error output',
          finished: 'training complete message with no error',
          running: 'training epochs still printing, progress bar running, executing without error',
        },
      },
      answer: f => f.state === 'training' ? 'running' : !(f.sees(f.state === 'complete' ? 'complete' : 'error')) ? null
        : f.state === 'complete' ? 'finished' : 'crashed',
    },
    {
      id: 'traceback', dial: 'output',
      q: { type: 'noul', instructions: 'Is there an error or traceback in the cell output on screen?' },
      paraphrases: ['Did the training crash?'],
      answer: f => f.state !== 'crashed' ? 'no' : f.sees('error') ? 'yes' : null,
    },
    {
      id: 'complete_text', dial: 'output',
      q: { type: 'noul', instructions: 'Does the output say "Training complete."?' },
      answer: f => f.state !== 'complete' ? 'no' : f.sees('complete') ? 'yes' : null,
    },
    {
      id: 'stop_icon', dial: 'gutter',
      q: { type: 'noul', instructions: 'Is the cell still running, with the stop button next to it?' },
      paraphrases: ['Is the cell still running on screen, with a stop button instead of the play button?'],
      answer: yesNo(['training'], ['complete', 'crashed']),
    },
  ],
});
