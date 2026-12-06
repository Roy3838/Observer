// The Claude desktop app in Cowork mode on a five-step expenses task: the conversation streams tool
// steps, the Progress panel ticks the plan ("Progress 1 of 5") and the panel's foot says "Working…" with
// a spinner. success: step 5 finishes, Claude's "Done! I found 63 October receipts…" with
// expenses-october.xlsx, and "Task complete"; fail: it stops at step 5 on "Allow Claude to delete 3
// files?" (Deny / Always allow / Allow once) and "Waiting for your approval".

import { binned, changed, defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'claude_cowork',
  demo: 'claude_cowork.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['working', 'complete', 'approval'],
  read: () => {
    // The status starts with an icon whose ligature text ("check_circle") isn't the status.
    const el = __ds.$('#status');
    const s = el ? [...el.childNodes].filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent).join('').trim() : '';
    const n = __ds.text('#pcount').match(/^(\d) of 5/);
    const card = __ds.$$('#conv .card').find(c => /Allow Claude to delete/.test(__ds.text(c)));
    return {
      state: s === 'Working…' ? 'working' : s === 'Task complete' ? 'complete' : s === 'Waiting for your approval' ? 'approval' : null,
      values: { done: n ? Number(n[1]) : null },
      items: { ask: card ? __ds.box(card) : null },
    };
  },
  dials: {
    status: '#status',
    progress: 'h4:has(#pcount)',
    conv: '#conv',
  },
  questions: [
    {
      id: 'working', dial: 'status',
      q: { type: 'noul', instructions: 'Does it still say "Working…" at the bottom of the Progress panel?' },
      paraphrases: ['Is there a "Working…" status still showing on screen?', 'Is Claude still working on screen, with "Working…" in the Progress panel?'],
      answer: yesNo(['working'], ['complete', 'approval']),
    },
    {
      id: 'complete', dial: 'status',
      q: { type: 'noul', instructions: 'Does it say "Task complete" on screen?' },
      answer: yesNo(['complete'], ['working', 'approval']),
    },
    {
      id: 'needs_approval', dial: 'status',
      q: { type: 'noul', instructions: 'Does it say "Waiting for your approval" on screen?' },
      answer: yesNo(['approval'], ['working', 'complete']),
    },
    {
      id: 'delete_ask', dial: 'conv',
      q: { type: 'noul', instructions: 'Is Claude asking for permission to delete files in the conversation?' },
      answer: seesItem('ask'),
    },
    {
      id: 'steps_done', dial: 'progress',
      q: { type: 'score', instructions: 'How many of the 5 steps are done?', criteria: ['1', '2', '3', '4 or 5'] },
      answer: binned('done', [2, 3, 4]),
    },
  ],
  pairs: [
    {
      id: 'pair_progress_moved', dial: 'progress',
      q: { type: 'noul', instructions: 'Has the Progress count changed between these two screenshots?' },
      answer: changed('done'),
    },
  ],
});
