// AWS CloudFormation updating acme-api-prod: the stack's status in the list says UPDATE_IN_PROGRESS
// (blue spinner) while stack events arrive. success: UPDATE_COMPLETE_CLEANUP_IN_PROGRESS, then
// UPDATE_COMPLETE (green); fail: ApiService UPDATE_FAILED (the ECS circuit breaker) and the stack rolls
// back: UPDATE_ROLLBACK_IN_PROGRESS → UPDATE_ROLLBACK_COMPLETE.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'cloudformation_stack',
  demo: 'cloudformation_stack.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['in_progress', 'complete', 'rolling_back', 'rolled_back'],
  read: () => {
    // The badge starts with an icon whose ligature text ("check_circle", "cancel") isn't the status.
    const el = __ds.$('#list-status');
    const s = el ? [...el.childNodes].filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent).join('').trim() : '';
    const failed = __ds.$$('#events tr').find(r => /UPDATE_FAILED/.test(__ds.text(r)));
    return {
      state: s === 'UPDATE_IN_PROGRESS' ? 'in_progress' : /^UPDATE_COMPLETE/.test(s) ? 'complete'
        : s === 'UPDATE_ROLLBACK_IN_PROGRESS' ? 'rolling_back' : /^UPDATE_ROLLBACK_COMPLETE/.test(s) ? 'rolled_back' : null,
      items: { failed: failed ? __ds.box(failed) : null },
    };
  },
  dials: {
    stack: '.stk.sel',
    // Newest first: UPDATE_FAILED is pushed down to row 6 by the rollback events after it.
    events: '#events tr:nth-child(-n+6)',
  },
  // UPDATE_FAILED's long reason wraps, so the top rows get taller; questions check the row is in the crop.
  growing: ['events'],
  questions: [
    {
      id: 'in_progress', dial: 'stack',
      q: { type: 'noul', instructions: 'Does the stack status say "UPDATE_IN_PROGRESS"?' },
      paraphrases: ['Is the stack status still "UPDATE_IN_PROGRESS" on screen?', 'Does the stack status on screen still say "UPDATE_IN_PROGRESS"?'],
      answer: yesNo(['in_progress'], ['complete', 'rolling_back', 'rolled_back']),
    },
    {
      id: 'complete', dial: 'stack',
      q: { type: 'noul', instructions: 'Has the stack update completed, with a status starting UPDATE_COMPLETE?' },
      answer: yesNo(['complete'], ['in_progress', 'rolling_back', 'rolled_back']),
    },
    {
      id: 'rollback', dial: 'stack',
      q: { type: 'noul', instructions: 'Is the stack rolling back or rolled back (UPDATE_ROLLBACK) on screen?' },
      answer: yesNo(['rolling_back', 'rolled_back'], ['in_progress', 'complete']),
    },
    {
      id: 'update_failed_event', dial: 'events',
      q: { type: 'noul', instructions: 'Is there an UPDATE_FAILED event in the events list?' },
      answer: seesItem('failed'),
    },
    {
      id: 'stack_status', dial: 'stack',
      q: {
        type: 'choice', instructions: 'What is the CloudFormation stack status?',
        criteria: { in_progress: 'UPDATE_IN_PROGRESS', complete: 'UPDATE_COMPLETE (or its cleanup)', rollback: 'UPDATE_ROLLBACK, in progress or complete' },
      },
      answer: f => ({ in_progress: 'in_progress', complete: 'complete', rolling_back: 'rollback', rolled_back: 'rollback' } as Record<string, string>)[f.state],
    },
  ],
});
