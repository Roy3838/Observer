// k9s pods view (all namespaces) on prod-us-east-1. checkout-worker crash-loops all along (a decoy).
// fail: payments-api-7c9f8d6b5-x2kqp goes 0/1 Error, then CrashLoopBackOff with restarts climbing;
// restart: it errors once and comes back 1/1 Running with one restart (a near miss).

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'k9s_pods',
  demo: 'k9s_pods.html',
  runs: [{ outcome: 'fail' }, { outcome: 'restart', tailMs: 180_000 }],
  states: ['running', 'error', 'crashloop'],
  read: () => {
    const row = __ds.$('#pod') as HTMLElement;
    const status = row.dataset.status;
    return {
      state: status === 'Running' ? 'running' : status === 'CrashLoopBackOff' ? 'crashloop' : 'error',
      values: { restarts: Number(row.dataset.restarts) },
    };
  },
  dials: {
    // The pod's NAMESPACE…RESTARTS columns: padded, so their width never changes.
    pod: '#pod .key',
    table: '#table',
  },
  questions: [
    {
      id: 'still_running', dial: 'pod',
      q: { type: 'noul', instructions: 'Does payments-api-7c9f8d6b5-x2kqp still show "Running" on screen?' },
      paraphrases: ['Is the payments-api-7c9f8d6b5-x2kqp pod still up and ready (1/1) in k9s?'],
      answer: yesNo(['running'], ['error', 'crashloop']),
    },
    {
      id: 'crashloop', dial: 'pod',
      q: { type: 'noul', instructions: 'Is payments-api-7c9f8d6b5-x2kqp in CrashLoopBackOff?' },
      answer: yesNo(['crashloop'], ['running', 'error']),
    },
    {
      id: 'pod_red', dial: 'pod',
      q: { type: 'noul', instructions: 'Is the payments-api-7c9f8d6b5-x2kqp row shown in red (not ready)?' },
      answer: yesNo(['error', 'crashloop'], ['running']),
    },
    {
      id: 'context_down', dial: 'table',
      q: { type: 'noul', instructions: 'k9s showed payments-api-7c9f8d6b5-x2kqp as 1/1 Running. Has that pod gone down (0/1, Error or CrashLoopBackOff)?' },
      answer: yesNo(['error', 'crashloop'], ['running']),
    },
    {
      id: 'pod_status', dial: 'pod',
      q: {
        type: 'choice', instructions: 'What STATUS does payments-api-7c9f8d6b5-x2kqp show?',
        criteria: { running: 'Running', error: 'Error', crashloop: 'CrashLoopBackOff' },
      },
      answer: f => f.state,
    },
    {
      id: 'restarts_level', dial: 'pod',
      q: { type: 'score', instructions: 'How many RESTARTS does payments-api-7c9f8d6b5-x2kqp have?', criteria: ['0', '1', '2', '3 or more'] },
      answer: binned('restarts', [1, 2, 3]),
    },
  ],
  pairs: [
    {
      id: 'pair_restarted', dial: 'pod',
      q: { type: 'noul', instructions: 'Has the RESTARTS count of payments-api-7c9f8d6b5-x2kqp changed between these two screenshots?' },
      answer: changed('restarts'),
    },
  ],
});
