// BigQuery Studio running a long query: "Query results" with a spinner and "Running", a progress bar,
// "Query running… Elapsed time: 4 min 12 sec" and stats (bytes, slot time, "Stages complete: 7 / 14").
// success: "Query completed (… elapsed, 2.41 TB processed)" and the results table; fail: "Query failed
// after …" and a "Query error: Resources exceeded during query execution…" box.

import { binned, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'bigquery_query',
  demo: 'bigquery_query.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['running', 'completed', 'failed'],
  read: () => {
    const c = __ds.$('#body')?.classList;
    const st = __ds.text('#stages').match(/(\d+) \/ 14/);
    return {
      state: c?.contains('is-done') ? 'completed' : c?.contains('is-failed') ? 'failed' : 'running',
      values: { stages: st ? Number(st[1]) : null },
    };
  },
  dials: {
    header: '.res .h',
    running: '.res .running',
    results: '.res',
  },
  questions: [
    {
      id: 'query_running', dial: 'running',
      q: { type: 'noul', instructions: 'Does it say "Query running…"?' },
      paraphrases: ['Is there a query still running on screen ("Query running…")?', 'Does it still say "Query running…" on screen?'],
      answer: yesNo(['running'], ['completed', 'failed']),
    },
    {
      id: 'completed', dial: 'header',
      q: { type: 'noul', instructions: 'Does it say "Query completed" on screen?' },
      answer: yesNo(['completed'], ['running', 'failed']),
    },
    {
      id: 'query_error', dial: 'results',
      q: { type: 'noul', instructions: 'Is there a "Query error" on screen?' },
      answer: yesNo(['failed'], ['running', 'completed']),
    },
    {
      id: 'query_state', dial: 'header',
      q: {
        type: 'choice', instructions: 'What is the state of the query?',
        criteria: { running: 'Running', completed: 'Query completed', failed: 'Query failed' },
      },
      answer: f => f.state,
    },
    {
      id: 'stages', dial: 'running',
      q: { type: 'score', instructions: 'How many of the 14 stages are complete?', criteria: ['under 4', '4–7', '8–11', '12 or more'] },
      answer: f => f.state === 'running' ? binned('stages', [4, 8, 12])(f) : null,
    },
  ],
});
