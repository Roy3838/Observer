// Shopify admin's Orders page: today's 12 orders (newest first, Maya Rodriguez #1044 on top) and a
// metrics bar whose Orders count says 12. Over the run 7 new orders come in, each a new row at the top
// (two of them seconds apart), and the count goes up with them. The E2E task keeps count of new orders:
// the decision-model version compares the page with last loop's (pairs).

import { binned, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'shopify_orders',
  demo: 'shopify_orders.html',
  useCases: ['shopify_count'],
  runs: [{ outcome: 'success' }],
  states: ['no_new', 'new_orders'],
  read: () => {
    const count = Number(__ds.text('#m-orders')) || null;
    const top = __ds.text(__ds.$('#rows tr .n')).replace('#', '');
    return {
      state: count === null ? null : count === 12 ? 'no_new' : 'new_orders',
      values: { count, top: top ? Number(top) : null },
    };
  },
  dials: {
    metric: '.metric:has(#m-orders)',
    top: '#rows tr:nth-child(-n+3)',
  },
  questions: [
    {
      id: 'still_12', dial: 'metric',
      q: { type: 'noul', instructions: 'Does the Orders count in the metrics bar still say 12?' },
      paraphrases: ['Does the Orders count on screen still say "12"?'],
      answer: yesNo(['no_new'], ['new_orders']),
    },
    {
      id: 'maya_on_top', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest order at the top of the list still #1044 from Maya Rodriguez?' },
      paraphrases: ['Is #1044 from Maya Rodriguez still the newest order on screen?'],
      answer: yesNo(['no_new'], ['new_orders']),
    },
    {
      id: 'order_count', dial: 'metric',
      q: { type: 'score', instructions: 'How many orders does the store have today?', criteria: ['12–13', '14–15', '16–17', '18 or more'] },
      answer: binned('count', [14, 16, 18]),
    },
  ],
  pairs: [
    {
      id: 'pair_new_order', dial: 'top',
      q: { type: 'noul', instructions: 'Is there a new order at the top of the list in the first image that is not in the second?' },
      paraphrases: ['Did a new order come in between these two screenshots?'],
      answer: (now, before) => now.values.top === null || before.values.top === null ? null
        : now.values.top !== before.values.top ? 'yes' : 'no',
    },
    {
      id: 'pair_how_many', dial: 'metric',
      q: {
        type: 'choice', instructions: 'How many new orders came in between the second (earlier) screenshot and the first?',
        criteria: { none: 'none, the Orders count is the same', one: 'one', more: 'two or more' },
      },
      answer: (now, before) => {
        if (now.values.count === null || before.values.count === null) return null;
        const d = (now.values.count as number) - (before.values.count as number);
        return d <= 0 ? 'none' : d === 1 ? 'one' : 'more';
      },
    },
  ],
});
