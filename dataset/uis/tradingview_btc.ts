// TradingView: BTCUSD on the 1-minute chart, ticking live, drifting between ~80,500 and ~81,600.
// drop: it falls 2.6% over the last 3 minutes of the run; dip: it falls 1.4% and holds (a scare, a
// near miss for a 2% drop watcher). The E2E agent reads the price with an LLM and keeps a history;
// the decision-model version compares the current crop with last loop's (pairs).

import { defineUi } from '../lib/spec.ts';

export default defineUi({
  id: 'tradingview_btc',
  demo: 'tradingview_btc.html',
  useCases: ['btc_drop'],
  runs: [{ outcome: 'drop' }, { outcome: 'dip', tailMs: 180_000 }],
  states: ['above_81k', '80k_81k', 'below_80k'],
  read: () => {
    const p = Number(__ds.text('#bigp').replace(/,/g, ''));
    return {
      state: !p ? null : p >= 81000 ? 'above_81k' : p >= 80000 ? '80k_81k' : 'below_80k',
      values: { price: p || null },
    };
  },
  dials: {
    price: '.big',
  },
  questions: [
    {
      id: 'below_80k', dial: 'price',
      q: { type: 'noul', instructions: 'Is the BTCUSD price below 80,000?' },
      answer: f => f.state === 'below_80k' ? 'yes' : 'no',
    },
    {
      id: 'above_81k', dial: 'price',
      q: { type: 'noul', instructions: 'Is the BTCUSD price shown above 81,000?' },
      paraphrases: ['Is the BTCUSD price on screen still above 81,000?'],
      answer: f => f.state === 'above_81k' ? 'yes' : 'no',
    },
  ],
  pairs: [
    {
      id: 'pair_lower', dial: 'price',
      q: { type: 'noul', instructions: 'Is the BTCUSD price lower in the first image than in the second?' },
      answer: (now, before) => (now.values.price as number) < (before.values.price as number) ? 'yes' : 'no',
    },
    {
      // A move on the order of a 2% fall over 3 minutes; ordinary drift is tens of dollars a loop.
      id: 'pair_drop_100', dial: 'price',
      q: { type: 'noul', instructions: 'Compared with the second (earlier) screenshot, has the BTCUSD price dropped by more than $100 in the first one?' },
      paraphrases: ['Was there a significant drop in the price between these screenshots?'],
      answer: (now, before) => {
        const drop = (before.values.price as number) - (now.values.price as number);
        return drop > 140 ? 'yes' : drop < 60 ? 'no' : null;
      },
    },
  ],
});
