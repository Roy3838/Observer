// An eBay listing you're winning, refreshing itself every 15 s: "You're the highest bidder." in green
// and the bid history with "You" on top. Other bidders bid along the way but stay under your max (the
// price goes up, you're still on top). success (outbid): "You've been outbid. Increase your bid to stay
// in the lead." and someone else on top; fail (still_winning): you stay the highest bidder (silence).
// While a refresh blanks the page the frame shows nothing: not labelled.

import { changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'ebay_auction',
  demo: 'ebay_auction.html',
  useCases: ['ebay_outbid'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['winning', 'outbid'],
  read: () => {
    const banner = __ds.$('#bidbox .banner');
    return {
      state: __ds.$('#reload-veil.on') || !banner ? null : banner.classList.contains('lost') ? 'outbid' : 'winning',
      values: {
        price: Number(__ds.text('#bidbox .bid').replace(/[^\d.]/g, '')) || null,
        top: __ds.text(__ds.$('#hist div span')) || null,
      },
    };
  },
  dials: {
    banner: '#bidbox .banner',
    bidbox: '#bidbox',
    history: '#hist',
  },
  // Bids push new rows into the history (3 → 5): the top row, the one asked about, stays put.
  growing: ['history'],
  questions: [
    {
      id: 'outbid', dial: 'banner',
      q: { type: 'noul', instructions: `Does it say "You've been outbid"?` },
      answer: yesNo(['outbid'], ['winning']),
    },
    {
      id: 'highest_bidder', dial: 'banner',
      q: { type: 'noul', instructions: `Does the listing say "You're the highest bidder."?` },
      paraphrases: ['Am I still the highest bidder on this eBay listing?', "Does the listing on screen still say \"You're the highest bidder.\"?"],
      answer: yesNo(['winning'], ['outbid']),
    },
    {
      id: 'context_outbid', dial: 'bidbox',
      q: { type: 'noul', instructions: `The listing says "You're the highest bidder." in green. Has that changed to a message that I've been outbid?` },
      answer: yesNo(['outbid'], ['winning']),
    },
    {
      id: 'you_on_top', dial: 'history',
      q: { type: 'noul', instructions: 'Is "You" at the top of the bid history?' },
      answer: f => f.values.top === null ? null : f.values.top === 'You' ? 'yes' : 'no',
    },
  ],
  // A higher bid that I'm still winning: the price moves, the banner doesn't.
  pairs: [
    {
      id: 'pair_price_changed', dial: 'bidbox',
      q: { type: 'noul', instructions: 'Has the current bid price changed between these two screenshots?' },
      answer: changed('price'),
    },
  ],
});
