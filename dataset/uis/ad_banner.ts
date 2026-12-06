// A news-reader app on a phone: the feed scrolls by itself and the banner ad at the bottom rotates
// every 10 s (Northwind Coffee, Zephyr Mobile, Brightline Insurance, Pinecrest Hotels, Kettle & Co).
// success: the red Acme ad ("ACME — Anvils, rockets & more") shows for one 10 s slot; fail
// (never_shows): it never does (silence).

import { defineUi, yesNo } from '../lib/spec.ts';


export default defineUi({
  id: 'ad_banner',
  demo: 'ad_banner.html',
  useCases: ['acme_ad', 'acme_ad_missing'],
  // The Acme ad is up for one 10 s slot: about one loop frame per success run.
  runs: [{ outcome: 'success', episodes: 6 }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['acme', 'other_ad'],
  read: () => {
    // read() runs in the page: the table has to live in it.
    const NAMES: Record<string, string> = {
      'ACME — Anvils, rockets & more': 'acme', 'Fresh roasts, delivered weekly': 'coffee', 'Unlimited 5G for $25/mo': 'mobile',
      'Save up to $600 on car insurance': 'insurance', 'Members save 20% this fall': 'hotels', 'Small-batch kettle chips': 'chips',
    };
    const ad = NAMES[__ds.text('#banner .t')] ?? null;
    return { state: ad === null ? null : ad === 'acme' ? 'acme' : 'other_ad', values: { ad } };
  },
  dials: {
    banner: '#banner',
  },
  questions: [
    {
      id: 'acme_showing', dial: 'banner',
      q: { type: 'noul', instructions: 'Is the Acme ad showing in the banner?' },
      paraphrases: ['Does the banner ad say "ACME — Anvils, rockets & more"?', 'Is the Acme ad still showing in the banner on screen ("ACME — Anvils, rockets & more")?'],
      answer: yesNo(['acme'], ['other_ad']),
    },
    {
      id: 'red_acme', dial: 'banner',
      q: { type: 'noul', instructions: 'Is there a red Acme banner ad on screen?' },
      answer: yesNo(['acme'], ['other_ad']),
    },
    {
      id: 'which_ad', dial: 'banner',
      q: {
        type: 'choice', instructions: 'Which ad is in the banner?',
        criteria: {
          acme: 'Acme (anvils, rockets)', coffee: 'Northwind Coffee', mobile: 'Zephyr Mobile',
          insurance: 'Brightline Insurance', hotels: 'Pinecrest Hotels', chips: 'Kettle & Co chips',
        },
      },
      answer: f => f.values.ad as string,
    },
  ],
});
