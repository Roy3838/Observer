// A grocery app mirrored from a phone, refreshing itself every 10 s (a small spinner, then the screen
// redraws). The old UI: a "Pantry" header, a promo card that rotates on every refresh (one of them
// says "A new look is coming soon", which isn't the new look), "Buy it again" and "Checkout ($5.79)".
// success: a refresh brings the redesign ("Hi there / What's cooking today?", search, category tiles)
// and it stays; fail: it never comes (silence). The E2E task saves an image when the new UI appears.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'app_rollout',
  demo: 'app_rollout.html',
  useCases: ['rollout_live', 'rollout_never'],
  // A success run has one frame pair across the switch: more of them.
  runs: [{ outcome: 'success', episodes: 6 }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['old_ui', 'new_ui'],
  read: () => {
    const scr = __ds.$('#scr');
    return {
      state: scr?.classList.contains('new') ? 'new_ui' : scr?.classList.contains('old') ? 'old_ui' : null,
      values: { promo: __ds.text('#scr .promo b') || null },
    };
  },
  dials: {
    screen: '#scr',
    header: '#scr header',
  },
  // The redesign's header is two lines: the old one is gone either way.
  growing: ['header'],
  questions: [
    {
      id: 'old_header', dial: 'header',
      q: { type: 'noul', instructions: 'Does the app still show the old "Pantry" header?' },
      paraphrases: ['Is the old "Pantry" header still showing at the top of the app on screen?'],
      answer: yesNo(['old_ui'], ['new_ui']),
    },
    {
      id: 'whats_cooking', dial: 'header',
      q: { type: 'noul', instructions: `Does it say "What's cooking today?" at the top of the app?` },
      answer: yesNo(['new_ui'], ['old_ui']),
    },
    {
      id: 'context_new_design', dial: 'screen',
      q: { type: 'noul', instructions: 'The app\'s home screen has a "Pantry" header, a promo card and a "Buy it again" list. Is it showing a different, redesigned home screen now?' },
      paraphrases: ['Has the new UI rolled out in this app?'],
      answer: yesNo(['new_ui'], ['old_ui']),
    },
    {
      id: 'promo_new_look', dial: 'screen',
      q: { type: 'noul', instructions: 'Does the promo card say "A new look is coming soon"?' },
      answer: f => f.state === 'new_ui' ? 'no' : f.values.promo === null ? null : f.values.promo === 'A new look is coming soon' ? 'yes' : 'no',
    },
  ],
  // Every refresh rotates the promo card, so frames a loop apart always differ a little; the redesign
  // is the change that counts.
  pairs: [
    {
      id: 'pair_redesign', dial: 'screen',
      q: { type: 'noul', instructions: 'Has the app switched to a different design between these two screenshots (not just a different promo card)?' },
      answer: (now, before) => now.state !== before.state ? 'yes' : 'no',
    },
  ],
});
