// Your own store's homepage (Lumen Coffee Co.) refreshing itself every ~15 s: the hero banner rotates
// and a "N people are shopping right now" counter moves, which isn't the site going down. success
// (down): it comes back as Cloudflare's "Bad gateway · Error code 502"; fail (up): it stays up.
// While a refresh blanks the page (half a second) the frame shows nothing: not labelled.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'site_down',
  demo: 'site_down.html',
  useCases: ['site_down'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['up', 'down'],
  read: () => ({
    state: __ds.$('#reload-veil.on') ? null : __ds.$('#page .err') ? 'down' : __ds.$('#page .grid') ? 'up' : null,
    items: { error: __ds.box('#page .err h1') },
  }),
  dials: {
    products: '#page .grid',
    hero: '#page .hero',
    header: '#page header',
  },
  questions: [
    {
      id: 'e2e_loading_normally', dial: 'products', e2e: 'site_down up',
      q: { type: 'noul', instructions: 'Is the Lumen Coffee Co. website loading normally with products visible?' },
      answer: yesNo(['up'], ['down']),
    },
    {
      id: 'bad_gateway', dial: 'hero',
      q: { type: 'noul', instructions: 'Is there a "Bad gateway" error with code 502 on screen?' },
      paraphrases: ['Is the website showing an error page?'],
      answer: f => f.state === 'up' ? 'no' : seesItem('error')(f),
    },
    {
      id: 'store_header', dial: 'header',
      q: { type: 'noul', instructions: 'Is the "LUMEN COFFEE CO." header with Shop and Cart showing on screen?' },
      paraphrases: ['Is the store still loading normally on screen, with the "LUMEN COFFEE CO." header?'],
      answer: yesNo(['up'], ['down']),
    },
    {
      id: 'site_status', dial: 'hero',
      q: {
        type: 'choice', instructions: 'Is the store website up or down?',
        criteria: { up: 'the store page loads with its banner and products', down: 'an error page such as 502 Bad gateway' },
      },
      answer: f => f.state === 'up' ? 'up' : f.sees('error') ? 'down' : null,
    },
  ],
});
