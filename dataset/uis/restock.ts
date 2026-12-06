// A store's product page for an RTX 5090, refreshing itself every ~15 s: "Sold out", a greyed "Sold
// Out" button and "Notify me when available". The "Customers also viewed" cards below say "In stock ·
// Add to cart" the whole time (they aren't the item). success: it comes back in stock ("In stock ·
// Limit 1 per customer" and "Add to cart"); fail (still_out): it stays sold out (silence).
// While a refresh blanks the page the frame shows nothing: not labelled.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'restock',
  demo: 'restock.html',
  useCases: ['restock'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['sold_out', 'in_stock'],
  read: () => ({
    state: __ds.$('#reload-veil.on') ? null : __ds.$('#buy .status.in') ? 'in_stock' : __ds.$('#buy .status.out') ? 'sold_out' : null,
  }),
  dials: {
    buy: '#buy',
    status: 'text:#buy .status',
  },
  // "Sold out" becomes the wider "In stock · Limit 1 per customer": "Sold out" is gone either way.
  growing: ['status'],
  questions: [
    {
      id: 'e2e_now_in_stock', dial: 'buy', e2e: 'restock still_out',
      q: { type: 'noul', instructions: 'The product currently shows "Sold out" and a greyed-out "Sold Out" button. Is the product now in stock / available to add to cart (no "Sold out" text)?' },
      answer: yesNo(['in_stock'], ['sold_out']),
    },
    {
      id: 'add_to_cart', dial: 'buy',
      q: { type: 'noul', instructions: 'Is there an "Add to cart" button for the RTX 5090 on screen?' },
      answer: yesNo(['in_stock'], ['sold_out']),
    },
    {
      id: 'sold_out_text', dial: 'status',
      q: { type: 'noul', instructions: 'Does it say "Sold out"?' },
      paraphrases: ['Is the RTX 5090 still sold out?', 'Does the product page on screen still say "Sold out"?'],
      answer: yesNo(['sold_out'], ['in_stock']),
    },
    {
      id: 'notify_button', dial: 'buy',
      q: { type: 'noul', instructions: 'Is the "Notify me when available" button showing on screen?' },
      answer: yesNo(['sold_out'], ['in_stock']),
    },
  ],
});
