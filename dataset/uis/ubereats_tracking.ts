// Uber Eats order tracking: "Preparing your order…" while Marcus waits at the restaurant, then
// "Picking up your order…" and "Heading your way…" with the car moving on the map and the ETA
// counting down. success: "Almost here"; fail: "Your order was canceled" (refund, the courier card
// and route go away); late: "Running late" (ETA jumps ~15 min; a near miss for a cancel watcher).

import { defineUi, yesNo } from '../lib/spec.ts';

const ACTIVE = ['preparing', 'pickup', 'heading', 'almost', 'late'];

export default defineUi({
  id: 'ubereats_tracking',
  demo: 'ubereats_tracking.html',
  useCases: ['ubereats_canceled'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'late', tailMs: 180_000 }],
  states: ['preparing', 'pickup', 'heading', 'almost', 'late', 'canceled'],
  read: () => {
    const h = __ds.text('#h1');
    const state = {
      'Preparing your order…': 'preparing', 'Picking up your order…': 'pickup', 'Heading your way…': 'heading',
      'Almost here': 'almost', 'Running late': 'late', 'Your order was canceled': 'canceled',
    }[h] ?? null;
    return { state };
  },
  dials: {
    status: '#h1, #eta, #bars',
    title: '#h1',
  },
  questions: [
    {
      id: 'e2e_order_status', dial: 'status', e2e: 'ubereats_canceled canceled',
      q: {
        type: 'choice', instructions: 'What does the Uber Eats order status show?',
        criteria: { active: 'order is preparing, on the way, or being tracked normally', canceled: 'order was canceled, cancelled, or will no longer arrive' },
      },
      answer: f => f.state === 'canceled' ? 'canceled' : 'active',
    },
    {
      id: 'e2e_canceled_context', dial: 'status', e2e: 'ubereats_canceled late',
      q: { type: 'noul', instructions: 'The Uber Eats order from Golden Lotus Thai Kitchen is currently showing "Preparing your order...". Does this page show the order was canceled or cancelled?' },
      answer: yesNo(['canceled'], ACTIVE),
    },
    {
      id: 'heading', dial: 'title',
      q: { type: 'noul', instructions: 'Does the order status on screen say "Heading your way"?' },
      paraphrases: ['Is the order status "Heading your way…"?'],
      answer: yesNo(['heading'], ['preparing', 'pickup', 'almost', 'late', 'canceled']),
    },
    {
      id: 'almost', dial: 'title',
      q: { type: 'noul', instructions: 'Does the order status say "Almost here"?' },
      answer: yesNo(['almost'], ['preparing', 'pickup', 'heading', 'late', 'canceled']),
    },
    {
      id: 'late', dial: 'title',
      q: { type: 'noul', instructions: 'Does it say the order is "Running late"?' },
      answer: yesNo(['late'], ['preparing', 'pickup', 'heading', 'almost', 'canceled']),
    },
    {
      id: 'still_preparing', dial: 'title',
      q: { type: 'noul', instructions: 'Does the order status on screen still say "Preparing your order…"?' },
      answer: yesNo(['preparing'], ['pickup', 'heading', 'almost', 'late', 'canceled']),
    },
    {
      id: 'still_active', dial: 'status',
      q: { type: 'noul', instructions: 'Is the Uber Eats order still in progress on screen, not canceled?' },
      paraphrases: ['Is the order still on its way on screen (being prepared, picked up or heading to you)?'],
      answer: yesNo(ACTIVE, ['canceled']),
    },
    {
      id: 'stage', dial: 'status',
      q: {
        type: 'choice', instructions: 'Where is the order?',
        criteria: { preparing: 'the restaurant is preparing it or the courier is picking it up', on_the_way: 'heading your way, almost here, or running late', canceled: 'the order was canceled' },
      },
      answer: f => ({ preparing: 'preparing', pickup: 'preparing', heading: 'on_the_way', almost: 'on_the_way', late: 'on_the_way', canceled: 'canceled' } as Record<string, string>)[f.state],
    },
  ],
});
