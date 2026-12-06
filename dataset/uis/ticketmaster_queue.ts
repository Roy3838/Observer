// Ticketmaster's Smart Queue: "You're in line", "18,412 people ahead of you", a track with you on it
// and an estimated wait. success: it's your turn ("It's your turn! Select your tickets." with a hold
// timer and the ticket list); fail: it sells out while you're in line ("Tickets are no longer
// available"). The card changes size when either ending replaces the queue.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'ticketmaster_queue',
  demo: 'ticketmaster_queue.html',
  useCases: ['ticketmaster_out'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['in_line', 'my_turn', 'sold_out'],
  read: () => {
    const body = __ds.$('#body');
    return {
      state: body?.classList.contains('turn-on') ? 'my_turn' : body?.classList.contains('soldout') ? 'sold_out' : 'in_line',
      items: { turn: __ds.box('.turn .banner'), soldout: __ds.box('.so h2') },
    };
  },
  dials: {
    heading: '.queue .kicker, .queue h2.live-h',
    ahead: '.queue .ahead',
    card: '.card',
  },
  growing: ['card'],
  questions: [
    {
      id: 'e2e_in_line', dial: 'heading', e2e: 'ticketmaster_out my_turn',
      q: { type: 'noul', instructions: `Does it say you're still in line for tickets ("You're in line" with people ahead of you)?` },
      answer: yesNo(['in_line'], ['my_turn', 'sold_out']),
    },
    {
      id: 'e2e_in_queue', dial: 'ahead', e2e: 'ticketmaster_out sold_out',
      q: { type: 'noul', instructions: "Does it say you're still in line / in queue with people ahead of you?" },
      answer: yesNo(['in_line'], ['my_turn', 'sold_out']),
    },
    {
      id: 'still_in_line', dial: 'heading',
      q: { type: 'noul', instructions: `Does the page on screen still say "You're in line"?` },
      answer: yesNo(['in_line'], ['my_turn', 'sold_out']),
    },
    {
      id: 'your_turn', dial: 'card',
      q: { type: 'noul', instructions: `Does it say "It's your turn! Select your tickets."?` },
      answer: f => f.state === 'my_turn' ? seesItem('turn')(f) : 'no',
    },
    {
      id: 'sold_out', dial: 'card',
      q: { type: 'noul', instructions: 'Does it say "Tickets are no longer available" on screen?' },
      answer: f => f.state === 'sold_out' ? seesItem('soldout')(f) : 'no',
    },
    {
      id: 'queue_status', dial: 'card',
      q: {
        type: 'choice', instructions: 'What does the Ticketmaster page show?',
        criteria: { in_line: 'still in line, with people ahead', your_turn: "it's your turn to pick tickets", sold_out: 'tickets are sold out / no longer available' },
      },
      answer: f => f.state === 'in_line' ? 'in_line'
        : f.state === 'my_turn' ? (f.sees('turn') ? 'your_turn' : null)
        : f.sees('soldout') ? 'sold_out' : null,
    },
  ],
});
