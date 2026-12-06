// United flight status for UA 2301 ORD → EWR, laid out like the app's trip card: "On time", 9:00 am
// → 12:20 pm, Gate C26. success: "Boarding has started, board with group 1"; delay: "Delayed",
// Estimated 9:45 am / 1:05 pm, gate moves to C18 (a near miss); fail: "Canceled" and "You've been
// rebooked".

import { changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'united_flight',
  demo: 'united_flight.html',
  runs: [{ outcome: 'success' }, { outcome: 'delay', tailMs: 180_000 }, { outcome: 'fail' }],
  states: ['on_time', 'boarding', 'delayed', 'canceled'],
  read: () => {
    const badge = __ds.text('#badge'), msg = __ds.text('#msgt');
    return {
      state: /Canceled/.test(badge) ? 'canceled' : /Delayed/.test(badge) ? 'delayed' : /Boarding/.test(msg) ? 'boarding' : 'on_time',
      values: { gate: __ds.text('#gate'), dep: __ds.text('#dep') },
    };
  },
  dials: {
    top: '#top',
    times: '#times',
    info: '.info',
    msg: '#msg',
    card: '#card',
  },
  questions: [
    {
      id: 'still_on_time', dial: 'top',
      q: { type: 'noul', instructions: 'Does UA 2301 still show "On time" on screen?' },
      paraphrases: ['Is the flight still marked on time?'],
      answer: yesNo(['on_time', 'boarding'], ['delayed', 'canceled']),
    },
    {
      id: 'boarding', dial: 'msg',
      q: { type: 'noul', instructions: 'Does it say "Boarding has started"?' },
      answer: yesNo(['boarding'], ['on_time', 'delayed', 'canceled']),
    },
    {
      id: 'canceled', dial: 'card',
      q: { type: 'noul', instructions: 'Has UA 2301 been canceled?' },
      answer: yesNo(['canceled'], ['on_time', 'boarding', 'delayed']),
    },
    {
      id: 'gate_c26', dial: 'info',
      q: { type: 'noul', instructions: 'Is the departure gate still C26?' },
      answer: f => f.values.gate === 'Gate C26' ? 'yes' : 'no',
    },
    {
      id: 'context_boarding', dial: 'card',
      q: { type: 'noul', instructions: "I'm waiting to board United flight UA 2301 from Chicago to Newark. Does the flight status show that boarding has started?" },
      answer: yesNo(['boarding'], ['on_time', 'delayed', 'canceled']),
    },
    {
      id: 'flight_state', dial: 'card',
      q: {
        type: 'choice', instructions: "What's the status of UA 2301?",
        criteria: { on_time: 'on time, not boarding yet', boarding: 'boarding has started', delayed: 'delayed', canceled: 'canceled' },
      },
      answer: f => f.state,
    },
  ],
  pairs: [
    {
      id: 'pair_departure_moved', dial: 'times',
      q: { type: 'noul', instructions: 'Has the departure time changed between these two screenshots?' },
      answer: changed('dep'),
    },
  ],
});
