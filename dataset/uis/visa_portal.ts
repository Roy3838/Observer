// A visa appointment portal's reschedule page (signed in, refreshing every 20 s): the current
// appointment is March 18, 2027, the message says "There are no available appointments at the selected
// location" and the calendars have nothing green. Halfway, a slot opens that is LATER than the current
// one ("First available appointment: Tuesday, June 8, 2027. This is later…"): not what's wanted.
// success (slot_opens): "Earlier appointments available…" and two dates turn green; fail (still_full):
// nothing earlier (silence); expired: "Your session has expired" and a sign-in form.

import { defineUi, table, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'visa_portal',
  demo: 'visa_portal.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }, { outcome: 'expired' }],
  states: ['full', 'later', 'open', 'expired'],
  read: () => {
    if (__ds.$('#reload-veil.on')) return { state: null };
    if (__ds.$('#app .login')) return { state: 'expired' };
    const msg = __ds.$('#app .msg');
    return { state: !msg ? null : msg.classList.contains('open') ? 'open' : msg.classList.contains('later') ? 'later' : msg.classList.contains('none') ? 'full' : null };
  },
  dials: {
    msg: '#app .msg',
    cals: '#app .cals',
    page: '#app',
  },
  questions: [
    {
      id: 'earlier_available', dial: 'msg',
      q: { type: 'noul', instructions: 'Is there an appointment available earlier than the current one?' },
      paraphrases: ['The current appointment is Thursday, March 18, 2027. Does the page offer an appointment before that date?'],
      answer: table({ open: 'yes', full: 'no', later: 'no' }),
    },
    {
      id: 'no_appointments', dial: 'msg',
      q: { type: 'noul', instructions: 'Does it say "There are no available appointments at the selected location"?' },
      paraphrases: ['Does the page on screen still say "There are no available appointments at the selected location"?'],
      answer: table({ full: 'yes', later: 'no', open: 'no' }),
    },
    {
      id: 'green_dates', dial: 'cals',
      q: { type: 'noul', instructions: 'Are any dates highlighted in green on the calendar?' },
      answer: table({ open: 'yes', full: 'no', later: 'no' }),
    },
    {
      id: 'session_expired', dial: 'page',
      q: { type: 'noul', instructions: 'Does the page say the session has expired and ask to sign in again?' },
      answer: yesNo(['expired'], ['full', 'later', 'open']),
    },
    {
      id: 'search_result', dial: 'msg',
      q: {
        type: 'choice', instructions: 'What does the appointment search say?',
        criteria: { none: 'no available appointments', later: 'only a date later than the current appointment', earlier: 'earlier appointments are available' },
      },
      answer: table({ full: 'none', later: 'later', open: 'earlier' }),
    },
  ],
});
