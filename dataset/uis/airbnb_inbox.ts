// A host's Airbnb inbox, newest first. Automated messages from Airbnb itself (payouts, reminders,
// tips) keep arriving at the top and aren't guests. success: a guest (Daniel) messages that the
// lockbox code isn't working; fail (system_only): only Airbnb's own messages arrive (silence).

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'airbnb_inbox',
  demo: 'airbnb_inbox.html',
  useCases: ['airbnb_guest'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['quiet', 'system_new', 'guest_new'],
  read: () => {
    const rows = __ds.$$('#rows .row');
    const top = rows[0];
    const name = __ds.text(top?.querySelector('.name'));
    const guest = rows.find(r => /lockbox code/.test(__ds.text(r)));
    return {
      state: !top ? null : top === guest ? 'guest_new' : top.classList.contains('un') ? 'system_new' : 'quiet',
      values: { topAirbnb: name === 'Airbnb', topUnread: !!top?.classList.contains('un') },
      items: { guest: guest ? __ds.box(guest) : null },
    };
  },
  dials: {
    top: '#rows .row:first-child',
    list: '#rows .row:nth-child(-n+4)',
  },
  questions: [
    {
      // The E2E agent quoted the payout's time ("at 5:33 PM"); it moves with the page's clock here.
      id: 'e2e_newer_guest', dial: 'list', e2e: 'airbnb_guest system_only',
      q: { type: 'noul', instructions: 'The Airbnb Messages inbox currently shows as newest a message from Airbnb about a $412.60 payout. Is there a newer guest message in the list above or replacing it?' },
      answer: f => f.state === 'guest_new' ? seesItem('guest')(f) : 'no',
    },
    {
      id: 'top_guest', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest message in the inbox from a guest, not an automated one from Airbnb?' },
      paraphrases: ['Is the message at the top of the inbox from a guest?'],
      answer: yesNo(['guest_new'], ['quiet', 'system_new']),
    },
    {
      id: 'top_airbnb', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest message an automated one from Airbnb?' },
      paraphrases: ['Is the newest message on screen still an automated one from Airbnb?'],
      answer: f => f.values.topAirbnb ? 'yes' : 'no',
    },
    {
      id: 'lockbox', dial: 'list',
      q: { type: 'noul', instructions: 'Is there a message saying the lockbox code isn\'t working?' },
      answer: seesItem('guest'),
    },
    {
      id: 'top_unread', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest message on screen unread (in bold)?' },
      answer: f => f.values.topUnread ? 'yes' : 'no',
    },
  ],
});
