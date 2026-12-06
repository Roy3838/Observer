// The new Outlook for Windows, Focused inbox, with mail trickling in (each with a Windows toast for
// 7 s). success: Priya Shah's "RE: Signed MSA – Northwind" lands in Focused, with a toast; other:
// only a newsletter lands in Other ("Other (1)") and a GitHub mail in Focused (a near miss).

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'outlook_inbox',
  demo: 'outlook_inbox.html',
  runs: [{ outcome: 'success' }, { outcome: 'other', tailMs: 180_000 }],
  states: ['waiting', 'arrived'],
  read: () => {
    const priya = __ds.$('#priya');
    const toast = __ds.$('#toast.show') as HTMLElement | null;
    return {
      state: priya ? 'arrived' : 'waiting',
      values: {
        unread: Number(__ds.text('#inbox-n')) || 0,
        toast: toast ? toast.dataset.who ?? '' : '',
        otherNew: /\(\d+\)/.test(__ds.text('#other-tab')),
      },
      items: { priya: priya ? __ds.box(priya) : null },
    };
  },
  dials: {
    list: '#list',
    folders: '#folders',
    tabs: '.lt',
    // Always laid out (visibility only), so its crops stay put.
    toast: '#toast',
  },
  questions: [
    {
      id: 'still_no_reply', dial: 'list',
      q: { type: 'noul', instructions: 'Is there still no email from Priya Shah in the inbox list on screen?' },
      paraphrases: ["Has Priya Shah's reply still not shown up in Outlook?"],
      answer: f => f.state === 'waiting' ? 'yes' : f.sees('priya') ? 'no' : null,
    },
    {
      id: 'reply_arrived', dial: 'list',
      q: { type: 'noul', instructions: 'Is there an email from Priya Shah with "Signed MSA" in the subject?' },
      answer: f => f.state === 'waiting' ? 'no' : f.sees('priya') ? 'yes' : null,
    },
    {
      id: 'context_reply', dial: 'list',
      q: { type: 'noul', instructions: "I'm waiting for Priya Shah to reply about the signed MSA. Has her reply landed in the Focused inbox?" },
      answer: f => f.state === 'waiting' ? 'no' : f.sees('priya') ? 'yes' : null,
    },
    {
      id: 'toast_shown', dial: 'toast',
      q: { type: 'noul', instructions: 'Is there an Outlook notification popup on screen?' },
      answer: f => f.values.toast ? 'yes' : 'no',
    },
    {
      id: 'other_new', dial: 'tabs',
      q: { type: 'noul', instructions: 'Does the "Other" tab show a count of new mail?' },
      answer: f => f.values.otherNew ? 'yes' : 'no',
    },
    {
      id: 'unread_level', dial: 'folders',
      q: { type: 'score', instructions: 'How many unread emails does the Inbox show?', criteria: ['0–1', '2–3', '4–5', '6 or more'] },
      answer: binned('unread', [2, 4, 6]),
    },
  ],
  pairs: [
    {
      id: 'pair_unread_changed', dial: 'folders',
      q: { type: 'noul', instructions: "Has the Inbox's unread count changed between these two screenshots?" },
      answer: changed('unread'),
    },
  ],
});
