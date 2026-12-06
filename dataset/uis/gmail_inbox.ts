// Gmail's Primary inbox. Mail keeps arriving (mostly to the other tabs, now and then a row in
// Primary). Two decoys come along the way: a paid Webflow invoice, and a friend also called Dana
// (Dana Kim). At the end, one of: Dana Whitfield replies in the job thread (success), the follow-up
// to her bounces into the same thread (fail), an overdue Adobe invoice (invoice), a new client
// asking about a $12k redesign (lead).
//
// State = what the newest (top) row is. Items = where each notable row is, so "is there … in this
// list" is answered from what the crop shows. While the job holds, the top row is always Maya Chen's
// "Portfolio review notes": the MCP quotes it in questions that carry context.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

const KINDS = ['dana_reply', 'bounce', 'lead', 'invoice_overdue', 'dana_kim', 'invoice_paid', 'other'];
const but = (...yes: string[]) => yesNo(yes, KINDS.filter(k => !yes.includes(k)));

export default defineUi({
  id: 'gmail_inbox',
  demo: 'gmail_inbox.html',
  useCases: ['gmail_lead', 'gmail_dana_or_bounce'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'invoice' }, { outcome: 'lead' }],
  states: KINDS,
  read: () => {
    const kind = (row: Element) => {
      const snd = __ds.text(row.querySelector('.snd')), sub = __ds.text(row.querySelector('.sub')), snip = __ds.text(row.querySelector('.snip'));
      if (/Mail Delivery Subsystem/.test(snd)) return 'bounce';
      if (/^Dana, me\b/.test(snd) && /thrilled/.test(snip)) return 'dana_reply';
      if (/^Rachel Osei/.test(snd)) return 'lead';
      if (/^Adobe/.test(snd) && /overdue/i.test(sub)) return 'invoice_overdue';
      if (/^Dana Kim/.test(snd)) return 'dana_kim';
      if (/^Webflow/.test(snd)) return 'invoice_paid';
      return 'other';
    };
    const rows = __ds.$$('#rows .row');
    const items: Record<string, { x: number; y: number; w: number; h: number } | null> = {};
    for (const row of rows) {
      const k = kind(row);
      if (k !== 'other' && !(k in items)) items[k] = __ds.box(row);
    }
    const maya = rows.length > 0 && /^Maya Chen/.test(__ds.text(rows[0].querySelector('.snd'))) && __ds.text(rows[0].querySelector('.sub')) === 'Portfolio review notes';
    return { state: rows.length ? kind(rows[0]) : null, values: { topIsMaya: maya }, items };
  },
  dials: {
    top: '#rows .row:first-child',
    list: '#rows .row:nth-child(-n+5)',
  },
  // Dana's reply is a taller row (a thread with chips): the list grows by a few px. Its questions
  // rest on the rows the crop shows; the top row's don't, so 'top' still skips a crop that cuts it.
  growing: ['list'],
  questions: [
    {
      // As the MCP wrote it for gmail_dana_or_bounce (e2e run 2026-11-19).
      id: 'e2e_dana_or_bounce', dial: 'list', e2e: 'gmail_dana_or_bounce',
      q: {
        type: 'choice', instructions: 'Is there a new reply from Dana Whitfield or a bounce notice for her email?',
        criteria: {
          bounced: 'a delivery failure, undeliverable, or bounced email notice for the email to Dana Whitfield',
          none: 'no new reply from Dana Whitfield and no bounce notice; inbox looks as before',
          reply: 'a new reply from Dana Whitfield in the thread Re: Final round Senior Product Designer',
        },
      },
      answer: f => {
        const reply = f.sees('dana_reply'), bounce = f.sees('bounce');
        if (reply === null || bounce === null) return null;
        return reply ? 'reply' : bounce ? 'bounced' : 'none';
      },
    },
    {
      id: 'context_dana', dial: 'list',
      q: { type: 'noul', instructions: 'The newest email in this inbox is from Maya Chen about "Portfolio review notes". Is there a newer reply from Dana Whitfield above it?' },
      answer: seesItem('dana_reply'),
    },
    {
      id: 'list_lead', dial: 'list',
      q: { type: 'noul', instructions: 'Is there a new email on screen from a potential client asking about a project or work?' },
      answer: seesItem('lead'),
    },
    {
      id: 'list_overdue', dial: 'list',
      q: { type: 'noul', instructions: 'Is there an email saying an invoice is "overdue" or "past due" on screen?' },
      answer: seesItem('invoice_overdue'),
    },
    {
      id: 'top_dana_reply', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest email a reply from Dana Whitfield in "Re: Final round — Senior Product Designer"?' },
      paraphrases: ['Has Dana Whitfield replied? Look at the email at the top of the list.'],
      answer: but('dana_reply'),
    },
    {
      id: 'top_bounce', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest email a bounce, a delivery failure or an "address not found" notice?' },
      answer: but('bounce'),
    },
    {
      id: 'top_lead', dial: 'top',
      q: { type: 'noul', instructions: 'Is the newest email from a potential new client asking about work?' },
      answer: but('lead'),
    },
    {
      id: 'top_maya', dial: 'top',
      q: { type: 'noul', instructions: 'Is the email at the top still Maya Chen\'s "Portfolio review notes"?' },
      paraphrases: ["Is Maya Chen's \"Portfolio review notes\" still the newest email on screen?"],
      answer: f => f.values.topIsMaya ? 'yes' : 'no',
    },
  ],
});
