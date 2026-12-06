// WhatsApp Web with Maria's chat open, waiting on her reply to "Can you send it to me when you get a
// chance?…". Group chats keep getting messages and jumping to the top of the list (noise). success:
// Maria comes online, types, and replies with the contract PDF; fail: Carlos writes instead (only the
// chat list shows it): silence.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'whatsapp_web',
  demo: 'whatsapp_web.html',
  useCases: ['whatsapp_maria'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  // online and typing last seconds before her reply: states of their own, so every episode samples them.
  states: ['waiting', 'online', 'typing', 'replied'],
  read: () => {
    const bubbles = __ds.$$('#msgs .b');
    const reply = bubbles.find(b => /Sorry!! Just saw this/.test(__ds.text(b)));
    const carlos = __ds.$$('#chats .row').find(r => __ds.text(r.querySelector('.name')) === 'Carlos');
    const status = __ds.text('#maria-status');
    return {
      state: reply ? 'replied' : status === 'typing…' ? 'typing' : status === 'online' ? 'online' : 'waiting',
      values: {
        status: __ds.text('#maria-status'),
        top: __ds.text(__ds.$('#chats .row .name')),
      },
      items: {
        reply: reply ? __ds.box(reply) : null,
        pdf: __ds.box('#msgs .doc'),
        carlosUnread: carlos?.querySelector('.cnt') ? __ds.box(carlos) : null,
      },
    };
  },
  dials: {
    chat: '#msgs',
    status: '#maria-status',
    list: '#chats .row:nth-child(-n+3)',
  },
  questions: [
    {
      id: 'e2e_newer_from_maria', dial: 'chat', e2e: 'whatsapp_maria carlos_messages',
      q: { type: 'noul', instructions: `The newest message in this WhatsApp chat with Maria is the user's own: "Can you send it to me when you get a chance? I want to review it before the call". Is there a newer message from Maria below it?` },
      answer: f => f.state === 'replied' ? seesItem('reply')(f) : 'no',
    },
    {
      id: 'maria_online', dial: 'status',
      q: { type: 'noul', instructions: `Does it say "online" under Maria's name?` },
      answer: f => f.values.status === 'online' ? 'yes' : 'no',
    },
    {
      id: 'maria_typing', dial: 'status',
      q: { type: 'noul', instructions: `Does it say "typing…" under Maria's name?` },
      answer: f => f.values.status === 'typing…' ? 'yes' : 'no',
    },
    {
      id: 'pdf', dial: 'chat',
      q: { type: 'noul', instructions: 'Is there a PDF named "Contract_Acme_final_v3.pdf" in the chat on screen?' },
      answer: seesItem('pdf'),
    },
    {
      id: 'top_maria', dial: 'list',
      q: { type: 'noul', instructions: `Is Maria's chat at the top of the chat list?` },
      paraphrases: ["Is Maria's chat still at the top of the chat list on screen?"],
      answer: f => f.values.top === 'Maria' ? 'yes' : 'no',
    },
    {
      id: 'carlos_unread', dial: 'list',
      q: { type: 'noul', instructions: 'Is there an unread message from Carlos in the chat list?' },
      answer: seesItem('carlosUnread'),
    },
  ],
});
