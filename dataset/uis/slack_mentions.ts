// Slack desktop (Aubergine theme), "Northwind Eng", #eng-backend open while messages trickle in;
// other channels turn bold (unread, no badge) now and then. success: Marcus @mentions you in
// #incidents: the row turns bold with a purple "1" pill and Activity gets a "1" badge; chatter:
// someone posts in #incidents without a mention: the row only turns bold (a near miss).

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'slack_mentions',
  demo: 'slack_mentions.html',
  runs: [{ outcome: 'success' }, { outcome: 'chatter', tailMs: 180_000 }],
  states: ['quiet', 'unread', 'mention'],
  read: () => {
    const row = __ds.$('#c-incidents');
    return {
      state: __ds.$('#inc-pill.show') ? 'mention' : row?.classList.contains('unread') ? 'unread' : 'quiet',
    };
  },
  dials: {
    incidents: '#c-incidents',
    sidebar: '#sidebar',
    activity: '#activity',
  },
  questions: [
    {
      id: 'mention_pill', dial: 'incidents',
      q: { type: 'noul', instructions: 'Is there a number badge next to #incidents in the sidebar?' },
      answer: yesNo(['mention'], ['quiet', 'unread']),
    },
    {
      id: 'incidents_bold', dial: 'incidents',
      q: { type: 'noul', instructions: 'Is #incidents shown in bold (unread) in the sidebar?' },
      answer: yesNo(['unread', 'mention'], ['quiet']),
    },
    {
      id: 'still_no_badge', dial: 'activity',
      q: { type: 'noul', instructions: 'Is the Activity icon on screen still without a number badge?' },
      paraphrases: ['Does the Activity tab in the left rail still show no new notifications on screen?'],
      answer: yesNo(['quiet', 'unread'], ['mention']),
    },
    {
      id: 'context_mention', dial: 'sidebar',
      q: { type: 'noul', instructions: "I'm waiting for someone to @mention me in Slack. Does any channel in the sidebar on screen show a mention badge with a number?" },
      answer: yesNo(['mention'], ['quiet', 'unread']),
    },
    {
      id: 'incidents_state', dial: 'incidents',
      q: {
        type: 'choice', instructions: 'How does #incidents look in the sidebar?',
        criteria: { read: 'normal grey text, nothing new', unread: 'bold, new messages but no badge', mention: 'bold with a number badge (a mention)' },
      },
      answer: f => ({ quiet: 'read', unread: 'unread', mention: 'mention' } as Record<string, string>)[f.state],
    },
  ],
});
