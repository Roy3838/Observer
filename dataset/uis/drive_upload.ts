// Google Drive uploading 48 photos and videos: the upload panel says "Uploading 39 items" and
// "17 minutes left…", files finishing one by one. success: "48 uploads complete"; fail: the
// connection drops with a quarter to go ("1 upload failed", "Network error. Remaining uploads canceled.").

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'drive_upload',
  demo: 'drive_upload.html',
  useCases: ['drive_upload_done'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['uploading', 'complete', 'failed'],
  read: () => {
    const head = __ds.text('#head');
    const left = head.match(/^Uploading (\d+) item/);
    return {
      state: left ? 'uploading' : /uploads complete/.test(head) ? 'complete' : /upload failed/.test(head) ? 'failed' : null,
      values: { left: left ? Number(left[1]) : null },
    };
  },
  dials: {
    header: '#up .h, #up .sub',  // the panel's rows, fixed width; the text in them changes width every tick
    list: '#list',
  },
  questions: [
    {
      id: 'e2e_uploading', dial: 'header', e2e: 'drive_upload_done fail',
      q: { type: 'noul', instructions: "Does it say 'Uploading' with items or time left?" },
      paraphrases: ['Does the upload panel on screen still say "Uploading"?'],
      answer: yesNo(['uploading'], ['complete', 'failed']),
    },
    {
      // The MCP's own example (app/src/mcp/systemPrompt.ts).
      id: 'upload_status', dial: 'header',
      q: {
        type: 'choice', instructions: 'What does the upload status say?',
        criteria: { uploading: 'still uploading, with items or time left', done: 'the upload finished', failed: 'the upload failed or was cancelled' },
      },
      answer: f => ({ uploading: 'uploading', complete: 'done', failed: 'failed' } as Record<string, string>)[f.state],
    },
    {
      id: 'complete', dial: 'header',
      q: { type: 'noul', instructions: 'Does it say "uploads complete" on screen?' },
      answer: yesNo(['complete'], ['uploading', 'failed']),
    },
    {
      id: 'failed', dial: 'header',
      q: { type: 'noul', instructions: 'Does the upload panel say an upload failed?' },
      paraphrases: ['Is there a "Network error" in the upload panel?'],
      answer: yesNo(['failed'], ['uploading', 'complete']),
    },
    {
      id: 'list_error', dial: 'list',
      q: { type: 'noul', instructions: 'Is there a red error icon next to a file in the upload list?' },
      answer: yesNo(['failed'], ['uploading', 'complete']),
    },
  ],
});
