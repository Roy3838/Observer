// What the visitor's own agent does once Observer wakes it: the landing page's copy for the
// showcase, by ground-truth id. The demos and the "when" come from dataset/groundTruth.ts, which
// the app's tutorial and the e2e suite share, so the copy lives here. A case with no entry isn't
// shown.

export interface AgentCase {
  /** Replaces the ground truth's "when", where the demo's ending is more specific. */
  when?: string;
  /** "When …, then …" */
  then: string;
  /** What the card says once the agent has done it. */
  did: string;
}

export const AGENT_CASES: Record<string, AgentCase> = {
  ansys_solve_stops: { then: 'check the results and SMS me the report', did: 'Report sent by SMS' },
  ae_queue_finishes: { then: 'upload the renders to Drive, if it fails call me', did: 'Renders uploaded to Drive' },
  // The demo dies with a CUDA out-of-memory traceback.
  colab_ends: { when: 'my Colab training crashes', then: 'fix the error and Telegram me', did: 'Fixed. Details on Telegram' },
  rollout_live: { then: 'screenshot it and post it on Slack', did: 'Screenshot posted on Slack' },
  github_overdue: { then: 'cancel it and rerun it', did: 'Workflow cancelled and rerun' },
  comsol_stops: { then: 'export the data and plot it', did: 'Data exported and plotted' },
  no_progress: { then: 'roast me back to work', did: 'That canvas won’t paint itself' },
};
