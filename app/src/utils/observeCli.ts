// Desktop only: first-launch setup through the bundled `observe` CLI (app/desktop/src/observe_cli.rs,
// cli/src/setup.rs). The app, `observe mcp` and the terminal share one decision-model choice.
// Sign-in is utils/desktopAuth.ts.
import { invoke, Channel } from '@tauri-apps/api/core';

export type SetupChoice = 1 | 2 | 3;

export interface SetupStatus {
  decision_model: 'local' | 'cloud' | null;
  source: 'chosen' | 'inferred' | null;
  choice: SetupChoice | null;
  signed_in: boolean;
  email: string | null;
  login: { state: 'pending' | 'failed' | 'signed_in' | 'signed_out'; url?: string; code?: string; error?: string; email?: string };
  onejev: {
    state: 'ready' | 'downloading' | 'interrupted' | 'failed' | 'missing';
    ready: boolean;
    bytes: number;
    total: number;
    error: string | null;
  };
  running: boolean;
  needs_setup: boolean;
  reason: 'no_choice' | 'signed_out' | 'download_failed' | 'download_interrupted' | 'model_missing' | null;
  setup_required: { choices: Record<string, string>; commands: Record<string, string>; say: string } | null;
}

export type ObserveEvent =
  | { event: 'choice'; choice: SetupChoice; decision_model: 'local' | 'cloud'; following: boolean }
  | { event: 'code'; url: string; code: string }
  | { event: 'signed_in'; email?: string | null; name?: string | null; existing?: boolean }
  | { event: 'progress'; bytes: number; total: number }
  | { event: 'downloaded'; bytes: number; existing: boolean }
  | { event: 'error'; part?: 'login' | 'download' | 'setup'; message: string }
  | { event: 'done'; ok: boolean };

export const SETUP_CHOICES: { choice: SetupChoice; title: string; detail: string }[] = [
  { choice: 1, title: 'Sign in + local decision model', detail: 'Recommended. Decisions run on this computer; OneJev (1.3 GB) downloads while you sign in.' },
  { choice: 2, title: 'Sign in, cloud decision model', detail: 'Nothing to download. Decisions run on Observer’s servers.' },
  { choice: 3, title: 'Local decision model, no sign-in', detail: 'Downloads OneJev (1.3 GB). No account.' },
];

export const NOTIFICATIONS_NOTE = 'Signing in unlocks email, Telegram, SMS, WhatsApp and voice-call notifications.';

export const setupStatus = () => invoke<SetupStatus>('observe_setup_status');

/** Run (or follow) setup. Resolves with the exit code (0 = everything worked). */
export async function runSetup(choice: SetupChoice, onEvent: (e: ObserveEvent) => void): Promise<number> {
  const channel = new Channel<ObserveEvent>();
  channel.onmessage = onEvent;
  return invoke<number>('observe_setup_run', { choice, onEvent: channel });
}

export const cancelSetup = () => invoke<void>('observe_setup_cancel');

export const launchedForMcp = () => invoke<boolean>('launched_for_mcp').catch(() => false);

export function formatBytes(n: number): string {
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`;
}
