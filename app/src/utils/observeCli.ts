// Desktop only: sign-in and setup through the bundled `observe` CLI
// (app/desktop/src/observe_cli.rs). The app, `observe mcp` and the terminal share one sign-in
// (the CLI's device-code flow) and one decision-model setup (cli/src/setup.rs).
import { invoke, Channel } from '@tauri-apps/api/core';

export type SetupChoice = 1 | 2 | 3;

export interface ObserveUser {
  signed_in: boolean;
  sub?: string | null;
  email?: string | null;
  name?: string | null;
  picture?: string | null;
}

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

// --- tokens -------------------------------------------------------------------------------------

let cached: { token: string; expiresAt: number } | null = null;
let inflight: Promise<string | undefined> | null = null;
const signedOutListeners = new Set<() => void>();

/** Called when a token request finds nobody signed in (e.g. the sign-in expired). */
export function onSignedOut(listener: () => void): () => void {
  signedOutListeners.add(listener);
  return () => signedOutListeners.delete(listener);
}

const authChangedListeners = new Set<() => void>();

/** Called when the sign-in may have changed (e.g. setup signed the user in). */
export function onAuthChanged(listener: () => void): () => void {
  authChangedListeners.add(listener);
  return () => authChangedListeners.delete(listener);
}

export function notifyAuthChanged() {
  cached = null;
  authChangedListeners.forEach((l) => l());
}

export function clearTokenCache() {
  cached = null;
}

/**
 * A valid access token, or undefined when signed out. Cached until a minute before it expires,
 * so agent loops don't start a process per request; `observe` refreshes it under a lock.
 */
export async function observeToken(refresh = false): Promise<string | undefined> {
  const now = Date.now() / 1000;
  if (!refresh && cached && cached.expiresAt - 60 > now) return cached.token;
  if (!refresh && inflight) return inflight;
  const request = (async () => {
    try {
      const result = await invoke<{ access_token: string; expires_at: number } | null>('observe_auth_token', { refresh });
      if (!result) {
        cached = null;
        signedOutListeners.forEach((l) => l());
        return undefined;
      }
      cached = { token: result.access_token, expiresAt: result.expires_at };
      return result.access_token;
    } finally {
      if (!refresh) inflight = null;
    }
  })();
  if (!refresh) inflight = request;
  return request;
}

export const observeUser = () => invoke<ObserveUser>('observe_auth_user');

export async function observeLogout() {
  clearTokenCache();
  await invoke('observe_auth_logout');
}

/** Sign in with a device code. Resolves with the exit code (0 = signed in). */
export async function observeLogin(onEvent: (e: ObserveEvent) => void): Promise<number> {
  const channel = new Channel<ObserveEvent>();
  channel.onmessage = onEvent;
  clearTokenCache();
  return invoke<number>('observe_auth_login', { onEvent: channel });
}

// --- setup --------------------------------------------------------------------------------------

export const setupStatus = () => invoke<SetupStatus>('observe_setup_status');

/** Run (or follow) setup. Resolves with the exit code (0 = everything worked). */
export async function runSetup(choice: SetupChoice, onEvent: (e: ObserveEvent) => void): Promise<number> {
  const channel = new Channel<ObserveEvent>();
  channel.onmessage = onEvent;
  clearTokenCache();
  return invoke<number>('observe_setup_run', { choice, onEvent: channel });
}

export const cancelObserve = (what: 'login' | 'setup') => invoke('observe_cancel', { what });

export const launchedForMcp = () => invoke<boolean>('launched_for_mcp').catch(() => false);

export function formatBytes(n: number): string {
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`;
}
