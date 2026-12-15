// Desktop only: the app's sign-in (app/desktop/src/auth.rs, crates/observe-auth). The `observe`
// CLI links the same crate and reads the same auth.json, so one sign-in covers the app,
// `observe mcp` and the terminal. Nothing is cached here: the saved sign-in is always the answer,
// even after someone signs in or out in a terminal.
import { invoke, Channel } from '@tauri-apps/api/core';

export interface DesktopUser {
  signed_in: boolean;
  sub?: string | null;
  email?: string | null;
  name?: string | null;
  picture?: string | null;
}

export interface DeviceCode {
  url: string;
  code: string;
}

/** A valid access token, or undefined when nobody is signed in. `refresh` forces a new one. */
export async function desktopToken(refresh = false): Promise<string | undefined> {
  return (await invoke<string | null>('auth_token', { refresh })) ?? undefined;
}

export const desktopUser = () => invoke<DesktopUser>('auth_user');

/** Sign in with a device code (the browser opens by itself). False if it was cancelled. */
export function desktopLogin(onCode: (code: DeviceCode) => void): Promise<boolean> {
  const channel = new Channel<DeviceCode>();
  channel.onmessage = onCode;
  return invoke<boolean>('auth_login', { onCode: channel });
}

export const cancelDesktopLogin = () => invoke<void>('auth_login_cancel');

export const desktopLogout = () => invoke<void>('auth_logout');

const authChangedListeners = new Set<() => void>();

/** Called when the sign-in changed outside AuthContext (setup signed the user in). */
export function onAuthChanged(listener: () => void): () => void {
  authChangedListeners.add(listener);
  return () => authChangedListeners.delete(listener);
}

export function notifyAuthChanged() {
  authChangedListeners.forEach((l) => l());
}
