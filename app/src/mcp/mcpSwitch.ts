// src/mcp/mcpSwitch.ts
//
// The page's view of the MCP switch (desktop and mobile apps). The native app owns it and saves
// it (mcp_server.rs): on, outside MCP clients drive Observer and the in-app chat is locked; off,
// the chat drives it. `observe mcp` turns it on.

import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';

let on = false;
let watching = false;
const listeners = new Set<() => void>();

function update(value: boolean): void {
  if (value === on) return;
  on = value;
  for (const listener of listeners) listener();
}

/** Start following the switch. Called once in the native apps, by MCPProvider. */
export function watchMcpSwitch(): void {
  if (watching) return;
  watching = true;
  invoke<boolean>('get_mcp_enabled').then(update).catch(() => {});
  listen<boolean>('mcp-enabled-changed', event => update(event.payload)).catch(() => {});
}

/** Whether outside MCP clients are driving Observer (always false on the web). */
export function isMcpOn(): boolean {
  return on;
}

export function subscribeMcpSwitch(listener: () => void): () => void {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

/** Flip the switch. The native app saves it and announces the change back. */
export function setMcpOn(value: boolean): Promise<void> {
  return invoke('set_mcp_enabled', { enabled: value });
}
