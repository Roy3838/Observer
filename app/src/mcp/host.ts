// src/mcp/host.ts
//
// The page's end of Observer's MCP server (app/desktop/src/mcp_server.rs, also built into the
// mobile app), which speaks MCP to outside clients and runs each tool call here, through core.ts, as the 'external' surface.
//
//   client ─HTTP─▶ app /mcp ─{op:'call'}─▶ this Channel ─▶ callTool ─▶ mcp_reply
//
// The page attaches once per load; a reload attaches again and the native app fails whatever
// the old page was running. Whether calls arrive at all is the MCP switch's business (mcpSwitch.ts).

import { Channel, invoke } from '@tauri-apps/api/core';
import type { TokenProvider } from '@utils/main_loop';
import { callTool, listTools } from './core';
import getMcpSystemPrompt from './systemPrompt';

/** Mirrors PageMsg in mcp_server.rs. */
type PageMsg =
  | { op: 'call'; id: number; name: string; args: Record<string, unknown> }
  | { op: 'cancel'; id: number };

/** What the tools need from the page, read fresh on every call so a re-login is picked up. */
export interface HostContext {
  getToken: TokenProvider;
  userEmail: string | undefined;
}

let started = false;

/** Attach this page to the native app's MCP server. Desktop and mobile apps; once per page load. */
export function startMcpHost(getContext: () => HostContext): void {
  if (started) return;
  started = true;

  const running = new Map<number, AbortController>();
  const channel = new Channel<PageMsg>();
  channel.onmessage = async message => {
    if (message.op === 'cancel') {
      running.get(message.id)?.abort();
      return;
    }
    const controller = new AbortController();
    running.set(message.id, controller);
    const result = await callTool(message.name, message.args, {
      surface: 'external',
      signal: controller.signal,
      getToken: () => getContext().getToken(),
      userEmail: () => getContext().userEmail,
    });
    running.delete(message.id);
    // A cancelled call was already answered by the native app.
    if (!controller.signal.aborted) invoke('mcp_reply', { id: message.id, result }).catch(() => {});
  };

  const tools = listTools('external').map(t => ({ name: t.name, description: t.description, inputSchema: t.parameters }));
  invoke('mcp_attach', { channel, tools, instructions: getMcpSystemPrompt() })
    .catch(error => console.error('MCP: could not attach to the app', error));
}
