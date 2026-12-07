// src/mcp/bridge.ts
//
// Observer as an MCP server for outside clients (Claude Code, the MCP Inspector, ...).
//
//   client ─stdio─▶ `observe mcp` ─ws─▶ desktop :3838/mcp ─ws─▶ this page
//
// The tool handlers need this page (IndexedDB, the agent loops, capture), so the MCP server
// runs here and everything outside is a pipe. The desktop relay (app/desktop/src/mcp_relay.rs)
// never reads JSON-RPC: it only tags each frame with the client it belongs to, as
// "<cid>\n<json>". An empty body ("<cid>\n") means that client disconnected.
//
// Only started when Observer runs in MCP mode (`--mcp`, see MCPContext.tsx).
//
// Each client gets its own SDK Server over the same registry the in-app chat uses, except for
// the tools externalTools.ts swaps in (ask_user_info, which can't open a modal here).

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
  type CallToolResult,
  type JSONRPCMessage,
} from '@modelcontextprotocol/sdk/types.js';
import type { TokenProvider } from '@utils/main_loop';
import { getExternalTool, getExternalToolSpecs } from './externalTools';
import { startExternalInbox } from './externalInbox';
import { validateArgs } from './validate';
import getMcpSystemPrompt from './systemPrompt';

const HOST_URL = 'ws://127.0.0.1:3838/mcp/host';
const MIN_BACKOFF_MS = 1000;
const MAX_BACKOFF_MS = 10000;
/** How often a running tool call tells the client it's still alive (wait_for_agents can take hours). */
const PROGRESS_EVERY_MS = 30000;

/** One client's end of the shared host socket. */
class ClientTransport implements Transport {
  onclose?: () => void;
  onerror?: (error: Error) => void;
  onmessage?: (message: JSONRPCMessage) => void;

  constructor(private readonly cid: string, private readonly socket: WebSocket) {}

  async start(): Promise<void> {}

  async send(message: JSONRPCMessage): Promise<void> {
    if (this.socket.readyState !== WebSocket.OPEN) throw new Error('Observer MCP bridge is disconnected');
    this.socket.send(`${this.cid}\n${JSON.stringify(message)}`);
  }

  async close(): Promise<void> {
    this.onclose?.();
  }
}

/** What the tools need from the page, read fresh on every call so a re-login is picked up. */
export interface BridgeContext {
  getToken: TokenProvider;
  userEmail: string | undefined;
}

function createServer(getContext: () => BridgeContext): Server {
  const server = new Server(
    { name: 'observer', version: '1.0.0' },
    { capabilities: { tools: {} }, instructions: getMcpSystemPrompt() },
  );

  server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: getExternalToolSpecs().map(({ function: f }) => ({
      name: f.name,
      description: f.description,
      inputSchema: f.parameters,
    })),
  }));

  server.setRequestHandler(CallToolRequestSchema, async (request, extra): Promise<CallToolResult> => {
    const { name, arguments: args } = request.params;
    const tool = getExternalTool(name);
    if (!tool) return errorResult(`Unknown tool: ${name}`);
    const validation = validateArgs(tool, JSON.stringify(args ?? {}));
    if (!validation.ok) return errorResult(validation.error ?? 'Invalid arguments');

    // Clients that asked for progress reset their request timeout on each notification, so a
    // long call (wait_for_agents) isn't cut off while it's still working.
    const progressToken = request.params._meta?.progressToken;
    let progress = 0;
    const keepAlive = progressToken === undefined ? undefined : setInterval(() => {
      extra.sendNotification({ method: 'notifications/progress', params: { progressToken, progress: ++progress } })
        .catch(() => {});
    }, PROGRESS_EVERY_MS);

    let result;
    try {
      result = await tool.execute(validation.value, {
        getToken: () => getContext().getToken(),
        userEmail: () => getContext().userEmail,
        signal: extra.signal,
      });
    } catch (e) {
      return errorResult(e instanceof Error ? e.message : String(e));
    } finally {
      clearInterval(keepAlive);
    }
    if (result.error) return errorResult(result.error);

    const content: CallToolResult['content'] = [{ type: 'text', text: JSON.stringify(result.data ?? {}) }];
    for (const url of result.images ?? []) {
      const match = /^data:([^;]+);base64,(.*)$/s.exec(url);
      if (match) content.push({ type: 'image', mimeType: match[1], data: match[2] });
    }
    return { content };
  });

  return server;
}

function errorResult(message: string): CallToolResult {
  return { content: [{ type: 'text', text: JSON.stringify({ error: message }) }], isError: true };
}

let started = false;

/** Connect this page to the desktop relay and serve MCP to every client it forwards. */
export function startMcpBridge(getContext: () => BridgeContext): void {
  if (started) return;
  started = true;
  // From now on agents' mcp() goes to outside clients (wait_for_agents), not the in-app chat.
  startExternalInbox();
  let backoff = MIN_BACKOFF_MS;
  let stopped = false;
  let current: WebSocket | undefined;

  // The relay lets the newest page connection take over, so a hot-reloaded copy of this module
  // must close the old one's socket, or the two would keep replacing each other.
  import.meta.hot?.dispose(() => {
    stopped = true;
    current?.close();
  });

  const connect = () => {
    if (stopped) return;
    const socket = new WebSocket(HOST_URL);
    current = socket;
    const clients = new Map<string, ClientTransport>();

    socket.onopen = () => {
      backoff = MIN_BACKOFF_MS;
    };

    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return;
      const split = event.data.indexOf('\n');
      if (split < 0) return;
      const cid = event.data.slice(0, split);
      const body = event.data.slice(split + 1);

      let transport = clients.get(cid);
      if (!body) {
        // The client went away.
        transport?.close();
        clients.delete(cid);
        return;
      }
      if (!transport) {
        const created = new ClientTransport(cid, socket);
        clients.set(cid, created);
        createServer(getContext).connect(created);
        transport = created;
      }

      let message: JSONRPCMessage;
      try {
        message = JSON.parse(body);
      } catch {
        return;
      }
      transport.onmessage?.(message);
    };

    socket.onclose = () => {
      for (const transport of clients.values()) transport.close();
      clients.clear();
      setTimeout(connect, backoff);
      backoff = Math.min(backoff * 2, MAX_BACKOFF_MS);
    };
  };

  connect();
}
