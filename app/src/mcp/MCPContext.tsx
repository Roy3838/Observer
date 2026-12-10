// src/mcp/MCPContext.tsx
//
// App-level provider for the MCP conversation. Mounting the useMCP state HERE (once, high
// in the tree) instead of inside MCP.tsx gives us two things at once:
//   1. A single shared conversation — open the MCP UI from GetStarted or the modal and it's
//      the same wire/messages, so users keep their progress as they move around the app.
//   2. A stable home for the async agentic loop — the provider never unmounts, so a run
//      keeps updating state even if the user closes the modal mid-flight.
//
// MCP.tsx is a pure consumer via useMCPContext().

import React, { createContext, useContext, useEffect, useRef, useState } from 'react';
import type { TokenProvider } from '@utils/main_loop';
import { useMCP, type UseMCPReturn } from './useMCP';
import { useRemoteControl, type RemoteControlState } from './useRemoteControl';
import { useAgentWake } from './agentWake';
import UserInfoModal from '@components/AICreator/UserInfoModal';
import PipDebugPanel from '@components/debug/PipDebugPanel';
import { isMobile, isTauri } from '@utils/platform';
import { watchMcpSwitch } from './mcpSwitch';
import { startMcpHost } from './host';
import { startExternalInbox } from './externalInbox';

const DEFAULT_MODEL = 'gemini-2.5-flash-lite-free';

interface MCPContextValue extends UseMCPReturn {
  modelName: string;
  setModelName: (name: string) => void;
  /** Remote control (WhatsApp/Telegram) status + on/off, rendered by the settings card. */
  remote: RemoteControlState;
}

const MCPContext = createContext<MCPContextValue | null>(null);

interface MCPProviderProps {
  getToken: TokenProvider;
  isUsingObServer: boolean;
  /** The signed-in user's email, for outside MCP clients (ask_user_info channel='email'). */
  userEmail?: string;
  children: React.ReactNode;
}

export const MCPProvider: React.FC<MCPProviderProps> = ({ getToken, isUsingObServer, userEmail, children }) => {
  const [modelName, setModelName] = useState(DEFAULT_MODEL);
  const mcp = useMCP({
    getToken,
    isUsingObServer,
    modelName,
  });
  // Messages from the user's linked WhatsApp/Telegram land in this same conversation.
  const remote = useRemoteControl(mcp, getToken);
  // So do messages from agents (mcp() in agent code), once the MCP is idle.
  useAgentWake(mcp);
  // Refs so the hooks below always reach this render's mcp, getToken and userEmail.
  const latestRef = useRef({ mcp: { ...mcp, modelName }, getToken, userEmail });
  latestRef.current = { mcp: { ...mcp, modelName }, getToken, userEmail };
  // End-to-end suite hooks (app/e2e), only when served with VITE_E2E=1.
  useEffect(() => {
    if (import.meta.env.VITE_E2E !== '1') return;
    import('./e2e').then(m => m.installE2EHooks({
      mcp: () => latestRef.current.mcp,
      getToken: () => latestRef.current.getToken,
    }));
  }, []);
  // Outside MCP clients (Claude Code, `observe mcp`) reach these same tools through the
  // native app's MCP server while the MCP switch is on: the desktop app's on this computer, the
  // mobile app's from a computer on the same Wi-Fi. See host.ts and mcpSwitch.ts.
  useEffect(() => {
    if (!isTauri()) return;
    watchMcpSwitch();
    startExternalInbox();
    startMcpHost(() => latestRef.current);
  }, []);
  return (
    <MCPContext.Provider value={{ ...mcp, modelName, setModelName, remote }}>
      {children}
      {/* Hosted here, not in MCP.tsx: a run survives closing the chat panel, and RecipeSplash
          closes itself right after send() — so the modal must outlive both. */}
      {/* Dev-only: the two ways to feed the mobile status PiP, side by side. */}
      {import.meta.env.DEV && isMobile() && <PipDebugPanel />}
      {mcp.pendingUserInfo && (
        <UserInfoModal key={mcp.pendingUserInfo.requestId} req={mcp.pendingUserInfo} onResolve={mcp.resolveUserInfo} remote={remote} />
      )}
    </MCPContext.Provider>
  );
};

export function useMCPContext(): MCPContextValue {
  const ctx = useContext(MCPContext);
  if (!ctx) {
    throw new Error('useMCPContext must be used within an <MCPProvider>');
  }
  return ctx;
}
