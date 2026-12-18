import React, { useState, useMemo, useEffect } from 'react';
import Modal from '@components/EditAgent/Modal';
import {
  X, Mail, MessageSquare, MessageSquareQuote, Bell, Monitor, MessageCircle,
  MessageSquarePlus, CheckCircle, XCircle, Loader2, Save, SquarePen, PlayCircle,
  StopCircle, Hourglass, Video, VideoOff, Tag, Info, MousePointer, Phone, Zap, Brain, PartyPopper, Volume2, Lock, LockOpen, Bot
} from 'lucide-react';
import { WhatsAppIcon, DiscordIcon } from './icons';
import type { TokenProvider } from '@utils/main_loop';
import type { WhitelistChannel } from '@utils/logging';
import * as utils from '@utils/handlers/utils';
import { getAgent } from '@utils/agent_database';
import { wakeMCP } from '../../mcp/agentWake';
import CodeMirror from '@uiw/react-codemirror';
import { javascript } from '@codemirror/lang-javascript';
import { EditorView, Decoration, ViewPlugin, DecorationSet, ViewUpdate } from '@codemirror/view';
import { vscodeDark } from '@uiw/codemirror-theme-vscode';

interface ToolsModalProps {
  isOpen: boolean;
  onClose: () => void;
  code: string;
  agentName: string;
  agentId: string;
  getToken?: TokenProvider;
  onCodeChange?: (newCode: string) => void;
}

// Tool type definitions
interface ToolConfig {
  id: string;
  name: string;
  functionName: string;
  icon: React.ElementType;
  description: string;
  isTestable: boolean;
  parameters?: {
    name: string;
    description: string;
  }[];
  testMessage?: string;
  warning?: string;
  infoMessage?: string;
}

interface ToolCall {
  id: string;           // unique id for this specific call
  toolId: string;       // which tool (sendEmail, etc)
  functionName: string;
  args: string[];       // raw argument strings from code
  lineNumber: number;
  startIndex: number;
  endIndex: number;
  isTestable: boolean;
  category: 'always' | 'conditional';  // when this tool runs
}

interface TestResult {
  success: boolean;
  message: string;
}

// All tools configuration - wrapped in function to avoid module initialization issues
function getAllTools(channel?: WhitelistChannel): ToolConfig[] {
  return [
    // Testable notification tools
    {
      id: 'sendEmail',
      name: 'sendEmail()',
      functionName: 'sendEmail',
      icon: Mail,
      description: 'Send an email notification',
      isTestable: true,
      parameters: [
        { name: 'email', description: 'Email address' },
        { name: 'message', description: 'Email message content' }
      ],
      testMessage: 'This is a test from Observer!'
    },
    {
      id: 'sendWhatsapp',
      name: 'sendWhatsapp()',
      functionName: 'sendWhatsapp',
      icon: WhatsAppIcon,
      description: 'Send a WhatsApp message',
      isTestable: true,
      parameters: [
        { name: 'code', description: 'Your 4-word Observer code (not a phone number)' },
        { name: 'message', description: 'Message content' }
      ],
      testMessage: 'This is a test from Observer!',
      warning: channel !== 'sms' && channel !== 'voice' ? '⚠️ IMPORTANT: Connect your code by sending it to +1 (555) 783-4727 on WhatsApp. WhatsApp alerts pause 24h after your last message to the bot.' : undefined
    },
    {
      id: 'sendPushover',
      name: 'sendPushover()',
      functionName: 'sendPushover',
      icon: Bell,
      description: 'Send a Pushover notification',
      isTestable: true,
      parameters: [
        { name: 'user_token', description: 'Pushover user token' },
        { name: 'message', description: 'Notification message' },
        { name: 'title', description: 'Notification title' }
      ],
      testMessage: 'This is a test from Observer!'
    },
    {
      id: 'sendDiscord',
      name: 'sendDiscord()',
      functionName: 'sendDiscord',
      icon: DiscordIcon,
      description: 'Send a Discord webhook message',
      isTestable: true,
      parameters: [
        { name: 'webhook_url', description: 'Discord webhook URL' },
        { name: 'message', description: 'Message content' }
      ],
      testMessage: 'This is a test from Observer!'
    },
    {
      id: 'sendTelegram',
      name: 'sendTelegram()',
      functionName: 'sendTelegram',
      icon: MessageCircle,
      description: 'Send a Telegram message',
      isTestable: true,
      parameters: [
        { name: 'chat_id', description: 'Your 4-word Telegram code (Settings)' },
        { name: 'message', description: 'Message content' }
      ],
      testMessage: 'This is a test from Observer!',
      infoMessage: 'ℹ️ Use your Telegram code from Settings — scan its QR once to link your chat'
    },
    {
      id: 'sendSms',
      name: 'sendSms()',
      functionName: 'sendSms',
      icon: MessageSquarePlus,
      description: 'Send an SMS message',
      isTestable: true,
      parameters: [
        { name: 'code', description: 'Your 4-word Observer code (not a phone number)' },
        { name: 'message', description: 'SMS content' }
      ],
      testMessage: 'This is a test from Observer!',
      warning: channel !== 'whatsapp' ? '⚠️ IMPORTANT: Connect your SMS code by texting it to +1 (863) 208-5341. SMS to US/Canada numbers is paused until carrier (A2P) registration is approved.' : undefined
    },
    {
      id: 'call',
      name: 'call()',
      functionName: 'call',
      icon: Phone,
      description: 'Make an automated phone call',
      isTestable: true,
      parameters: [
        { name: 'code', description: 'Your 4-word Observer code (not a phone number)' },
        { name: 'message', description: 'Message to speak during call' }
      ],
      testMessage: 'This is a test call from Observer!',
      warning: channel !== 'whatsapp' ? '⚠️ IMPORTANT: Connect your code first: text your SMS code to +1 (863) 208-5341, or send your WhatsApp code to +1 (555) 783-4727 on WhatsApp.' : undefined
    },
    {
      id: 'notify',
      name: 'notify()',
      functionName: 'notify',
      icon: Bell,
      description: 'Send a browser notification',
      isTestable: true,
      parameters: [
        { name: 'title', description: 'Notification title' },
        { name: 'options', description: 'Notification options object' }
      ],
      testMessage: 'Browser notifications working!',
      warning: '⚠️ IMPORTANT: Some browsers block notifications. Check your browser settings if this doesn\'t work.'
    },
    {
      id: 'ask',
      name: 'ask()',
      functionName: 'ask',
      icon: MessageSquareQuote,
      description: 'Show a confirmation dialog',
      isTestable: true,
      parameters: [
        { name: 'question', description: 'Question to ask' },
        { name: 'title', description: 'Dialog title' }
      ],
      testMessage: 'Test confirmation - Is this working?'
    },
    {
      id: 'message',
      name: 'message()',
      functionName: 'message',
      icon: MessageSquare,
      description: 'Show a system message dialog',
      isTestable: true,
      parameters: [
        { name: 'message', description: 'Message content' },
        { name: 'title', description: 'Dialog title' }
      ],
      testMessage: 'Test from Observer - Messages working!'
    },
    {
      id: 'system_notify',
      name: 'system_notify()',
      functionName: 'system_notify',
      icon: Bell,
      description: 'Send a system notification',
      isTestable: true,
      parameters: [
        { name: 'body', description: 'Notification body' },
        { name: 'title', description: 'Notification title' }
      ],
      testMessage: 'System notifications working!'
    },
    {
      id: 'overlay',
      name: 'overlay()',
      functionName: 'overlay',
      icon: Monitor,
      description: 'Show an overlay message',
      isTestable: true,
      parameters: [
        { name: 'body', description: 'Overlay message content' }
      ],
      testMessage: 'Test from Observer - Overlay working!'
    },
    {
      id: 'click',
      name: 'click()',
      functionName: 'click',
      icon: MousePointer,
      description: 'Trigger mouse click at cursor position',
      isTestable: true,
      parameters: [],
      testMessage: '',
      warning: '⚠️ IMPORTANT: Position mouse on a button that the agent will click.'
    },
    {
      id: 'celebrate',
      name: 'celebrate()',
      functionName: 'celebrate',
      icon: PartyPopper,
      description: 'Trigger a celebration animation in the Observer UI',
      isTestable: true,
      parameters: [],
      testMessage: ''
    },
    {
      id: 'mcp',
      name: 'mcp()',
      functionName: 'mcp',
      icon: Bot,
      description: "Wake Observer's MCP with a message, as a new turn in the open chat",
      isTestable: true,
      parameters: [
        { name: 'message', description: 'Note for the MCP' }
      ],
      testMessage: 'Testing mcp() from the Tools panel',
      warning: '⚠️ The MCP answers in its chat, after any turn it is running finishes.'
    },
    {
      id: 'sound',
      name: 'sound()',
      functionName: 'sound',
      icon: Volume2,
      description: 'Play a notification sound',
      isTestable: true,
      parameters: [
        { name: 'name', description: 'Bundled sound name (ping) or a URL' },
        { name: 'volume', description: 'Volume from 0 to 1 (default 0.5)' }
      ],
      testMessage: 'ping',
      warning: '⚠️ Repeat calls within 3s are skipped by the anti-spam cooldown.'
    },
    {
      id: 'lockPhone',
      name: 'lockPhone()',
      functionName: 'lockPhone',
      icon: Lock,
      description: 'Block every other app on this phone until unlockPhone() or the timeout',
      isTestable: true,
      parameters: [
        { name: 'reason', description: 'Shown on the lock screen' },
        { name: 'minutes', description: 'Auto-unlock after this many minutes (default 30, max 720)' }
      ],
      testMessage: 'Testing lockPhone()',
      warning: '⚠️ Mobile app only (iOS 16+ / Android). The test locks for 1 minute unless you set minutes. Emergency unlock: tap twice on iOS, hold 5s on Android.'
    },
    {
      id: 'unlockPhone',
      name: 'unlockPhone()',
      functionName: 'unlockPhone',
      icon: LockOpen,
      description: 'Remove a lock set by lockPhone()',
      isTestable: true,
      parameters: [],
      testMessage: ''
    },

    // Non-testable tools (info only)
    {
      id: 'getMemory',
      name: 'getMemory()',
      functionName: 'getMemory',
      icon: Save,
      description: 'Retrieve stored memory from an agent',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'Agent ID (defaults to current agent)' }
      ]
    },
    {
      id: 'setMemory',
      name: 'setMemory()',
      functionName: 'setMemory',
      icon: SquarePen,
      description: 'Replace stored memory for an agent',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'Agent ID (defaults to current agent)' },
        { name: 'content', description: 'Memory content to store' }
      ]
    },
    {
      id: 'appendMemory',
      name: 'appendMemory()',
      functionName: 'appendMemory',
      icon: SquarePen,
      description: 'Add to existing memory for an agent',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'Agent ID (defaults to current agent)' },
        { name: 'content', description: 'Content to append' }
      ]
    },
    {
      id: 'getImageMemory',
      name: 'getImageMemory()',
      functionName: 'getImageMemory',
      icon: Save,
      description: 'Retrieve stored images from an agent',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'Agent ID (defaults to current agent)' }
      ]
    },
    {
      id: 'setImageMemory',
      name: 'setImageMemory()',
      functionName: 'setImageMemory',
      icon: Save,
      description: 'Set images in agent memory',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'Agent ID (defaults to current agent)' },
        { name: 'images', description: 'Array of base64 images' }
      ]
    },
    {
      id: 'appendImageMemory',
      name: 'appendImageMemory()',
      functionName: 'appendImageMemory',
      icon: Save,
      description: 'Add images to agent memory',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'Agent ID (defaults to current agent)' },
        { name: 'images', description: 'Array of base64 images to append' }
      ]
    },
    {
      id: 'startAgent',
      name: 'startAgent()',
      functionName: 'startAgent',
      icon: PlayCircle,
      description: 'Start another agent',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'ID of agent to start' }
      ]
    },
    {
      id: 'stopAgent',
      name: 'stopAgent()',
      functionName: 'stopAgent',
      icon: StopCircle,
      description: 'Stop another agent',
      isTestable: false,
      parameters: [
        { name: 'agentId', description: 'ID of agent to stop' }
      ]
    },
    {
      id: 'time',
      name: 'time()',
      functionName: 'time',
      icon: Hourglass,
      description: 'Get the current time',
      isTestable: false,
      parameters: []
    },
    {
      id: 'sleep',
      name: 'sleep()',
      functionName: 'sleep',
      icon: Hourglass,
      description: 'Wait for specified milliseconds',
      isTestable: false,
      parameters: [
        { name: 'ms', description: 'Milliseconds to wait' }
      ]
    },
    {
      id: 'startClip',
      name: 'startClip()',
      functionName: 'startClip',
      icon: Video,
      description: 'Start recording video',
      isTestable: false,
      parameters: []
    },
    {
      id: 'stopClip',
      name: 'stopClip()',
      functionName: 'stopClip',
      icon: VideoOff,
      description: 'Stop recording video',
      isTestable: false,
      parameters: []
    },
    {
      id: 'markClip',
      name: 'markClip()',
      functionName: 'markClip',
      icon: Tag,
      description: 'Add a label to active recording',
      isTestable: false,
      parameters: [
        { name: 'label', description: 'Label text for the clip' }
      ]
    }
  ];
}

// Helper: Smart argument parser that respects strings and nested structures
function parseArguments(argsString: string): string[] {
  if (!argsString || argsString.trim().length === 0) {
    return [];
  }

  const args: string[] = [];
  let currentArg = '';
  let inString = false;
  let stringChar = '';
  let depth = 0; // Track nesting of (), [], {}
  let escapeNext = false;

  for (let i = 0; i < argsString.length; i++) {
    const char = argsString[i];

    // Handle escape sequences
    if (escapeNext) {
      currentArg += char;
      escapeNext = false;
      continue;
    }

    if (char === '\\') {
      currentArg += char;
      escapeNext = true;
      continue;
    }

    // Handle string boundaries
    if ((char === '"' || char === "'" || char === '`') && !inString) {
      inString = true;
      stringChar = char;
      currentArg += char;
      continue;
    }

    if (char === stringChar && inString) {
      inString = false;
      stringChar = '';
      currentArg += char;
      continue;
    }

    // If we're inside a string, just add the character
    if (inString) {
      currentArg += char;
      continue;
    }

    // Track nesting depth for parentheses, brackets, braces
    if (char === '(' || char === '[' || char === '{') {
      depth++;
      currentArg += char;
      continue;
    }

    if (char === ')' || char === ']' || char === '}') {
      depth--;
      currentArg += char;
      continue;
    }

    // Split on comma only if we're at top level and not in a string
    if (char === ',' && depth === 0 && !inString) {
      const trimmed = currentArg.trim();
      if (trimmed.length > 0) {
        args.push(trimmed);
      }
      currentArg = '';
      continue;
    }

    // Add character to current argument
    currentArg += char;
  }

  // Add the last argument
  const trimmed = currentArg.trim();
  if (trimmed.length > 0) {
    args.push(trimmed);
  }

  return args;
}

// Helper: Extract full function call including nested parentheses
function extractFunctionCall(code: string, startPos: number): { argsString: string; endPos: number } | null {
  // Find the opening parenthesis
  let pos = startPos;
  while (pos < code.length && code[pos] !== '(') {
    pos++;
  }

  if (pos >= code.length) return null;

  const openParenPos = pos;
  pos++; // Move past opening paren

  let depth = 1;
  let inString = false;
  let stringChar = '';
  let escapeNext = false;

  // Find the matching closing parenthesis
  while (pos < code.length && depth > 0) {
    const char = code[pos];

    if (escapeNext) {
      escapeNext = false;
      pos++;
      continue;
    }

    if (char === '\\') {
      escapeNext = true;
      pos++;
      continue;
    }

    // Handle string boundaries
    if ((char === '"' || char === "'" || char === '`') && !inString) {
      inString = true;
      stringChar = char;
    } else if (char === stringChar && inString) {
      inString = false;
      stringChar = '';
    } else if (!inString) {
      // Only count parens outside of strings
      if (char === '(') {
        depth++;
      } else if (char === ')') {
        depth--;
      }
    }

    pos++;
  }

  if (depth !== 0) return null; // Unmatched parentheses

  // Extract the arguments string (between the parentheses)
  const argsString = code.substring(openParenPos + 1, pos - 1);

  return { argsString, endPos: pos };
}

// Group tool calls by category
interface GroupedToolCalls {
  always: ToolCall[];
  conditional: ToolCall[];
}

function groupToolCallsByCategory(calls: ToolCall[]): GroupedToolCalls {
  return {
    always: calls.filter(call => call.category === 'always'),
    conditional: calls.filter(call => call.category === 'conditional')
  };
}

// Parse code to find all tool calls
function parseToolCalls(code: string, channel?: WhitelistChannel): ToolCall[] {
  const calls: ToolCall[] = [];
  const ALL_TOOLS = getAllTools(channel);

  // Find the first conditional statement position
  const conditionalRegex = /\b(if|while|for|try)\s*\(/g;
  const firstConditionalMatch = conditionalRegex.exec(code);
  const firstConditionalIndex = firstConditionalMatch ? firstConditionalMatch.index : Infinity;

  ALL_TOOLS.forEach(tool => {
    // Find function name occurrences
    const regex = new RegExp(`\\b${tool.functionName}\\s*\\(`, 'g');
    let match;

    while ((match = regex.exec(code)) !== null) {
      const startIndex = match.index;

      // Extract the full function call with nested parens
      const extraction = extractFunctionCall(code, startIndex + tool.functionName.length);

      if (!extraction) continue;

      const { argsString, endPos } = extraction;

      // Find line number
      const beforeMatch = code.substring(0, startIndex);
      const lineNumber = beforeMatch.split('\n').length;

      // Parse arguments using smart parser
      const args = parseArguments(argsString);

      // Create unique ID for this call
      const callId = `${tool.id}_line${lineNumber}_${startIndex}`;

      // Determine category: before first conditional = 'always', after = 'conditional'
      const category: 'always' | 'conditional' = startIndex < firstConditionalIndex ? 'always' : 'conditional';

      calls.push({
        id: callId,
        toolId: tool.id,
        functionName: tool.functionName,
        args,
        lineNumber,
        startIndex: startIndex,
        endIndex: endPos,
        isTestable: tool.isTestable,
        category
      });
    }
  });

  // Sort by position in code
  return calls.sort((a, b) => a.startIndex - b.startIndex);
}

// Create CodeMirror extension for highlighting and clicking tools
function createToolHighlightExtension(toolCalls: ToolCall[], onToolClick: (call: ToolCall, event?: MouseEvent) => void) {
  const toolDecorations = ViewPlugin.fromClass(
    class {
      decorations: DecorationSet;

      constructor(view: EditorView) {
        this.decorations = this.buildDecorations(view);
      }

      update(update: ViewUpdate) {
        if (update.docChanged || update.viewportChanged) {
          this.decorations = this.buildDecorations(update.view);
        }
      }

      buildDecorations(_view: EditorView): DecorationSet {
        const decorations: any[] = [];

        toolCalls.forEach((call) => {
          const mark = Decoration.mark({
            class: call.isTestable
              ? 'cm-tool-testable'
              : 'cm-tool-info',
            attributes: {
              'data-tool-id': call.id,
              style: 'cursor: pointer;'
            }
          });

          decorations.push(mark.range(call.startIndex, call.endIndex));
        });

        return Decoration.set(decorations, true);
      }
    },
    {
      decorations: v => v.decorations
    }
  );

  // Handle clicks on tool decorations
  const clickHandler = EditorView.domEventHandlers({
    click: (event: MouseEvent, _view: EditorView) => {
      const target = event.target as HTMLElement;
      const toolElement = target.closest('[data-tool-id]') as HTMLElement;

      if (toolElement) {
        const toolId = toolElement.getAttribute('data-tool-id');
        const tool = toolCalls.find(t => t.id === toolId);
        if (tool) {
          onToolClick(tool, event);
          event.preventDefault();
          return true;
        }
      }
      return false;
    }
  });

  return [toolDecorations, clickHandler];
}

// Helper: Decode standard JS escape sequences inside string/template literals
function decodeStringEscapes(raw: string): string {
  return raw.replace(
    /\\(\\|"|'|`|\$|n|r|t|b|f|v|0|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|u\{[0-9a-fA-F]+\}|.)/g,
    (_match, seq: string) => {
      switch (seq) {
        case '\\': return '\\';
        case '"': return '"';
        case "'": return "'";
        case '`': return '`';
        case '$': return '$';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'v': return '\v';
        case '0': return '\0';
        default:
          if (seq.startsWith('x') || (seq.startsWith('u') && !seq.startsWith('u{'))) {
            return String.fromCharCode(parseInt(seq.slice(1), 16));
          }
          if (seq.startsWith('u{')) {
            const cp = parseInt(seq.slice(2, -1), 16);
            return cp <= 0x10ffff ? String.fromCodePoint(cp) : _match;
          }
          return seq;
      }
    }
  );
}

// Helper: Look up a flat own key in mockContext (no dotted paths or prototype keys)
function lookupMockVar(expr: string, context: Record<string, unknown>): unknown {
  const key = expr.trim();
  if (!/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(key)) {
    return undefined;
  }
  if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
    return undefined;
  }
  if (Object.prototype.hasOwnProperty.call(context, key)) {
    return context[key];
  }
  return undefined;
}

// Helper: Scan a ${...} interpolation starting after "${" and return its expression and next index
function scanTemplateExpr(text: string, exprStart: number): { expr: string; nextIndex: number } | null {
  let i = exprStart;
  let braceDepth = 1;
  let innerQuote = '';
  let expr = '';

  while (i < text.length && braceDepth > 0) {
    const ch = text[i];
    if (ch === '\\') {
      expr += text.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (innerQuote) {
      if (ch === innerQuote) innerQuote = '';
    } else if (ch === '"' || ch === "'" || ch === '`') {
      innerQuote = ch;
    } else if (ch === '{') {
      braceDepth++;
    } else if (ch === '}') {
      braceDepth--;
      if (braceDepth === 0) {
        return { expr, nextIndex: i + 1 };
      }
    }
    expr += ch;
    i++;
  }
  return null;
}

// Helper: Verify an expression is a single complete quoted/template literal
function isSingleQuotedLiteral(expr: string, quote: '"' | "'" | '`'): boolean {
  if (expr.length < 2 || expr[0] !== quote || expr[expr.length - 1] !== quote) {
    return false;
  }
  let i = 1;
  while (i < expr.length) {
    const ch = expr[i];
    if (ch === '\\') {
      i += 2;
      continue;
    }
    if (quote === '`' && ch === '$' && expr[i + 1] === '{') {
      const scanned = scanTemplateExpr(expr, i + 2);
      if (!scanned) return false;
      i = scanned.nextIndex;
      continue;
    }
    if (ch === quote) {
      return i === expr.length - 1;
    }
    i++;
  }
  return false;
}

// Helper: Split top-level string concatenation on '+' outside quotes and brackets
function splitTopLevelPlus(expr: string): string[] | null {
  const parts: string[] = [];
  let current = '';
  let inQuote = '';
  let templateBraceDepth = 0;
  let depth = 0;
  let i = 0;

  while (i < expr.length) {
    const ch = expr[i];
    if (ch === '\\') {
      current += expr.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (inQuote) {
      current += ch;
      if (inQuote === '`' && ch === '$' && expr[i + 1] === '{') {
        current += '{';
        templateBraceDepth++;
        i += 2;
        continue;
      }
      if (inQuote === '`' && templateBraceDepth > 0) {
        if (ch === '{') templateBraceDepth++;
        else if (ch === '}') templateBraceDepth--;
        i++;
        continue;
      }
      if (ch === inQuote) {
        inQuote = '';
      }
      i++;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') {
      inQuote = ch;
      current += ch;
      i++;
      continue;
    }
    if (ch === '(' || ch === '[' || ch === '{') {
      depth++;
      current += ch;
      i++;
      continue;
    }
    if (ch === ')' || ch === ']' || ch === '}') {
      depth--;
      current += ch;
      i++;
      continue;
    }
    if (ch === '+' && depth === 0) {
      const trimmedPart = current.trim();
      if (!trimmedPart) return null;
      parts.push(trimmedPart);
      current = '';
      i++;
      continue;
    }
    current += ch;
    i++;
  }

  if (parts.length === 0) return null;
  const lastPart = current.trim();
  if (!lastPart) return null;
  parts.push(lastPart);
  return parts;
}

// Helper: Evaluate a backtick template literal only when every ${...} is a known context key
function evaluateTemplateLiteral(trimmed: string, context: Record<string, unknown>): string | null {
  const inner = trimmed.slice(1, -1);
  let output = '';
  let literalSegment = '';
  let i = 0;

  while (i < inner.length) {
    const ch = inner[i];
    if (ch === '\\') {
      literalSegment += inner.slice(i, i + 2);
      i += 2;
      continue;
    }
    if (ch === '$' && inner[i + 1] === '{') {
      output += decodeStringEscapes(literalSegment);
      literalSegment = '';
      const scanned = scanTemplateExpr(inner, i + 2);
      if (!scanned) return null;
      i = scanned.nextIndex;
      const val = lookupMockVar(scanned.expr, context);
      if (val === undefined) {
        return null;
      }
      output += String(val);
      continue;
    }
    literalSegment += ch;
    i++;
  }

  output += decodeStringEscapes(literalSegment);
  return output;
}

function evaluateMockAtom(rawAtom: string, context: Record<string, unknown>): string | null {
  const trimmed = rawAtom.trim();
  if (isSingleQuotedLiteral(trimmed, '"') || isSingleQuotedLiteral(trimmed, "'")) {
    return decodeStringEscapes(trimmed.slice(1, -1));
  }
  if (isSingleQuotedLiteral(trimmed, '`')) {
    return evaluateTemplateLiteral(trimmed, context);
  }
  if (/^(?:-?\d+(?:\.\d+)?|true|false|null|undefined)$/.test(trimmed)) {
    return trimmed;
  }
  const resolved = lookupMockVar(trimmed, context);
  if (resolved !== undefined) {
    return String(resolved);
  }
  return null;
}

// Helper: Safely evaluate tool argument expressions against flat mockContext without code execution
function evaluateMockArg(rawArg: string, context: Record<string, unknown>): string {
  const trimmed = rawArg.trim();
  const concatParts = splitTopLevelPlus(trimmed);
  if (concatParts) {
    const evaluatedParts: string[] = [];
    for (const part of concatParts) {
      const resolvedPart = evaluateMockAtom(part, context);
      if (resolvedPart === null) {
        return rawArg.replace(/['"]/g, '');
      }
      evaluatedParts.push(resolvedPart);
    }
    return evaluatedParts.join('');
  }
  if (isSingleQuotedLiteral(trimmed, '`')) {
    const interpolated = evaluateTemplateLiteral(trimmed, context);
    return interpolated !== null ? interpolated : trimmed;
  }
  const single = evaluateMockAtom(trimmed, context);
  if (single !== null) {
    return single;
  }
  return rawArg.replace(/['"]/g, '');
}

// Helper: Intelligently format argument based on its content
function formatArg(value: string): string {
  // Only these specific variables stay unquoted
  if (value === 'response' || value === 'agentId') {
    return value;
  }
  // Everything else gets quoted (including screen, camera, images, etc.)
  return `"${value.replace(/"/g, '\\"')}"`;
}

// Helper: Update a specific tool call on a given line
function updateCallOnLine(
  code: string,
  lineNumber: number,
  functionName: string,
  newArgs: string[]
): string {
  const lines = code.split('\n');
  const lineIndex = lineNumber - 1;

  if (lineIndex < 0 || lineIndex >= lines.length) {
    return code; // Safety check
  }

  const line = lines[lineIndex];

  // Find where the function name starts on this line
  const funcNameRegex = new RegExp(`\\b${functionName}\\s*\\(`);
  const match = line.match(funcNameRegex);

  if (!match || match.index === undefined) {
    return code; // No match found
  }

  // Calculate the position in the full code string
  const lineStartPos = lines.slice(0, lineIndex).join('\n').length + (lineIndex > 0 ? 1 : 0);
  const funcStartPosInLine = match.index;
  const funcStartPosInCode = lineStartPos + funcStartPosInLine;

  // Extract the full function call using smart extraction
  const extraction = extractFunctionCall(code, funcStartPosInCode + functionName.length);

  if (!extraction) {
    return code; // Couldn't extract function call
  }

  const { argsString } = extraction;

  // Parse existing arguments to preserve 3rd+ parameters (e.g., images)
  const existingArgs = parseArguments(argsString);

  // Build new arguments array:
  // - First 2 args from newArgs (formatted)
  // - Rest from existing args (preserved as-is)
  const finalArgs = [
    ...newArgs.slice(0, 2).map(formatArg),  // First 2 from user input
    ...existingArgs.slice(2)                 // 3rd+ preserved from original code
  ];

  const newCall = `${functionName}(${finalArgs.join(', ')})`;

  // Replace on this line only - find the function call pattern and replace
  const lineBeforeFunc = line.substring(0, funcStartPosInLine);
  const lineAfterMatch = funcNameRegex.exec(line);
  if (lineAfterMatch) {
    // Use extractFunctionCall to find exact end position
    const lineExtraction = extractFunctionCall(line, funcStartPosInLine + functionName.length);
    if (lineExtraction) {
      const callEnd = lineExtraction.endPos;
      const lineAfterFunc = line.substring(callEnd);
      lines[lineIndex] = lineBeforeFunc + newCall + lineAfterFunc;
    }
  }

  return lines.join('\n');
}

// Expandable Tool Card Component - can be compact or expanded
interface ExpandableToolCardProps {
  call: ToolCall;
  toolConfig: ToolConfig;
  isExpanded: boolean;
  onClick: (call: ToolCall) => void;
  onClose: () => void;
  testInputs: string[];
  setTestInputs: (inputs: string[]) => void;
  testResult: TestResult | null;
  testingTool: boolean;
  showHelp: boolean;
  setShowHelp: (show: boolean) => void;
  onTest: () => void;
  onInputChange: (newInputs: string[]) => void;
}

const ExpandableToolCard: React.FC<ExpandableToolCardProps> = ({
  call,
  toolConfig,
  isExpanded,
  onClick,
  onClose,
  testInputs,
  testResult,
  testingTool,
  showHelp,
  setShowHelp,
  onTest,
  onInputChange
}) => {
  const isTestable = call.isTestable;

  if (!isExpanded) {
    // Compact card view
    return (
      <button
        onClick={() => onClick(call)}
        data-tutorial-tool-card="true"
        className="relative w-full p-4 rounded-lg bg-gray-50 hover:bg-gray-100 transition-colors group text-center flex flex-col items-center justify-center gap-2 aspect-[4/3]"
        title={toolConfig.description}
      >
        {/* Testability badge */}
        {isTestable && (
          <div className="absolute top-2 right-2 w-2 h-2 bg-blue-600 rounded-full group-hover:scale-110 transition-transform" />
        )}

        {/* Icon */}
        <div className="flex items-center justify-center">
          {React.createElement(toolConfig.icon, {
            className: 'w-8 h-8 text-gray-500 group-hover:text-blue-600 transition-colors'
          })}
        </div>

        {/* Tool name */}
        <div className="font-semibold text-sm text-gray-900">
          {toolConfig.name.replace('()', '')}
        </div>

        {/* Description */}
        <div className="text-xs text-gray-500 line-clamp-2 px-2">
          {toolConfig.description}
        </div>
      </button>
    );
  }

  // Expanded test interface view
  return (
    <div className="bg-white rounded-lg border-2 border-blue-500 shadow-lg p-6 animate-in fade-in zoom-in-95 duration-200">
      {/* Header */}
      <div className="flex items-center justify-between mb-4 pb-4 border-b border-gray-200">
        <div className="flex items-center gap-3">
          {React.createElement(toolConfig.icon, { className: 'w-6 h-6 text-gray-500' })}
          <h3 className="font-semibold text-lg text-gray-900">{toolConfig.name.replace('()', '')}</h3>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setShowHelp(!showHelp)}
            className="p-2 rounded-md hover:bg-gray-100 transition-colors text-gray-500 hover:text-gray-700"
            title="Toggle help"
          >
            <Info className="h-5 w-5" />
          </button>
          <button
            onClick={onClose}
            className="p-2 rounded-md hover:bg-gray-100 transition-colors text-gray-500 hover:text-gray-700"
          >
            <X className="h-5 w-5" />
          </button>
        </div>
      </div>

      {/* Help Section */}
      {showHelp && (
        <div className="mb-4 p-4 bg-gray-50 rounded-lg border border-gray-200 text-sm space-y-3">
          <p className="text-gray-700">{toolConfig.description}</p>

          {toolConfig.parameters && toolConfig.parameters.length > 0 && (
            <div className="space-y-2">
              <p className="font-semibold text-gray-800">Parameters:</p>
              {toolConfig.parameters.map((param, idx) => (
                <div key={idx} className="text-gray-600 ml-2">
                  <span className="font-mono font-semibold text-gray-800">{param.name}:</span> {param.description}
                </div>
              ))}
            </div>
          )}

          {toolConfig.warning && (
            <div className="p-3 bg-amber-50 border border-amber-200 rounded-md text-amber-800 text-sm">
              {toolConfig.warning}
            </div>
          )}

          {toolConfig.infoMessage && (
            <div className="p-3 bg-blue-50 border border-blue-200 rounded-md text-blue-700 text-sm">
              {toolConfig.infoMessage}
            </div>
          )}
        </div>
      )}

      {/* Test Interface */}
      {isTestable ? (
        <div className="space-y-4">
          {/* Parameter Inputs */}
          {toolConfig.parameters && toolConfig.parameters.length > 0 && (
            <div className="space-y-3">
              {toolConfig.parameters.slice(0, 2).map((param, idx) => (
                <div key={idx}>
                  <label className="block text-sm font-medium text-gray-700 mb-1.5">
                    {param.name}
                  </label>
                  <input
                    type="text"
                    value={testInputs[idx] || ''}
                    onChange={(e) => {
                      const newInputs = [...testInputs];
                      newInputs[idx] = e.target.value;
                      onInputChange(newInputs);
                    }}
                    placeholder={param.description}
                    className="w-full px-3 py-2 border border-gray-300 rounded-md text-sm focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-colors"
                  />
                </div>
              ))}
            </div>
          )}

          {/* Test Button */}
          <button
            onClick={onTest}
            disabled={testingTool}
            className={`w-full flex items-center justify-center gap-2 px-4 py-3 rounded-md text-sm font-medium transition-all ${
              testResult
                ? testResult.success
                  ? 'bg-green-100 text-green-700 hover:bg-green-200'
                  : 'bg-red-100 text-red-700 hover:bg-red-200'
                : testingTool
                ? 'bg-gray-200 text-gray-600 cursor-wait'
                : 'bg-blue-600 text-white hover:bg-blue-700'
            }`}
          >
            {testingTool ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Testing...
              </>
            ) : testResult ? (
              testResult.success ? (
                <>
                  <CheckCircle className="w-5 h-5" />
                  Success!
                </>
              ) : (
                <>
                  <XCircle className="w-5 h-5" />
                  Failed
                </>
              )
            ) : (
              <>Test Tool</>
            )}
          </button>

          {/* Error Message */}
          {testResult && !testResult.success && (
            <div className="p-3 bg-red-50 border border-red-200 rounded-md text-sm text-red-800">
              {testResult.message}
            </div>
          )}

          {/* Success Message */}
          {testResult && testResult.success && (
            <div className="p-3 bg-green-50 border border-green-200 rounded-md text-sm text-green-800">
              {testResult.message}
            </div>
          )}
        </div>
      ) : (
        <div>
          <div className="mb-4 px-4 py-2 bg-gray-100 border border-gray-200 rounded-md text-sm text-gray-700 text-center font-medium">
            Info Only - Not Testable
          </div>

          {toolConfig.parameters && toolConfig.parameters.length > 0 && (
            <div className="space-y-3 text-sm">
              <p className="font-semibold text-gray-800">Parameters:</p>
              {toolConfig.parameters.map((param, idx) => (
                <div key={idx} className="text-gray-600 ml-2">
                  <span className="font-mono font-semibold text-gray-800">{param.name}</span>
                  <p className="text-gray-500 ml-2 mt-1">{param.description}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

const ToolsModal: React.FC<ToolsModalProps> = ({ isOpen, onClose, code, agentName, agentId, getToken, onCodeChange }) => {
  const [selectedCall, setSelectedCall] = useState<ToolCall | null>(null);
  const [testInputs, setTestInputs] = useState<string[]>([]);
  const [testResult, setTestResult] = useState<TestResult | null>(null);
  const [testingTool, setTestingTool] = useState<boolean>(false);
  const [showHelp, setShowHelp] = useState<boolean>(false);
  const [bubblePosition, setBubblePosition] = useState<{ top: number; left: number } | null>(null);
  const [modifiedCode, setModifiedCode] = useState<string>(code);
  const [isEditing, setIsEditing] = useState<boolean>(false);
  const [activeView, setActiveView] = useState<'cards' | 'code'>('cards');
  const [expandedCardId, setExpandedCardId] = useState<string | null>(null);
  const [isMobile, setIsMobile] = useState<boolean>(false);

  // Detect mobile screen size
  useEffect(() => {
    const checkMobile = () => setIsMobile(window.innerWidth < 768);
    checkMobile();
    window.addEventListener('resize', checkMobile);
    return () => window.removeEventListener('resize', checkMobile);
  }, []);

  useEffect(() => {
    if (isOpen) {
      window.dispatchEvent(new CustomEvent('toolsModalOpened'));
    }
  }, [isOpen]);

  // Sync modifiedCode when code prop changes (prevents empty code bug)
  useEffect(() => {
    if (code && code !== modifiedCode) {
      setModifiedCode(code);
    }
  }, [code]);

  // Clear expanded card when switching views
  useEffect(() => {
    if (activeView === 'code') {
      setExpandedCardId(null);
    }
  }, [activeView]);

  // Handle modal close with save (following SensorModal pattern)
  const handleClose = () => {
    if (onCodeChange && modifiedCode !== code) {
      onCodeChange(modifiedCode);
    }
    // Dispatch event for tutorial tracking
    window.dispatchEvent(new CustomEvent('toolsModalClosed'));
    onClose();
  };

  // Detect channel preference from code (similar to pre-flight.ts)
  const channel = useMemo((): WhitelistChannel | undefined => {
    const hasWhatsapp = modifiedCode.includes('sendWhatsapp(');
    const hasSms = modifiedCode.includes('sendSms(');
    const hasCall = modifiedCode.includes('call(');

    if (hasWhatsapp && !hasSms && !hasCall) {
      return 'whatsapp'; // WhatsApp-only
    } else if (hasSms && !hasWhatsapp && !hasCall) {
      return 'sms'; // SMS-only
    } else if (hasCall && !hasWhatsapp && !hasSms) {
      return 'voice'; // Voice-only
    } else if ((hasSms || hasCall) && !hasWhatsapp) {
      return 'sms'; // SMS/Call (default to sms for mixed)
    }
    return undefined; // Mixed or none
  }, [modifiedCode]);

  // Parse tool calls from modified code (re-parse when code changes)
  const toolCalls = useMemo(() => parseToolCalls(modifiedCode, channel), [modifiedCode, channel]);

  // Group tool calls by category
  const groupedToolCalls = useMemo(() => groupToolCallsByCategory(toolCalls), [toolCalls]);

  // Get selected tool config
  const selectedToolConfig = selectedCall
    ? getAllTools(channel).find(t => t.id === selectedCall.toolId)
    : null;

  // Mock context for evaluating arguments
  const mockContext = useMemo(() => ({
    response: "This is the model's response from Observer AI",
    agentId: agentId
  }), []);

  // Handler for clicking tool cards (expands card in cards view)
  const handleCardClick = (call: ToolCall) => {
    if (activeView === 'cards') {
      // In cards view, expand the card itself
      setExpandedCardId(call.id);
      handleToolClick(call);
    } else {
      // In code view, use the floating bubble
      const defaultPosition = {
        top: window.innerHeight / 2 - 200,
        left: window.innerWidth / 2 - 150
      };
      handleToolClick(call);
      setBubblePosition(defaultPosition);
    }
  };

  // Close expanded card
  const handleCloseExpandedCard = () => {
    setExpandedCardId(null);
    setSelectedCall(null);
    setTestResult(null);
  };

  // When a tool is clicked, evaluate its arguments and populate inputs
  const handleToolClick = (call: ToolCall, event?: MouseEvent) => {
    // Re-parse modified code to get fresh tool calls with updated indices
    const freshCalls = parseToolCalls(modifiedCode, channel);

    // Find the corresponding call by line number (stable identifier)
    const freshCall = freshCalls.find(
      c => c.lineNumber === call.lineNumber &&
           c.functionName === call.functionName
    ) || call; // Fallback to original if not found

    setSelectedCall(freshCall);
    setTestResult(null);
    setShowHelp(false);

    // Calculate bubble position based on click event
    if (event) {
      const clickX = event.clientX;
      const clickY = event.clientY;

      // Position bubble to the right of the click, with some offset
      const bubbleWidth = 300;
      const offset = 20;

      // Ensure bubble stays within viewport
      const viewportWidth = window.innerWidth;
      const viewportHeight = window.innerHeight;

      let left = clickX + offset;
      let top = clickY;

      // If bubble would go off right edge, position to the left instead
      if (left + bubbleWidth > viewportWidth - 20) {
        left = clickX - bubbleWidth - offset;
      }

      // Ensure top doesn't go below viewport
      if (top > viewportHeight - 400) {
        top = viewportHeight - 400;
      }

      // Ensure top doesn't go above viewport
      if (top < 100) {
        top = 100;
      }

      setBubblePosition({ top, left });
    }

    // Evaluate only first 2 arguments with mock context (ignore 3rd+ params like images)
    const evaluatedArgs = freshCall.args.slice(0, 2).map(arg => evaluateMockArg(arg, mockContext));

    setTestInputs(evaluatedArgs);
  };

  // Close side panel
  const handleClosePanel = () => {
    setSelectedCall(null);
    setTestResult(null);
  };

  // Execute tool test - calls utils directly for clean, authentic testing
  const handleTest = async () => {
    if (!selectedCall || !selectedToolConfig) return;

    setTestingTool(true);
    setTestResult(null);

    try {
      const toolId = selectedToolConfig.id;

      // Get authentication token for tools that need it
      const getAuthToken = async () => {
        if (!getToken) throw new Error('Authentication not available');
        const token = await getToken();
        if (!token) throw new Error('Failed to retrieve authentication token');
        return token;
      };

      // Execute the appropriate tool function
      switch (toolId) {
        case 'sendEmail': {
          const token = await getAuthToken();
          const email = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          await utils.sendEmail(message, email, token);
          break;
        }

        case 'sendWhatsapp': {
          const token = await getAuthToken();
          const number = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          await utils.sendWhatsapp(message, number, token);
          break;
        }

        case 'sendSms': {
          const token = await getAuthToken();
          const number = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          await utils.sendSms(message, number, token);
          break;
        }

        case 'call': {
          const token = await getAuthToken();
          const number = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          await utils.call(message, number, token);
          break;
        }

        case 'sendPushover': {
          const token = await getAuthToken();
          const userKey = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          const title = testInputs[2] || 'Test from Observer';
          await utils.sendPushover(message, userKey, token, undefined, title);
          break;
        }

        case 'sendDiscord': {
          const webhookUrl = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          await utils.sendDiscord(message, webhookUrl);
          break;
        }

        case 'sendTelegram': {
          const chatId = testInputs[0] || '';
          const message = testInputs[1] || selectedToolConfig.testMessage || '';
          await utils.sendTelegram(message, chatId);
          break;
        }

        case 'notify': {
          const title = testInputs[0] || 'Test from Observer';
          const message = selectedToolConfig.testMessage || '';
          utils.notify(title, message);
          break;
        }

        case 'ask': {
          const appUrl = 'http://localhost:3838';
          const question = selectedToolConfig.testMessage || '';
          const title = testInputs[1] || 'Test Confirmation';
          const result = await utils.ask(appUrl, title, question);
          setTestResult({
            success: true,
            message: `✓ User responded: ${result ? 'Yes' : 'No'}`
          });
          setTestingTool(false);
          return;
        }

        case 'message': {
          const appUrl = 'http://localhost:3838';
          const message = selectedToolConfig.testMessage || '';
          const title = testInputs[1] || 'Test from Observer';
          await utils.message(appUrl, title, message);
          break;
        }

        case 'system_notify': {
          const appUrl = 'http://localhost:3838';
          const body = selectedToolConfig.testMessage || '';
          const title = testInputs[1] || 'Observer AI Test';
          await utils.system_notify(appUrl, title, body);
          break;
        }

        case 'overlay': {
          const appUrl = 'http://localhost:3838';
          const message = selectedToolConfig.testMessage || '';
          await utils.overlay(appUrl, message);
          break;
        }

        case 'click': {
          const appUrl = 'http://localhost:3838';
          await utils.click(appUrl);
          break;
        }

        case 'celebrate': {
          window.dispatchEvent(new CustomEvent('celebrateAgent', { detail: { agentId } }));
          break;
        }

        case 'mcp': {
          const message = testInputs[0] || selectedToolConfig.testMessage || '';
          const agent = await getAgent(agentId);
          wakeMCP({ agentId, agentName: agent?.name ?? agentId, message });
          break;
        }

        case 'sound': {
          const name = testInputs[0] || selectedToolConfig.testMessage || 'ping';
          const volume = testInputs[1] ? parseFloat(testInputs[1]) : 0.5;
          await utils.sound(name, volume);
          break;
        }

        case 'lockPhone': {
          // The test runs with the user in the app, so it can ask for permission first
          const status = await utils.getPhoneLockStatus();
          if (status.supported && !status.authorized) {
            await utils.requestPhoneLockPermission();
          }
          const reason = testInputs[0] || selectedToolConfig.testMessage || 'Testing lockPhone()';
          const minutes = testInputs[1] ? parseInt(testInputs[1], 10) : 1;
          await utils.lockPhone(reason, minutes);
          break;
        }

        case 'unlockPhone': {
          await utils.unlockPhone();
          break;
        }

        default:
          throw new Error(`Test not implemented for ${toolId}`);
      }

      // Success!
      setTestResult({
        success: true,
        message: `✓ Success! Test ${selectedToolConfig.functionName} executed successfully.`
      });

    } catch (error) {
      // Display the actual error message from the API or tool
      const errorMessage = error instanceof Error ? error.message : String(error);
      setTestResult({
        success: false,
        message: `✗ ${errorMessage}`
      });
    } finally {
      setTestingTool(false);
    }
  };

  if (!isOpen) return null;

  const hasTools = toolCalls.length > 0;

  return (
    <Modal
      open={isOpen}
      onClose={handleClose}
      className="w-full max-w-7xl max-h-[90vh] md:max-h-[90vh] max-h-[100vh] flex flex-col md:mx-4 mx-0 md:rounded-lg rounded-none"
      data-tutorial-tools-modal="true"
    >
      {/* Header */}
      <div className="flex-shrink-0 flex justify-between items-center p-3 md:p-4 border-b border-gray-200 bg-gradient-to-r from-blue-600 to-blue-700 text-white">
        <div className="flex items-center space-x-2 md:space-x-3 min-w-0">
          <Monitor className="h-5 w-5 md:h-6 md:w-6 flex-shrink-0" />
          <div className="min-w-0">
            <h2 className="text-lg md:text-xl font-semibold">Test Tools</h2>
            <p className="text-xs md:text-sm text-blue-100 truncate">{agentName}</p>
          </div>
        </div>
        <button
          onClick={handleClose}
          data-tutorial-close-modal="true"
          className="p-1.5 rounded-full hover:bg-blue-700 hover:bg-opacity-50 text-blue-100 hover:text-white transition-colors"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Tab Navigation */}
      <div className="flex-shrink-0 flex border-b border-gray-200 bg-gray-50">
        <button
          onClick={() => setActiveView('cards')}
          className={`flex-1 flex justify-center items-center p-3 text-sm font-medium transition-colors ${
            activeView === 'cards'
              ? 'border-b-2 border-blue-600 text-blue-600 bg-white'
              : 'text-gray-500 hover:bg-gray-100'
          }`}
        >
          <Monitor className="h-4 w-4 mr-2" />
          Tools Overview
        </button>
        <button
          onClick={() => setActiveView('code')}
          className={`flex-1 flex justify-center items-center p-3 text-sm font-medium transition-colors ${
            activeView === 'code'
              ? 'border-b-2 border-blue-600 text-blue-600 bg-white'
              : 'text-gray-500 hover:bg-gray-100'
          }`}
        >
          <Zap className="h-4 w-4 mr-2" />
          View Code
        </button>
      </div>

      {/* Content */}
      <div className="flex-grow flex overflow-hidden bg-gray-50 relative">
        {/* Card View */}
        {activeView === 'cards' && (
          <div className="flex-1 overflow-y-auto bg-white">
            <div className="p-6 space-y-6">
              {/* Show info message when no tools detected */}
              {!hasTools && (
                <div className="flex items-center gap-3 p-4 bg-gray-50 border border-gray-200 rounded-lg">
                  <Info className="h-5 w-5 text-gray-500 flex-shrink-0" />
                  <div>
                    <p className="text-sm font-medium text-gray-700">No Observer tools detected</p>
                    <p className="text-xs text-gray-500 mt-1">
                      Add tools like <code className="px-1.5 py-0.5 bg-gray-100 rounded text-xs font-mono">sendEmail()</code>, <code className="px-1.5 py-0.5 bg-gray-100 rounded text-xs font-mono">notify()</code>, or <code className="px-1.5 py-0.5 bg-gray-100 rounded text-xs font-mono">getMemory()</code> to test them
                    </p>
                  </div>
                </div>
              )}

              {/* Always Runs Section */}
              {groupedToolCalls.always.length > 0 && (
                <div>
                  <div className="flex items-center gap-2 mb-4">
                    <CheckCircle className="h-5 w-5 text-green-600" />
                    <h3 className="text-sm font-semibold text-gray-700">Always Runs</h3>
                    <span className="text-xs text-gray-500">({groupedToolCalls.always.length})</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
                    {groupedToolCalls.always.map(call => {
                      const toolConfig = getAllTools(channel).find(t => t.id === call.toolId);
                      if (!toolConfig) return null;
                      return (
                        <ExpandableToolCard
                          key={call.id}
                          call={call}
                          toolConfig={toolConfig}
                          isExpanded={expandedCardId === call.id}
                          onClick={handleCardClick}
                          onClose={handleCloseExpandedCard}
                          testInputs={testInputs}
                          setTestInputs={setTestInputs}
                          testResult={testResult}
                          testingTool={testingTool}
                          showHelp={showHelp}
                          setShowHelp={setShowHelp}
                          onTest={handleTest}
                          onInputChange={(newInputs) => {
                            setTestInputs(newInputs);
                            if (selectedCall) {
                              const updatedCode = updateCallOnLine(
                                modifiedCode,
                                selectedCall.lineNumber,
                                selectedCall.functionName,
                                newInputs
                              );
                              setModifiedCode(updatedCode);
                            }
                          }}
                        />
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Depends on AI Section */}
              {groupedToolCalls.conditional.length > 0 && (
                <div>
                  <div className="flex items-center gap-2 mb-4">
                    <Brain className="h-5 w-5 text-blue-600" />
                    <h3 className="text-sm font-semibold text-gray-700">Depends on AI</h3>
                    <span className="text-xs text-gray-500">({groupedToolCalls.conditional.length})</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
                    {groupedToolCalls.conditional.map(call => {
                      const toolConfig = getAllTools(channel).find(t => t.id === call.toolId);
                      if (!toolConfig) return null;
                      return (
                        <ExpandableToolCard
                          key={call.id}
                          call={call}
                          toolConfig={toolConfig}
                          isExpanded={expandedCardId === call.id}
                          onClick={handleCardClick}
                          onClose={handleCloseExpandedCard}
                          testInputs={testInputs}
                          setTestInputs={setTestInputs}
                          testResult={testResult}
                          testingTool={testingTool}
                          showHelp={showHelp}
                          setShowHelp={setShowHelp}
                          onTest={handleTest}
                          onInputChange={(newInputs) => {
                            setTestInputs(newInputs);
                            if (selectedCall) {
                              const updatedCode = updateCallOnLine(
                                modifiedCode,
                                selectedCall.lineNumber,
                                selectedCall.functionName,
                                newInputs
                              );
                              setModifiedCode(updatedCode);
                            }
                          }}
                        />
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Code View */}
        {activeView === 'code' && (
          <div className="flex-1 overflow-y-auto bg-white">
            <div className="p-6 space-y-4">
              {/* Show info message when no tools detected */}
              {!hasTools && (
                <div className="flex items-center gap-3 p-4 bg-gray-50 border border-gray-200 rounded-lg">
                  <Info className="h-5 w-5 text-gray-500 flex-shrink-0" />
                  <div>
                    <p className="text-sm font-medium text-gray-700">No Observer tools detected</p>
                    <p className="text-xs text-gray-500 mt-1">
                      Add tools like <code className="px-1.5 py-0.5 bg-gray-100 rounded text-xs font-mono">sendEmail()</code>, <code className="px-1.5 py-0.5 bg-gray-100 rounded text-xs font-mono">notify()</code>, or <code className="px-1.5 py-0.5 bg-gray-100 rounded text-xs font-mono">getMemory()</code> to test them
                    </p>
                  </div>
                </div>
              )}

              {/* Code editor */}
              <div className={`rounded-lg overflow-hidden border border-gray-300 shadow-sm ${!isEditing ? 'cm-readonly' : ''}`}>
              <style>{`
                /* Clean code display - only dim when read-only */
                .cm-readonly .cm-editor .cm-content {
                  opacity: 0.7;
                }

                /* Testable tools - blue theme */
                .cm-tool-testable {
                  background: rgba(59, 130, 246, 0.25);
                  border-bottom: 2px solid rgba(59, 130, 246, 0.7);
                  padding: 2px 4px;
                  font-weight: 600;
                  color: rgb(29, 78, 216) !important;
                  opacity: 1 !important;
                  transition: all 0.15s ease;
                  border-radius: 3px;
                  box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.2);
                }
                .cm-tool-testable:hover {
                  background: rgba(59, 130, 246, 0.35);
                  border-bottom-color: rgba(59, 130, 246, 0.9);
                  box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.3);
                  transform: translateY(-1px);
                }

                /* Info tools - grey theme */
                .cm-tool-info {
                  background: rgba(100, 116, 139, 0.08);
                  border-bottom: 2px solid rgba(100, 116, 139, 0.3);
                  padding: 2px 4px;
                  font-weight: 600;
                  color: rgb(71, 85, 105) !important;
                  opacity: 1 !important;
                  transition: all 0.15s ease;
                  border-radius: 3px;
                }
                .cm-tool-info:hover {
                  background: rgba(100, 116, 139, 0.12);
                  border-bottom-color: rgba(100, 116, 139, 0.4);
                }
              `}</style>
              <CodeMirror
                value={modifiedCode}
                height="450px"
                theme={vscodeDark}
                extensions={[
                  javascript(),
                  // Only add tool highlighting in Easy Mode (not editing)
                  ...(isEditing ? [] : createToolHighlightExtension(toolCalls, handleToolClick)),
                  EditorView.editable.of(isEditing)
                ]}
                onChange={(value) => {
                  setModifiedCode(value);
                }}
                basicSetup={{
                  lineNumbers: true,
                  foldGutter: false,
                  highlightActiveLine: isEditing,
                  highlightActiveLineGutter: isEditing
                }}
                className="text-sm"
              />
            </div>
          </div>
        </div>
        )}

        {/* Test Panel - Appears when tool is clicked in code view */}
        {activeView === 'code' && selectedCall && selectedToolConfig && bubblePosition && (
          <>
            {/* Mobile backdrop */}
            {isMobile && (
              <div
                className="fixed inset-0 bg-black/30 z-40 animate-in fade-in duration-200"
                onClick={handleClosePanel}
              />
            )}
            <div
              className={`fixed bg-white shadow-xl border border-gray-200 z-50 animate-in fade-in duration-200 ${
                isMobile
                  ? 'left-0 right-0 bottom-0 w-full rounded-t-xl max-h-[70vh] overflow-y-auto slide-in-from-bottom-4'
                  : 'rounded-lg w-80 slide-in-from-bottom-2'
              }`}
              style={isMobile ? {} : {
                top: `${bubblePosition.top}px`,
                left: `${bubblePosition.left}px`,
              }}
            >
            {/* Header */}
            <div className="flex items-center justify-between p-4 border-b border-gray-200 bg-gray-50">
              <div className="flex items-center gap-2.5">
                {React.createElement(selectedToolConfig.icon, { className: 'w-5 h-5 text-gray-500 flex-shrink-0' })}
                <span className="font-semibold text-sm text-gray-900">{selectedToolConfig.name.replace('()', '')}</span>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => setShowHelp(!showHelp)}
                  className="p-1.5 rounded-md hover:bg-gray-200 transition-colors text-gray-500 hover:text-gray-700"
                  title="Help"
                >
                  <Info className="h-4 w-4" />
                </button>
                <button
                  onClick={handleClosePanel}
                  className="p-1.5 rounded-md hover:bg-gray-200 transition-colors text-gray-500 hover:text-gray-700"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Collapsible Help Section */}
            {showHelp && (
              <div className="p-4 bg-gray-50 border-b border-gray-200 text-xs space-y-2.5">
                <p className="text-gray-700 leading-relaxed">{selectedToolConfig.description}</p>

                {selectedToolConfig.parameters && selectedToolConfig.parameters.length > 0 && (
                  <div className="space-y-1.5">
                    {selectedToolConfig.parameters.map((param, idx) => (
                      <div key={idx} className="text-gray-600">
                        <span className="font-mono font-semibold text-gray-800">{param.name}:</span> {param.description}
                      </div>
                    ))}
                  </div>
                )}

                {selectedToolConfig.warning && (
                  <div className="p-2.5 bg-amber-50 border border-amber-200 rounded-md text-amber-800 text-xs">
                    {selectedToolConfig.warning}
                  </div>
                )}

                {selectedToolConfig.infoMessage && (
                  <div className="p-2.5 bg-blue-50 border border-blue-200 rounded-md text-blue-700 text-xs">
                    {selectedToolConfig.infoMessage}
                  </div>
                )}
              </div>
            )}

            {/* Panel Content */}
            <div className="p-4">
              {selectedToolConfig.isTestable ? (
                <>
                  {/* Parameter Inputs - Only show first 2 parameters */}
                  {selectedToolConfig.parameters && selectedToolConfig.parameters.length > 0 && (
                    <div className="space-y-3 mb-4">
                      {selectedToolConfig.parameters.slice(0, 2).map((param, idx) => (
                        <div key={idx}>
                          <label className="block text-xs font-medium text-gray-700 mb-1.5">
                            {param.name}
                          </label>
                          <input
                            type="text"
                            value={testInputs[idx] || ''}
                            onChange={(e) => {
                              const newInputs = [...testInputs];
                              newInputs[idx] = e.target.value;
                              setTestInputs(newInputs);

                              // Live update the code (only first 2 params)
                              if (selectedCall) {
                                const updatedCode = updateCallOnLine(
                                  modifiedCode,
                                  selectedCall.lineNumber,
                                  selectedCall.functionName,
                                  newInputs
                                );
                                setModifiedCode(updatedCode);
                              }
                            }}
                            placeholder={param.description}
                            className="w-full px-3 py-2 border border-gray-300 rounded-md text-sm focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-colors"
                          />
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Test Button with States */}
                  <button
                    onClick={handleTest}
                    disabled={testingTool}
                    className={`w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-md text-sm font-medium transition-all ${
                      testResult
                        ? testResult.success
                          ? 'bg-green-100 text-green-700 hover:bg-green-200'
                          : 'bg-red-100 text-red-700 hover:bg-red-200'
                        : testingTool
                        ? 'bg-gray-200 text-gray-600 cursor-wait'
                        : 'bg-blue-600 text-white hover:bg-blue-700'
                    }`}
                  >
                    {testingTool ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        Testing...
                      </>
                    ) : testResult ? (
                      testResult.success ? (
                        <>
                          <CheckCircle className="w-4 h-4" />
                          Success!
                        </>
                      ) : (
                        <>
                          <XCircle className="w-4 h-4" />
                          Failed
                        </>
                      )
                    ) : (
                      <>Test Tool</>
                    )}
                  </button>

                  {/* Error Message */}
                  {testResult && !testResult.success && (
                    <div className="mt-3 p-2.5 bg-red-50 border border-red-200 rounded-md text-xs text-red-800">
                      {testResult.message}
                    </div>
                  )}
                </>
              ) : (
                <>
                  {/* Info Only Badge and Parameters */}
                  <div className="mb-3 px-3 py-2 bg-gray-100 border border-gray-200 rounded-md text-xs text-gray-700 text-center font-medium">
                    Info Only - Not Testable
                  </div>

                  {selectedToolConfig.parameters && selectedToolConfig.parameters.length > 0 && (
                    <div className="space-y-2 text-xs">
                      {selectedToolConfig.parameters.map((param, idx) => (
                        <div key={idx} className="text-gray-600">
                          <span className="font-mono font-semibold text-gray-800">{param.name}</span>
                          <p className="text-gray-500 ml-2 mt-0.5">{param.description}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
          </>
        )}
      </div>

      {/* Footer */}
      <div className="flex-shrink-0 flex justify-between items-center px-4 py-3 border-t border-gray-200 bg-gray-50">
        <div className="flex items-center gap-2">
          {activeView === 'code' && (
            <button
              onClick={() => setIsEditing(!isEditing)}
              className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${
                isEditing
                  ? 'bg-green-100 text-green-700 hover:bg-green-200'
                  : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
              }`}
            >
              {isEditing ? 'Done Editing' : 'Edit Code'}
            </button>
          )}
        </div>
        <button
          onClick={handleClose}
          className="px-5 py-2 bg-blue-600 text-white rounded-md text-sm hover:bg-blue-700 transition-colors"
        >
          Close
        </button>
      </div>
    </Modal>
  );
};

export default ToolsModal;
