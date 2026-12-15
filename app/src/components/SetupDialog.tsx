// Desktop first launch: the same three setups as `observe setup` (cli/src/setup.rs), run by the
// bundled CLI. Shown when Observer has no usable decision model and an agent didn't launch the
// app (then the agent asks through setup_observer). OneJev downloads while the user signs in.
import React, { useEffect, useRef, useState } from 'react';
import { openUrl } from '@tauri-apps/plugin-opener';
import { CheckCircle2, Loader2, ExternalLink, XCircle } from 'lucide-react';
import {
  SETUP_CHOICES, NOTIFICATIONS_NOTE, runSetup, cancelSetup, formatBytes,
  type SetupChoice, type SetupStatus, type ObserveEvent,
} from '@utils/observeCli';
import { notifyAuthChanged } from '@utils/desktopAuth';

interface Props {
  status: SetupStatus;
  onClose: () => void;
}

type Step = 'pending' | 'working' | 'done' | 'failed' | 'skipped';

interface Progress {
  login: Step;
  loginEmail?: string | null;
  code?: { url: string; code: string };
  loginError?: string;
  download: Step;
  bytes: number;
  total: number;
  downloadError?: string;
  finished?: boolean;
}

const REASONS: Record<string, string> = {
  signed_out: 'Your sign-in expired. Sign in again, or switch to the local decision model.',
  download_failed: 'OneJev didn’t finish downloading. Run setup again to resume.',
  download_interrupted: 'OneJev’s download stopped before it finished. Run setup again to resume.',
  model_missing: 'OneJev isn’t on this computer any more.',
};

const SetupDialog: React.FC<Props> = ({ status, onClose }) => {
  const [choice, setChoice] = useState<SetupChoice>((status.choice as SetupChoice) ?? 1);
  const [progress, setProgress] = useState<Progress | null>(null);
  const running = useRef(false);

  const start = (picked: SetupChoice) => {
    if (running.current) return;
    running.current = true;
    const local = picked !== 2;
    const login = picked !== 3;
    setProgress({ login: login ? 'working' : 'skipped', download: local ? 'working' : 'skipped', bytes: 0, total: 0 });
    const update = (f: (p: Progress) => Progress) => setProgress((p) => (p ? f(p) : p));
    runSetup(picked, (e: ObserveEvent) => {
      switch (e.event) {
        case 'code': update((p) => ({ ...p, code: { url: e.url, code: e.code } })); break;
        case 'signed_in': update((p) => ({ ...p, login: 'done', loginEmail: e.email })); notifyAuthChanged(); break;
        case 'progress': update((p) => ({ ...p, bytes: e.bytes, total: e.total })); break;
        case 'downloaded': update((p) => ({ ...p, download: 'done', bytes: e.bytes, total: e.bytes })); break;
        case 'error':
          if (e.part === 'download') update((p) => ({ ...p, download: 'failed', downloadError: e.message }));
          else update((p) => ({ ...p, login: 'failed', loginError: e.message }));
          break;
        case 'done': update((p) => ({ ...p, finished: true })); break;
      }
    })
      .catch((err) => update((p) => ({ ...p, finished: true, loginError: p.loginError ?? String(err), login: p.login === 'working' ? 'failed' : p.login })))
      .finally(() => {
        running.current = false;
        update((p) => ({ ...p, finished: true }));
      });
  };

  // If setup is already running (a terminal or an agent started it), follow it.
  useEffect(() => {
    if (status.running && status.choice) start(status.choice as SetupChoice);
  }, []);

  const close = () => {
    if (running.current) cancelSetup().catch(() => {});
    onClose();
  };

  const ok = progress?.finished && progress.login !== 'failed' && progress.download !== 'failed';

  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-[102] backdrop-blur-sm p-4">
      <div className="bg-white rounded-xl shadow-xl p-6 sm:p-8 max-w-lg w-full">
        <div className="flex items-center gap-3 mb-5">
          <img src="/eye-logo-black.svg" alt="Observer" className="h-10 w-10" />
          <div>
            <h1 className="text-xl font-bold text-gray-900">
              {progress ? (ok ? 'Observer is ready' : 'Setting up Observer') : 'Welcome to Observer'}
            </h1>
            <p className="text-sm text-gray-500">How should Observer decide what's on your screen?</p>
          </div>
        </div>

        {!progress && (
          <>
            {status.reason && REASONS[status.reason] && (
              <p className="text-sm text-amber-700 bg-amber-50 rounded-lg px-3 py-2 mb-4">{REASONS[status.reason]}</p>
            )}
            <div className="space-y-2 mb-4">
              {SETUP_CHOICES.map((c) => (
                <label
                  key={c.choice}
                  className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-colors ${
                    choice === c.choice ? 'border-blue-500 bg-blue-50' : 'border-gray-200 hover:border-gray-300'
                  }`}
                >
                  <input
                    type="radio"
                    name="setup-choice"
                    className="mt-1"
                    checked={choice === c.choice}
                    onChange={() => setChoice(c.choice)}
                  />
                  <span>
                    <span className="block font-medium text-gray-900">{c.title}</span>
                    <span className="block text-sm text-gray-500">{c.detail}</span>
                  </span>
                </label>
              ))}
            </div>
            <p className="text-xs text-gray-500 mb-6">{NOTIFICATIONS_NOTE}</p>
            <div className="flex justify-end gap-3">
              <button onClick={onClose} className="px-4 py-2 text-gray-600 hover:text-gray-900">Later</button>
              <button
                onClick={() => start(choice)}
                className="px-6 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 font-medium shadow-sm"
              >
                Continue
              </button>
            </div>
          </>
        )}

        {progress && (
          <>
            <div className="space-y-4 mb-6">
              {progress.login !== 'skipped' && (
                <Row step={progress.login} title={
                  progress.login === 'done' ? `Signed in${progress.loginEmail ? ` as ${progress.loginEmail}` : ''}`
                    : progress.login === 'failed' ? 'Sign-in didn’t finish' : 'Sign in'
                }>
                  {progress.login === 'working' && progress.code && (
                    <div className="mt-2">
                      <p className="text-sm text-gray-600 mb-2">
                        Your browser opened the sign-in page. Check that it shows this code, then confirm:
                      </p>
                      <div className="flex items-center gap-3">
                        <span className="font-mono text-lg tracking-widest bg-gray-100 rounded px-3 py-1 select-all">{progress.code.code}</span>
                        <button
                          onClick={() => openUrl(progress.code!.url).catch(() => {})}
                          className="text-sm text-blue-600 hover:text-blue-700 inline-flex items-center gap-1"
                        >
                          Open again <ExternalLink className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                  {progress.login === 'failed' && <p className="text-sm text-red-600 mt-1">{progress.loginError}</p>}
                </Row>
              )}
              {progress.download !== 'skipped' && (
                <Row step={progress.download} title={
                  progress.download === 'done' ? 'OneJev is on this computer'
                    : progress.download === 'failed' ? 'OneJev didn’t download' : 'Downloading OneJev'
                }>
                  {progress.download === 'working' && (
                    <div className="mt-2">
                      <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-blue-500 transition-all"
                          style={{ width: `${progress.total ? Math.min(100, (progress.bytes / progress.total) * 100) : 0}%` }}
                        />
                      </div>
                      <p className="text-xs text-gray-500 mt-1">
                        {progress.total ? `${formatBytes(progress.bytes)} of ${formatBytes(progress.total)}` : 'Starting…'}
                      </p>
                    </div>
                  )}
                  {progress.download === 'failed' && <p className="text-sm text-red-600 mt-1">{progress.downloadError}</p>}
                </Row>
              )}
            </div>

            {progress.finished ? (
              ok ? (
                <div className="text-sm text-gray-600 mb-5">
                  To let Claude Code watch your screen with Observer, run:
                  <pre className="mt-2 bg-gray-100 rounded px-3 py-2 text-xs select-all">claude mcp add observer -- observe mcp</pre>
                </div>
              ) : null
            ) : null}

            <div className="flex justify-end gap-3">
              {progress.finished && !ok && (
                <button onClick={() => { setProgress(null); }} className="px-4 py-2 text-gray-600 hover:text-gray-900">
                  Back
                </button>
              )}
              {progress.finished && !ok && (
                <button
                  onClick={() => start(choice)}
                  className="px-5 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 font-medium"
                >
                  Try again
                </button>
              )}
              {!progress.finished && (
                <button onClick={close} className="px-4 py-2 text-gray-600 hover:text-gray-900">
                  {progress.download === 'working' ? 'Pause' : 'Cancel'}
                </button>
              )}
              {ok && (
                <button onClick={onClose} className="px-6 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 font-medium">
                  Done
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};

const Row: React.FC<{ step: Step; title: string; children?: React.ReactNode }> = ({ step, title, children }) => (
  <div className="flex items-start gap-3">
    <span className="mt-0.5">
      {step === 'done' ? <CheckCircle2 className="h-5 w-5 text-green-500" />
        : step === 'failed' ? <XCircle className="h-5 w-5 text-red-500" />
        : <Loader2 className="h-5 w-5 text-blue-500 animate-spin" />}
    </span>
    <div className="flex-1 min-w-0">
      <p className="font-medium text-gray-900">{title}</p>
      {children}
    </div>
  </div>
);

export default SetupDialog;
