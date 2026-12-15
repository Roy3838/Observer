// Desktop sign-in: Auth0's device-code flow (app/desktop/src/auth.rs). The app opens the browser at
// a page with the code already filled in, so signing in is usually one click there.
import React, { useEffect, useState } from 'react';
import { openUrl } from '@tauri-apps/plugin-opener';
import { Loader2, ExternalLink, CheckCircle2 } from 'lucide-react';
import { desktopLogin, cancelDesktopLogin, desktopUser, type DeviceCode } from '@utils/desktopAuth';

interface Props {
  onDone: (signedIn: boolean) => void;
}

const DeviceSignInDialog: React.FC<Props> = ({ onDone }) => {
  const [code, setCode] = useState<DeviceCode | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [email, setEmail] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let active = true; // false once this attempt was replaced or the dialog closed
    setCode(null);
    setError(null);
    desktopLogin((c) => active && setCode(c))
      .then(async (ok) => {
        const user = ok ? await desktopUser().catch(() => null) : null;
        if (!active) return;
        if (!ok) return setError('Sign-in was cancelled.');
        setEmail(user?.email ?? '');
        setTimeout(() => onDone(true), 900);
      })
      .catch((err) => active && setError(String(err)));
    return () => {
      active = false;
    };
  }, [attempt]);

  const cancel = () => {
    cancelDesktopLogin().catch(() => {});
    onDone(false);
  };

  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-[110] backdrop-blur-sm p-4">
      <div className="bg-white rounded-xl shadow-xl p-6 sm:p-8 max-w-md w-full text-center">
        <img src="/eye-logo-black.svg" alt="Observer" className="h-12 w-12 mx-auto mb-4" />
        {email !== null ? (
          <>
            <CheckCircle2 className="h-10 w-10 text-green-500 mx-auto mb-3" />
            <h2 className="text-xl font-semibold text-gray-900">Signed in{email ? ` as ${email}` : ''}</h2>
          </>
        ) : error ? (
          <>
            <h2 className="text-xl font-semibold text-gray-900 mb-2">Sign-in didn't finish</h2>
            <p className="text-sm text-gray-600 mb-6">{error}</p>
            <div className="flex gap-3 justify-center">
              <button onClick={cancel} className="px-4 py-2 text-gray-600 hover:text-gray-900">Close</button>
              <button
                onClick={() => setAttempt((a) => a + 1)}
                className="px-5 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 font-medium"
              >
                Try again
              </button>
            </div>
          </>
        ) : (
          <>
            <h2 className="text-xl font-semibold text-gray-900 mb-2">Sign in to Observer</h2>
            {code ? (
              <>
                <p className="text-sm text-gray-600 mb-4">
                  Your browser opened the sign-in page. Check that it shows this code, then confirm:
                </p>
                <div className="font-mono text-2xl tracking-widest text-gray-900 bg-gray-100 rounded-lg py-3 mb-4 select-all">
                  {code.code}
                </div>
                <div className="flex items-center justify-center gap-2 text-sm text-gray-500 mb-6">
                  <Loader2 className="h-4 w-4 animate-spin" /> Waiting for you to confirm…
                </div>
                <div className="flex gap-3 justify-center">
                  <button onClick={cancel} className="px-4 py-2 text-gray-600 hover:text-gray-900">Cancel</button>
                  <button
                    onClick={() => openUrl(code.url).catch(() => {})}
                    className="px-5 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 font-medium inline-flex items-center gap-2"
                  >
                    Open the page again <ExternalLink className="h-4 w-4" />
                  </button>
                </div>
              </>
            ) : (
              <div className="flex items-center justify-center gap-2 text-sm text-gray-500 py-6">
                <Loader2 className="h-4 w-4 animate-spin" /> Getting a sign-in code…
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};

export default DeviceSignInDialog;
