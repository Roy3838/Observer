// src/components/RunInBackgroundButton.tsx
//
// Mobile: opens the status window (PiP, utils/statusPip.ts) that keeps Observer alive while the
// user is in another app. One window for the whole app, so every copy of this button shows the
// same state. Renders nothing where the window isn't available.

import React, { useEffect, useState } from 'react';
import { PictureInPicture2 } from 'lucide-react';
import { isMobile } from '@utils/platform';
import { isStatusPipActive, isStatusPipSupported, onStatusPipChange, prepareStatusPip, startStatusPip, stopStatusPip } from '@utils/statusPip';

const RunInBackgroundButton: React.FC = () => {
  const available = isMobile() && isStatusPipSupported();
  const [active, setActive] = useState(isStatusPipActive);
  const [error, setError] = useState<string | null>(null);

  // The window's video has to be loaded before the tap that opens it.
  useEffect(() => {
    if (!available) return;
    prepareStatusPip();
    setActive(isStatusPipActive());
    return onStatusPipChange(setActive);
  }, [available]);

  if (!available) return null;

  // No await before startStatusPip(): PiP only opens from the tap itself.
  const toggle = () => {
    setError(null);
    if (active) {
      stopStatusPip().catch(() => setError("Couldn't close the window. Try again."));
    } else {
      startStatusPip().catch(() => setError("Couldn't open the window. Try again."));
    }
  };

  return (
    <div className="flex flex-col items-center">
      <button
        type="button"
        onClick={toggle}
        className={`inline-flex items-center justify-center gap-2 px-4 py-2 rounded-full border text-sm font-medium whitespace-nowrap transition-colors ${
          active
            ? 'border-gray-200 bg-white text-gray-800 hover:bg-gray-100'
            : 'border-transparent bg-gray-900 text-white hover:bg-gray-700 dark:bg-gray-100 dark:text-gray-900 dark:hover:bg-white'
        }`}
      >
        {active ? (
          <>
            <span className="h-1.5 w-1.5 rounded-full bg-green-500" />
            In background
            <span className="font-normal text-gray-500">Stop</span>
          </>
        ) : (
          <>
            <PictureInPicture2 className="h-4 w-4" />
            Run in Background
          </>
        )}
      </button>
      {error && <p className="mt-2 text-xs text-red-500">{error}</p>}
    </div>
  );
};

export default RunInBackgroundButton;
