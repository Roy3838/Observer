// contexts/AuthContext.tsx
//
// One sign-in API (useAuth) over two implementations:
//  - web and mobile: Auth0's SPA SDK (Auth0Provider in web/App.tsx);
//  - desktop: the app's own device-code sign-in in Rust (DesktopAuthProvider), saved where the
//    `observe` CLI reads it too, so signing in once covers the app, `observe mcp` and the terminal.
import { createContext, useContext, useState, useCallback, useEffect, useMemo, useRef, ReactNode } from 'react';
import { useAuth0 } from '@auth0/auth0-react';
import { isMobile, isDesktop } from '@utils/platform';
import { authenticate } from 'tauri-plugin-web-auth-api';
import { desktopToken, desktopUser, desktopLogout, onAuthChanged, type DesktopUser } from '@utils/desktopAuth';
import DeviceSignInDialog from '@components/DeviceSignInDialog';

const AUTH0_AUDIENCE = 'https://api.observer-ai.com';
const CALLBACK_SCHEME = 'observerai';
const MOBILE_CALLBACK_URL = `${CALLBACK_SCHEME}://callback`;

interface AuthUser {
  name?: string;
  email?: string;
  sub?: string;
  [key: string]: unknown;
}

export interface AuthContextType {
  isAuthenticated: boolean;
  isLoading: boolean;
  user: AuthUser | null;
  login: () => Promise<void>;
  logout: () => void;
  getAccessToken: () => Promise<string | undefined>;
  refreshSession: () => Promise<string | undefined>;
}

const AuthContext = createContext<AuthContextType | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [desktop] = useState(() => {
    try {
      return isDesktop();
    } catch {
      return false;
    }
  });
  return desktop ? <DesktopAuthProvider>{children}</DesktopAuthProvider> : <Auth0AuthProvider>{children}</Auth0AuthProvider>;
}

/** Auth0 errors that mean the session is over (refresh token expired or revoked), as opposed to
 * a network blip. */
const SESSION_OVER = new Set(['login_required', 'invalid_grant', 'missing_refresh_token', 'consent_required', 'interaction_required']);

function sessionOver(err: unknown): boolean {
  const e = err as { error?: string; message?: string } | null;
  if (e?.error && SESSION_OVER.has(e.error)) return true;
  return /invalid refresh token|missing refresh token/i.test(e?.message ?? '');
}

function Auth0AuthProvider({ children }: { children: ReactNode }) {
  const [isMobileDevice] = useState<boolean>(() => {
    try {
      const mobile = isMobile();
      console.log('[AuthContext] Platform detection - isMobile:', mobile);
      return mobile;
    } catch (err) {
      console.warn('[AuthContext] Platform detection failed, assuming web:', err);
      return false;
    }
  });

  const auth0 = useAuth0();

  const login = useCallback(async () => {
    if (!isMobileDevice) {
      return auth0.loginWithRedirect();
    }

    console.log('[AuthContext] Starting mobile login flow');
    await auth0.loginWithRedirect({
      authorizationParams: {
        redirect_uri: MOBILE_CALLBACK_URL,
        audience: AUTH0_AUDIENCE,
        scope: 'openid profile email offline_access',
      },
      openUrl: async (url) => {
        console.log('[AuthContext] Opening web auth session...');
        const result = await authenticate({
          url: url,
          callbackScheme: CALLBACK_SCHEME,
        });

        console.log('[AuthContext] Mobile auth completed, handling callback...');
        await auth0.handleRedirectCallback(result.callbackUrl);
      },
    });
  }, [isMobileDevice, auth0]);

  const logout = useCallback(() => {
    // Clear legacy token key from the old custom auth flow
    localStorage.removeItem('observer_auth_tokens');

    if (isMobileDevice) {
      console.log('[AuthContext] Mobile logout - clearing local session');
      auth0.logout({ openUrl: false });
    } else {
      auth0.logout({ logoutParams: { returnTo: window.location.origin } });
    }
  }, [isMobileDevice, auth0]);

  // When the session is over (e.g. the app wasn't opened for longer than the refresh token
  // lives), Auth0's SDK keeps its cached user, so isAuthenticated stays true while every token
  // request fails. Drop the local session instead: the app then shows "Sign in", which runs the
  // usual Auth0 login.
  const endLocalSession = useCallback((err: unknown) => {
    if (!sessionOver(err) || !auth0.isAuthenticated) return;
    console.warn('[AuthContext] Session expired, signing out locally:', err);
    auth0.logout({ openUrl: false });
  }, [auth0]);

  const getAccessToken = useCallback(async (): Promise<string | undefined> => {
    try {
      return await auth0.getAccessTokenSilently({
        authorizationParams: { audience: AUTH0_AUDIENCE },
      });
    } catch (err) {
      endLocalSession(err);
      return undefined;
    }
  }, [auth0, endLocalSession]);

  const refreshSession = useCallback(async (): Promise<string | undefined> => {
    try {
      console.log('[AuthContext] Forcing token refresh...');
      const token = await auth0.getAccessTokenSilently({
        authorizationParams: { audience: AUTH0_AUDIENCE },
        cacheMode: 'off',
      });
      console.log('[AuthContext] Token refreshed successfully');
      return token;
    } catch (err) {
      console.error('[AuthContext] Token refresh failed:', err);
      endLocalSession(err);
      throw err;
    }
  }, [auth0, endLocalSession]);

  const value: AuthContextType = {
    isAuthenticated: auth0.isAuthenticated,
    isLoading: auth0.isLoading,
    user: auth0.user as AuthUser | null,
    login,
    logout,
    getAccessToken,
    refreshSession,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

/** Desktop: the sign-in in app/desktop/src/auth.rs, shared with the `observe` CLI. */
function DesktopAuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<DesktopUser | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [signingIn, setSigningIn] = useState(false);
  const signInDone = useRef<(() => void) | null>(null);

  const reload = useCallback(async () => {
    try {
      const who = await desktopUser();
      setUser((prev) => {
        const next = who.signed_in ? who : null;
        return JSON.stringify(prev) === JSON.stringify(next) ? prev : next;
      });
    } catch (err) {
      console.error('[AuthContext] Could not read the sign-in:', err);
      setUser(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  // The sign-in is shared: a terminal or an agent can sign in or out while the app is open.
  // Re-read it when the window comes back to the front.
  useEffect(() => {
    reload();
    const offChanged = onAuthChanged(reload);
    window.addEventListener('focus', reload);
    return () => {
      offChanged();
      window.removeEventListener('focus', reload);
    };
  }, [reload]);

  // Older versions signed in on desktop through Auth0's SPA SDK: drop the tokens it left behind.
  useEffect(() => {
    Object.keys(localStorage)
      .filter((key) => key.startsWith('@@auth0spajs@@'))
      .forEach((key) => localStorage.removeItem(key));
  }, []);

  const userRef = useRef(user);
  userRef.current = user;

  const login = useCallback(() => {
    setSigningIn(true);
    return new Promise<void>((resolve) => {
      signInDone.current = resolve;
    });
  }, []);

  const finishSignIn = useCallback(async (signedIn: boolean) => {
    setSigningIn(false);
    if (signedIn) await reload();
    signInDone.current?.();
    signInDone.current = null;
  }, [reload]);

  const logout = useCallback(() => {
    localStorage.removeItem('observer_auth_tokens');
    setUser(null);
    desktopLogout()
      .catch((err) => console.error('[AuthContext] Sign-out failed:', err))
      .finally(reload); // still signed in if it failed
  }, [reload]);

  const getAccessToken = useCallback(async () => {
    try {
      const token = await desktopToken();
      if (!!token !== !!userRef.current) reload(); // signed in or out elsewhere, or expired
      return token;
    } catch (err) {
      console.warn('[AuthContext] No token:', err);
      return undefined;
    }
  }, [reload]);

  const refreshSession = useCallback(async () => {
    const token = await desktopToken(true);
    await reload();
    return token;
  }, [reload]);

  // Stable between renders: consumers run effects on `user`.
  const authUser = useMemo<AuthUser | null>(
    () => (user ? { ...user, name: user.name ?? undefined, email: user.email ?? undefined, sub: user.sub ?? undefined } : null),
    [user],
  );

  const value: AuthContextType = {
    isAuthenticated: !!user,
    isLoading,
    user: authUser,
    login,
    logout,
    getAccessToken,
    refreshSession,
  };

  return (
    <AuthContext.Provider value={value}>
      {children}
      {signingIn && <DeviceSignInDialog onDone={finishSignIn} />}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextType {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}

// Mock auth for local dev
export function useMockAuth(): AuthContextType {
  return {
    isAuthenticated: false,
    isLoading: false,
    user: { name: 'Local Dev User', email: 'dev@local.host' },
    login: async () => { console.log('[MockAuth] Login called'); },
    logout: () => { console.log('[MockAuth] Logout called'); },
    getAccessToken: async () => 'mock_token',
    refreshSession: async () => {
      console.log('[MockAuth] Refresh session called');
      return 'mock_token';
    },
  };
}
