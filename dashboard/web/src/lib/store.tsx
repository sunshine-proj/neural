/* What every page needs: the catalog, the runs and the colour theme. */

import {
  createContext, type ReactNode, useContext, useEffect, useMemo, useState,
} from "react";

import { type Catalog, isActive, type Run, useApi } from "@/lib/api";

const ACTIVE_POLL_MS = 1000;
const IDLE_POLL_MS = 5000;
const THEME_KEY = "neural-lab-theme";

interface Store {
  catalog: Catalog;
  runs: Run[];
  error: string | null;
  reload: () => void;
  dark: boolean;
  setDark: (dark: boolean) => void;
}

const StoreContext = createContext<Store | null>(null);

/*
 * Read the theme to start with.
 *
 * Purpose: the reader's last choice, else that of the system.
 *
 * Returns: true for the dark theme.
 */
function startsDark(): boolean {
  const saved = localStorage.getItem(THEME_KEY);
  return saved ? saved === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
}

/*
 * Load the shared data and hand it to the pages.
 *
 * Purpose: pages can rely on the catalog and the runs being there. The runs
 * are asked for more often while one is training.
 *
 * Parameters:
 *   children - the pages
 *   fallback - shows the state until the data is there
 */
export function StoreProvider({ children, fallback }: {
  children: ReactNode;
  fallback: (error: string | null) => ReactNode;
}) {
  const [busy, setBusy] = useState(false);
  const [dark, setDark] = useState(startsDark);
  const catalog = useApi<Catalog>("/catalog");
  const runs = useApi<Run[]>("/runs", busy ? ACTIVE_POLL_MS : IDLE_POLL_MS);

  useEffect(() => {
    setBusy(Boolean(runs.data?.some(isActive)));
  }, [runs.data]);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem(THEME_KEY, dark ? "dark" : "light");
  }, [dark]);

  const reloadRuns = runs.reload;
  const reloadCatalog = catalog.reload;
  const store = useMemo(() => catalog.data && runs.data && {
    catalog: catalog.data, runs: runs.data, error: runs.error,
    reload: () => { reloadRuns(); reloadCatalog(); },
    dark, setDark,
  }, [catalog.data, runs.data, runs.error, reloadRuns, reloadCatalog, dark]);

  if (!store) return fallback(catalog.error ?? runs.error);
  return (
    <StoreContext.Provider value={store}>{children}</StoreContext.Provider>
  );
}

/*
 * Get the shared data.
 *
 * Purpose: used by the pages, always below StoreProvider.
 *
 * Returns: the store.
 */
export function useStore(): Store {
  const store = useContext(StoreContext);
  if (!store) throw new Error("useStore needs a StoreProvider above it");
  return store;
}
