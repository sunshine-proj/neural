/* Importing the runs whose files are in the results folder. */

import { useState } from "react";

import { toastManager } from "@/components/ui/toast";
import { request } from "@/lib/api";
import { useStore } from "@/lib/store";

/*
 * Show a problem in the corner of the page.
 *
 * Purpose: requests that change something can fail after a click.
 *
 * Parameters:
 *   title - what did not work
 *   error - the reason
 */
export function showProblem(title: string, error: unknown) {
  toastManager.add({
    title, description: (error as Error).message, type: "error",
  });
}

/*
 * Import runs started from a terminal.
 *
 * Purpose: shared by the overview and the history page.
 *
 * Returns: a function that starts the import, and whether it is starting.
 */
export function useImport() {
  const { reload } = useStore();
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    try {
      const { imported, unknown } = await request<{
        imported: number; unknown: string[];
      }>("/import", "POST");
      toastManager.add({
        type: "success",
        title: imported ? `Importing ${imported} runs`
          : "Nothing new to import",
        description: unknown.length
          ? `Left out, because the data set is not there: `
            + unknown.join(", ")
          : "They appear in the history as they are scored.",
      });
      reload();
    } catch (error) {
      showProblem("The import did not start", error);
    }
    setBusy(false);
  };
  return { start, busy };
}
