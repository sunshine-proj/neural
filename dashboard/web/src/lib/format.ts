/* Turning values into text, the same way on every page. */

const SMALLEST_PLAIN = 0.001;
const LARGEST_PLAIN = 1_000_000;

/*
 * Show a number with a few significant digits.
 *
 * Purpose: losses range from 1e-17 to thousands.
 *
 * Parameters:
 *   value  - the number, or null if there is none
 *   digits - significant digits
 *
 * Returns: the text, a dash for a missing number.
 */
export function formatNumber(
  value: number | null | undefined, digits = 4,
): string {
  if (value === null || value === undefined || !Number.isFinite(value))
    return "—";
  const size = Math.abs(value);
  if (size !== 0 && (size < SMALLEST_PLAIN || size >= LARGEST_PLAIN))
    return value.toExponential(Math.max(0, digits - 2));
  return Number(value.toPrecision(digits)).toLocaleString("en", {
    maximumSignificantDigits: digits,
  });
}

/*
 * Show a fraction as a percentage.
 *
 * Purpose: accuracies are stored as fractions.
 *
 * Parameters:
 *   fraction - number from 0 to 1, or null
 *
 * Returns: text such as "87.5 %", or a dash.
 */
export function formatPercent(fraction: number | null | undefined): string {
  return fraction === null || fraction === undefined
    ? "—" : `${(100 * fraction).toFixed(1)} %`;
}

/*
 * Show a ratio such as "120×".
 *
 * Purpose: how many times smaller an error is than the baseline's.
 *
 * Parameters:
 *   ratio - number above 0
 *
 * Returns: the text, with more digits near 1, where they matter.
 */
export function formatRatio(ratio: number): string {
  if (ratio === 1) return "1×";
  if (ratio >= LARGEST_PLAIN)
    return `${ratio.toLocaleString("en", {
      notation: "compact", maximumSignificantDigits: 3 })}×`;
  if (ratio >= 100) return `${Math.round(ratio).toLocaleString("en")}×`;
  if (ratio >= 10) return `${ratio.toFixed(1)}×`;
  return `${ratio.toFixed(ratio > 0.9 && ratio < 1.1 ? 4 : 2)}×`;
}

/*
 * Show a length of time.
 *
 * Purpose: training times.
 *
 * Parameters:
 *   seconds - the time, or null if not known
 *
 * Returns: text such as "2 min 5 s".
 */
export function formatDuration(seconds: number | null): string {
  if (seconds === null) return "—";
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ${Math.round(seconds % 60)} s`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

/*
 * Show a date and time.
 *
 * Purpose: when a run was started.
 *
 * Parameters:
 *   seconds - seconds since 1970
 *
 * Returns: text in the reader's own format.
 */
export function formatDate(seconds: number): string {
  return new Date(seconds * 1000).toLocaleString(undefined, {
    dateStyle: "medium", timeStyle: "short",
  });
}
