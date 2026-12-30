/* Small pieces that several pages share. */

import {
  CheckCircle2Icon, ChevronRightIcon, CircleDashedIcon, CircleSlashIcon,
  LoaderIcon, TriangleAlertIcon,
} from "lucide-react";
import type { ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import {
  Card, CardAction, CardDescription, CardHeader, CardPanel, CardTitle,
} from "@/components/ui/card";
import {
  Collapsible, CollapsiblePanel, CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle,
} from "@/components/ui/empty";
import {
  Progress, ProgressIndicator, ProgressLabel, ProgressTrack,
} from "@/components/ui/progress";
import {
  Select, SelectItem, SelectPopup, SelectTrigger, SelectValue,
} from "@/components/ui/select";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { Run, Status } from "@/lib/api";
import { cn } from "@/lib/utils";

const MAX_TABLE_ROWS = 200;

const STATUSES: Record<Status, {
  label: string;
  variant: "secondary" | "info" | "success" | "error" | "warning";
  icon: typeof LoaderIcon;
}> = {
  queued: { label: "Waiting", variant: "secondary", icon: CircleDashedIcon },
  running: { label: "Training", variant: "info", icon: LoaderIcon },
  finished: { label: "Finished", variant: "success", icon: CheckCircle2Icon },
  failed: { label: "Failed", variant: "error", icon: TriangleAlertIcon },
  stopped: { label: "Stopped", variant: "warning", icon: CircleSlashIcon },
};

/*
 * Show the title of a page with its controls.
 *
 * Purpose: the same top on every page.
 *
 * Parameters:
 *   title    - name of the page
 *   text     - one line that explains it
 *   children - controls at the right
 */
export function PageHeader({ title, text, children }: {
  title: ReactNode; text?: ReactNode; children?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <h1 className="font-heading font-semibold text-2xl">{title}</h1>
        {text && <p className="mt-1 text-muted-foreground text-sm">{text}</p>}
      </div>
      <div className="flex flex-wrap items-center gap-2">{children}</div>
    </div>
  );
}

/*
 * Show content in a card with a title.
 *
 * Purpose: every chart and table sits in one of these.
 *
 * Parameters:
 *   title     - what is shown
 *   text      - how to read it
 *   action    - control at the top right
 *   className - extra classes, such as the width in a grid
 *   children  - the content
 */
export function Panel({ title, text, action, className, children }: {
  title: ReactNode; text?: ReactNode; action?: ReactNode;
  className?: string; children: ReactNode;
}) {
  return (
    <Card className={cn("min-w-0", className)}>
      <CardHeader>
        <CardTitle className="text-base">{title}</CardTitle>
        {text && <CardDescription>{text}</CardDescription>}
        {action && <CardAction>{action}</CardAction>}
      </CardHeader>
      <CardPanel className="min-w-0">{children}</CardPanel>
    </Card>
  );
}

/*
 * Show one number with its name.
 *
 * Purpose: the row of figures at the top of a page.
 *
 * Parameters:
 *   label - name of the number
 *   value - the number as text
 *   note  - what it refers to
 */
export function Figure({ label, value, note }: {
  label: string; value: ReactNode; note?: ReactNode;
}) {
  return (
    <Card>
      <CardPanel className="p-5">
        <div className="text-muted-foreground text-sm">{label}</div>
        <div className="mt-1 text-balance font-semibold text-2xl leading-tight">{value}</div>
        {note && (
          <div className="mt-1 truncate text-muted-foreground text-xs">
            {note}
          </div>
        )}
      </CardPanel>
    </Card>
  );
}

/*
 * Show the state of a run.
 *
 * Purpose: icon and word together, so colour is not the only cue.
 *
 * Parameters:
 *   status - state of the run
 */
export function StatusBadge({ status }: { status: Status }) {
  const { label, variant, icon: Icon } = STATUSES[status];
  return (
    <Badge variant={variant}>
      <Icon className={cn("size-3", status === "running"
        && "animate-spin motion-reduce:animate-none")} />
      {label}
    </Badge>
  );
}

/*
 * Show how far a run has come.
 *
 * Purpose: a progress bar, which only moves to and fro while the number of
 * epochs is not known yet.
 *
 * Parameters:
 *   run   - the run
 *   label - text above the bar
 */
export function RunProgress({ run, label }: { run: Run; label: ReactNode }) {
  const known = run.epoch !== null && Boolean(run.epochs);
  const percent = known ? 100 * run.epoch! / run.epochs! : null;
  const epochs = known
    ? `epoch ${run.epoch!.toLocaleString("en")} of `
      + run.epochs!.toLocaleString("en")
    : run.status === "queued" ? "waiting" : "starting";
  return (
    <Progress value={percent} getAriaValueText={() => epochs}>
      <div className="flex items-baseline justify-between gap-3">
        <ProgressLabel className="min-w-0 truncate">{label}</ProgressLabel>
        <span className="shrink-0 text-muted-foreground text-xs tabular-nums">
          {epochs}
        </span>
      </div>
      <ProgressTrack>
        <ProgressIndicator className={cn("bg-(--series-1)", !known
          && "w-1/3 animate-pulse motion-reduce:animate-none")} />
      </ProgressTrack>
    </Progress>
  );
}

/*
 * Say that there is nothing to show, and what to do about it.
 *
 * Purpose: never leave a blank area.
 *
 * Parameters:
 *   title    - what is missing
 *   text     - why, or what to do
 *   children - optional button
 */
export function Nothing({ title, text, children }: {
  title: string; text?: ReactNode; children?: ReactNode;
}) {
  return (
    <Empty className="py-10 md:py-12">
      <EmptyHeader>
        <EmptyMedia variant="icon"><CircleDashedIcon /></EmptyMedia>
        <EmptyTitle className="text-base">{title}</EmptyTitle>
        {text && <EmptyDescription>{text}</EmptyDescription>}
      </EmptyHeader>
      {children}
    </Empty>
  );
}

export interface Choice<T extends string> { value: T; label: string }

/*
 * Choose one of a few things with buttons side by side.
 *
 * Purpose: steps ahead, ranges and views.
 *
 * Parameters:
 *   label    - name for screen readers
 *   choices  - what can be chosen
 *   value    - the current choice
 *   onChange - receives the new choice
 */
export function Choose<T extends string>(
  { label, choices, value, onChange }: {
    label: string; choices: Choice<T>[]; value: T;
    onChange: (value: T) => void;
  },
) {
  return (
    <ToggleGroup
      aria-label={label} size="sm" value={[value]} variant="outline"
      onValueChange={(values) => values[0] && onChange(values[0] as T)}
    >
      {choices.map((choice) => (
        <ToggleGroupItem key={choice.value} value={choice.value}>
          {choice.label}
        </ToggleGroupItem>
      ))}
    </ToggleGroup>
  );
}

/*
 * Choose one thing from a list.
 *
 * Purpose: data sets, networks and other longer lists.
 *
 * Parameters:
 *   label     - name for screen readers
 *   choices   - what can be chosen
 *   value     - the current choice
 *   onChange  - receives the new choice
 *   className - extra classes, such as the width
 */
export function Pick<T extends string>(
  { label, choices, value, onChange, className }: {
    label: string; choices: Choice<T>[]; value: T;
    onChange: (value: T) => void; className?: string;
  },
) {
  return (
    <Select
      items={choices} value={value}
      onValueChange={(next) => next !== null && onChange(next as T)}
    >
      <SelectTrigger aria-label={label} className={cn("w-44", className)}>
        <SelectValue />
      </SelectTrigger>
      <SelectPopup>
        {choices.map((choice) => (
          <SelectItem key={choice.value} value={choice.value}>
            {choice.label}
          </SelectItem>
        ))}
      </SelectPopup>
    </Select>
  );
}

/*
 * Offer the data of a chart as a table.
 *
 * Purpose: screen readers and copy and paste need text. Long data is thinned
 * evenly.
 *
 * Parameters:
 *   columns - titles of the columns
 *   rows    - the cells as text, one list per row
 *   title   - name of the button that opens the table
 */
export function DataTable({ columns, rows, title = "Show as table" }: {
  columns: string[]; rows: ReactNode[][]; title?: string;
}) {
  const step = Math.ceil(rows.length / MAX_TABLE_ROWS) || 1;
  const shown = rows.filter((_, i) => i % step === 0);
  return (
    <Collapsible className="mt-3">
      <CollapsibleTrigger className="group flex cursor-pointer items-center
        gap-1 rounded text-muted-foreground text-xs hover:text-foreground">
        <ChevronRightIcon
          className="size-3.5 transition-transform
            group-data-panel-open:rotate-90" />
        {title}
      </CollapsibleTrigger>
      <CollapsiblePanel>
        <div className="mt-2 max-h-72 overflow-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                {columns.map((column) => (
                  <TableHead key={column}>{column}</TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {shown.map((row, i) => (
                <TableRow key={i}>
                  {row.map((cell, j) => (
                    <TableCell className="tabular-nums" key={j}>
                      {cell}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
        {step > 1 && (
          <p className="mt-1 text-muted-foreground text-xs">
            Every {step}th of {rows.length} rows.
          </p>
        )}
      </CollapsiblePanel>
    </Collapsible>
  );
}
