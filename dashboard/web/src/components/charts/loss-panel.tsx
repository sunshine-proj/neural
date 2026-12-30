/* The loss, and for classifiers the accuracy, over the epochs. */

import { useState } from "react";

import {
  type LineSeries, LinePanel, type Point,
} from "@/components/charts/line-panel";
import { Nothing } from "@/components/common";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import type { EpochRecord } from "@/lib/api";

export interface Curve { name: string; color: string; records: EpochRecord[] }

/*
 * Draw the training curves of one or more runs.
 *
 * Purpose: one run shows training and test loss in two colours; several runs
 * have a colour each, and their test loss is dashed.
 *
 * Parameters:
 *   curves - the runs
 *   mark   - epoch to mark, while replaying a run
 *   onPick - called with an epoch when a chart is clicked
 *   height - height of each chart in pixels
 */
export function LossPanel({ curves, mark, onPick, height }: {
  curves: Curve[]; mark?: number; onPick?: (epoch: number) => void;
  height?: number;
}) {
  const [log, setLog] = useState(true);
  const single = curves.length === 1;

  /*
   * Collect the lines and points for one measure.
   *
   * Purpose: loss and accuracy are drawn alike.
   *
   * Parameters:
   *   train - field measured on the training data
   *   test  - field measured on data not trained on
   *
   * Returns: the lines that have values, and the points.
   */
  const collect = (train: "loss" | "accuracy",
    test: "validation_loss" | "validation_accuracy") => {
    const points = new Map<number, Point>();
    const lines: LineSeries[] = [];
    curves.forEach((curve, i) => {
      for (const [field, kind] of [[train, "training"], [test, "test"]]) {
        const id = `${kind}${i}`;
        const name = field as keyof EpochRecord;
        if (!curve.records.some((record) => record[name] !== null)) continue;
        const isTest = kind === "test";
        lines.push({
          id, dashed: isTest && !single,
          name: single ? `On ${kind} data` : `${curve.name}, ${kind}`,
          color: isTest && single ? "var(--series-2)" : curve.color,
        });
        for (const record of curve.records) {
          const point = points.get(record.epoch) ?? { x: record.epoch };
          point[id] = record[name];
          points.set(record.epoch, point);
        }
      }
    });
    return { lines, points: [...points.values()]
      .sort((a, b) => a.x! - b.x!) };
  };

  const loss = collect("loss", "validation_loss");
  const accuracy = collect("accuracy", "validation_accuracy");
  const marks = mark === undefined ? [] : [{ x: mark, label: "" }];
  if (loss.lines.length === 0)
    return <Nothing title="No training curve"
      text="Linear autoregression has no epochs, and imported runs did not
        record how the loss went." />;

  return (
    <div className="space-y-6">
      <div>
        <div className="mb-2 flex items-center justify-between">
          <h4 className="font-medium text-sm">Loss</h4>
          <Label className="font-normal text-xs">
            <Switch checked={log} onCheckedChange={setLog} />
            Logarithmic
          </Label>
        </div>
        <LinePanel data={loss.points} height={height} log={log} marks={marks}
          onPick={onPick} series={loss.lines} xLabel="Epoch" />
      </div>
      {accuracy.lines.length > 0 && (
        <div>
          <h4 className="mb-2 font-medium text-sm">Accuracy</h4>
          <LinePanel data={accuracy.points} height={height} marks={marks}
            onPick={onPick} percent series={accuracy.lines} xLabel="Epoch" />
        </div>
      )}
    </div>
  );
}
