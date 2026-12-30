/* A canvas that is sharp on every screen and knows the page's colours. */

import { type MouseEvent, type ReactNode, useEffect, useRef, useState }
  from "react";

import { useStore } from "@/lib/store";

export interface Paint {
  context: CanvasRenderingContext2D;
  width: number;
  height: number;
  color: (name: string) => string;
}

/*
 * Draw on a canvas, again whenever something changes.
 *
 * Purpose: thousands of weights change ten times a second during a replay,
 * too many for single elements of the page.
 *
 * Parameters:
 *   label  - description for screen readers
 *   height - height in pixels, or a function of the width
 *   draw   - draws everything; the canvas has been cleared
 *   tipAt  - text for the point under the pointer, or null
 */
export function Canvas({ label, height, draw, tipAt }: {
  label: string;
  height: number | ((width: number) => number);
  draw: (paint: Paint) => void;
  tipAt: (x: number, y: number, width: number, height: number) => ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const [pointer, setPointer] = useState<[number, number] | null>(null);
  const { dark } = useStore();
  const tall = typeof height === "number" ? height : height(width);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const element = canvas.current!;
    const context = element.getContext("2d");
    if (!context || width === 0) return;
    const scale = window.devicePixelRatio || 1;
    element.width = width * scale;
    element.height = tall * scale;
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, tall);
    const style = getComputedStyle(element);
    draw({ context, width, height: tall,
      color: (name) => style.getPropertyValue(`--${name}`).trim() });
  }, [draw, width, tall, dark]);

  const move = (event: MouseEvent) => {
    const bounds = canvas.current!.getBoundingClientRect();
    setPointer([event.clientX - bounds.left, event.clientY - bounds.top]);
  };
  const tip = pointer && tipAt(pointer[0], pointer[1], width, tall);

  return (
    <div className="relative" ref={box}>
      <canvas aria-label={label} className="block w-full" ref={canvas}
        role="img" style={{ height: tall }} onMouseLeave={() =>
          setPointer(null)} onMouseMove={move} />
      {tip && (
        <div className="pointer-events-none absolute z-10 w-max max-w-64
          rounded-lg border bg-popover px-2.5 py-1.5 text-xs shadow-lg/5"
          style={{
            left: pointer[0], top: pointer[1] + 16,
            transform: `translateX(${-100 * pointer[0] / width}%)`,
          }}>
          {tip}
        </div>
      )}
    </div>
  );
}
