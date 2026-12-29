// Each hand's position over the last seconds, with the plans: pale where they are past, dashed ahead.
import { COLORS } from "./plans.js";

const PAST = 5, AHEAD = 0.8; // seconds
const ROWS = ["forward", "sideways", "up"];
const css = (color, alpha = 1) => `rgba(${color >> 16}, ${(color >> 8) & 255}, ${color & 255}, ${alpha})`;

export class Chart {
  constructor(canvas) {
    this.canvas = canvas;
    this.clear();
  }

  clear(arms = this.arms) {
    this.arms = arms; // how many
    this.motion = []; // [time, [x, y, z] of each hand]
    this.plans = []; // [times, rows of each hand]
  }

  moved(frame) {
    const time = frame[1], hands = Array.from({ length: this.arms }, (_, i) => [...frame.subarray(2 + 3 * i, 5 + 3 * i)]);
    if (this.motion.length && time < this.motion.at(-1)[0]) this.clear();
    this.motion.push([time, ...hands]);
    while (this.motion[0][0] < time - PAST) this.motion.shift();
    while (this.plans.length && this.plans[0][0].at(-1) < time - PAST) this.plans.shift();
  }

  planned({ arms, interval }) {
    if (!this.motion.length) return;
    const now = this.motion.at(-1)[0];
    this.plans.push([arms[0].map((_, i) => now + i * interval), ...arms]);
  }

  draw() {
    const { canvas } = this, ratio = devicePixelRatio, width = canvas.clientWidth, height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * ratio)) [canvas.width, canvas.height] = [Math.round(width * ratio), Math.round(height * ratio)];
    const pen = canvas.getContext("2d");
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, height);
    if (!this.motion.length) return;
    const now = this.motion.at(-1)[0], x = (time) => ((time - now + PAST) / (PAST + AHEAD)) * width, tall = height / ROWS.length;
    pen.font = "11px -apple-system, sans-serif";
    ROWS.forEach((name, k) => {
      const top = k * tall + 16, bottom = (k + 1) * tall - 5;
      const values = this.motion.flatMap(([, ...hands]) => hands.map((v) => v[k])).concat(this.plans.flatMap(([, ...hands]) => hands.flat().map((v) => v[k])));
      let low = Math.min(...values), high = Math.max(...values);
      const room = Math.max(0.02 - (high - low), 0) / 2 + 0.05 * (high - low);
      low -= room; high += room;
      const y = (value) => bottom - ((value - low) / (high - low)) * (bottom - top);
      pen.fillStyle = "#f4f6f5";
      pen.fillRect(0, top, width, bottom - top);
      pen.fillStyle = "#e6ecff";
      pen.fillRect(x(now), top, width - x(now), bottom - top);
      pen.fillStyle = "#6b7573";
      pen.fillText(name, 0, top - 5);
      pen.textAlign = "right";
      pen.fillText(`${(100 * low).toFixed(0)} to ${(100 * high).toFixed(0)} cm`, width, top - 5);
      pen.textAlign = "left";
      const line = (points) => {
        pen.beginPath();
        points.forEach(([time, value], i) => pen[i ? "lineTo" : "moveTo"](x(time), y(value)));
        pen.stroke();
      };
      for (let arm = 1; arm <= this.arms; arm++) {
        this.plans.forEach(([times, ...hands], i) => {
          const newest = i === this.plans.length - 1;
          pen.lineWidth = newest ? 2 : 1.5;
          pen.strokeStyle = css(COLORS[arm - 1], newest ? 0.9 : 0.3);
          pen.setLineDash(newest ? [4, 3] : []);
          line(times.map((time, j) => [time, hands[arm - 1][j][k]]));
        });
        pen.setLineDash([]);
        pen.lineWidth = 1.5;
        pen.strokeStyle = css(COLORS[arm - 1]);
        line(this.motion.map((entry) => [entry[0], entry[arm][k]]));
      }
    });
  }
}
