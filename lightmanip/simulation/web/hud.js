// What stands over the picture: one instruction, the three bodies that get it, and what the one whose turn it is sees.
const INK = "#1b1a18", ORANGE = "#f0560b";
const FONT = 'system-ui, -apple-system, "Segoe UI", "PingFang SC", "Noto Sans", sans-serif';
const BODIES = [ // from left to right, as they stand in the picture, and the names of what belongs to each
  ["Quadruped", "Unitree AS2 + PiPER", ["as2"]],
  ["Humanoid", "Unitree G1", ["g1"]],
  ["Two arms", "I2RT YAM", ["right", "left"]],
];
// Where the bar is on the line when one of them has it, counted in bodies.
const STOPS = Object.fromEntries(BODIES.flatMap(([, , names], i) => names.map((name, k) => [name, i + 0.24 * (k - (names.length - 1) / 2)])));
const OWNERS = { as2: "quadruped", g1: "humanoid", right: "right arm", left: "left arm" };

const ease = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };

export class Hud {
  constructor(canvas) {
    this.canvas = canvas;
    this.clear({ joints: {}, text: "" });
  }

  // joints: how many each robot has
  clear({ joints, text }) {
    Object.assign(this, { joints, text, turn: null, since: -9, until: Infinity, has: null, at: 0, from: 0, moved: -9, time: 0 });
  }

  hear(message) {
    this.time = message.time;
    if (message.kind === "turn") Object.assign(this, { turn: message.name, since: message.time, until: Infinity });
    if (message.kind === "took" || message.kind === "missed") this.until = message.time;
    if (message.kind === "took") this.pass(STOPS[message.name]);
  }

  // The bar on the line under the names goes on to the next one.
  pass(place) {
    Object.assign(this, { from: this.has === null ? place : this.where(), at: place, moved: this.time, has: place });
  }

  where() {
    return this.from + (this.at - this.from) * ease((this.time - this.moved) / 0.9);
  }

  draw(pictures) {
    const { canvas } = this, pen = (this.pen = canvas.getContext("2d")), scale = Math.max(Math.min(canvas.height / 1080, canvas.width / 1500), 0.4 * devicePixelRatio);
    pen.setTransform(scale, 0, 0, scale, 0, 0);
    Object.assign(this, { wide: canvas.width / scale, tall: canvas.height / scale });
    pen.clearRect(0, 0, this.wide, this.tall);
    this.line();
    const seen = ease((this.time - this.since) / 0.5) * (1 - ease((this.time - this.until) / 0.5)); // only while the model looks
    if (this.turn && pictures[this.turn] && seen) this.eye(pictures[this.turn], seen);
  }

  words(text, x, y, { size, weight = 400, alpha = 1, align = "left", color = INK, spacing = 0 }) {
    const { pen } = this;
    Object.assign(pen, { font: `${weight} ${size}px ${FONT}`, fillStyle: color, textAlign: align, globalAlpha: alpha, letterSpacing: `${spacing}px` });
    pen.fillText(text, x, y);
    pen.globalAlpha = 1;
  }

  // The instruction, and under it the bodies on a line. A short orange bar shows which of them has the real one.
  line() {
    const { pen, wide, tall } = this, middle = wide / 2, step = Math.min(430, wide / 3.4), y = tall - 104;
    this.words(`“${this.text}”`, middle, y - 38, { size: 36, weight: 500, align: "center", spacing: -0.4 });
    const place = (i) => middle + (i - 1) * step;
    pen.fillStyle = "#1b1a1822";
    pen.fillRect(place(0) - 40, y, place(2) - place(0) + 80, 2);
    if (this.has !== null) {
      pen.fillStyle = ORANGE;
      pen.beginPath();
      pen.roundRect(place(this.where()) - 40, y - 3, 80, 8, 4);
      pen.fill();
    }
    BODIES.forEach(([body, title, names], i) => {
      const alpha = !this.turn || names.includes(this.turn) ? 1 : 0.42, joints = names.reduce((sum, name) => sum + this.joints[name], 0);
      this.words(body, place(i), y + 42, { size: 24, weight: 600, align: "center", alpha });
      this.words(`${title}, ${joints} joints`, place(i), y + 69, { size: 17, align: "center", alpha: 0.65 * alpha });
    });
  }

  // The only pictures that the model gets are those of the robot's own cameras.
  eye(picture, alpha) {
    const { pen, wide } = this, width = 400, height = 300, x = wide - 64 - width, y = 64;
    pen.save();
    pen.globalAlpha = alpha;
    pen.shadowColor = "#0000002e";
    pen.shadowBlur = 40;
    pen.shadowOffsetY = 12;
    pen.beginPath();
    pen.roundRect(x, y, width, height, 18);
    pen.fill();
    pen.shadowColor = "transparent";
    pen.clip();
    pen.drawImage(picture, x, y, width, height);
    pen.restore();
    this.words(`The ${OWNERS[this.turn]}’s own camera`, x + 2, y + height + 32, { size: 18, alpha: 0.62 * alpha });
  }
}
