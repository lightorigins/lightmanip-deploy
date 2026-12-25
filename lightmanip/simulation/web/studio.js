// Connects the page to the simulation, draws it, takes the model's pictures, and runs the panel.
import { Chart } from "./chart.js";
import { Link, showKey, showPlaces } from "./link.js";
import { COLORS, Plans } from "./plans.js";
import { Room } from "./room.js";
import { Tape } from "./tape.js";
import { View } from "./view.js";
import { PLANS } from "./world.js";

const get = (id) => document.getElementById(id);
const NAMES = { top: "Top", left: "Left", right: "Right", single: "Hand" };
const FRAME = 0;

const view = await View.open(get("view"), get("cover"), Room), { world } = view;
const plans = new Plans(world.scene, COLORS), chart = new Chart(get("chart"));

const FILM = [640, 480], SMALL = [480, 360];
let views = {}; // the small views' canvases, by the camera's name and in the order in which the server takes the pictures
const film = new OffscreenCanvas(...FILM);
const darkroom = new Worker("develop.js");
darkroom.onmessage = ({ data }) => link.socket.send(data);

let latest = null, ready = false, turn = 0;
let tape = null, warmup = 0; // for a run of the server's own, which begins when this many frames have been drawn

// Pictures of exactly the state that the server asks about, without the plans.
function shoot(frame) {
  view.fit(FILM);
  world.apply(frame);
  const pictures = Object.keys(views).map((name) => {
    view.draw(name, film, false);
    return film.transferToImageBitmap();
  });
  world.apply(latest ?? frame);
  view.render();
  darkroom.postMessage({ id: frame[1], pictures }, pictures);
}

// Drawing

const pace = { frames: 0, since: performance.now(), sim: null };

view.renderer.setAnimationLoop(() => {
  if (!ready || !latest) return;
  view.fit(FILM);
  view.controls.update();
  world.apply(latest);
  const names = Object.keys(views), name = names[turn++ % names.length]; // one small view in each frame
  view.draw(name, views[name], get("plans").checked);
  view.render();
  tape?.frame();
  if (warmup && !--warmup) begin();
  if (turn % 3 === 0) chart.draw();
  get("cover").hidden = true;
  pace.frames++;
  const now = performance.now();
  if (now - pace.since > 1000) {
    const seconds = (now - pace.since) / 1000;
    get("fps").textContent = `${Math.round(pace.frames / seconds)} fps`;
    if (pace.sim !== null) get("pace").textContent = `${((latest[1] - pace.sim) / seconds).toFixed(2)}×`;
    Object.assign(pace, { frames: 0, since: now, sim: latest[1] });
  }
});

// The panel

const say = (text, tone = "") => { get("note").textContent = text; get("note").className = tone; };

function showRun(run) {
  const running = run.state === "starting" || run.state === "running";
  get("start").textContent = running ? "Stop" : "Start";
  for (const id of ["task", "seed", "instruction", "speed", "steps", "reset", "key", "save"]) get(id).disabled = running;
  get("done").textContent = run.total ? `${run.done} of ${run.total}` : "–";
  get("count").textContent = run.step ?? "–";
  if (run.latency) get("latency").textContent = `${run.latency} ms`;
  if (run.state === "idle") say("Start sends camera pictures to the LightManip-0 API. Each request counts toward your usage.");
  if (run.state === "starting") say("Asking the model for its first plan…");
  if (run.state === "running") say(`Running for ${run.seconds.toFixed(0)} s`);
  if (run.state === "ended") {
    const plain = run.fallbacks ? ` MuJoCo's own renderer drew ${run.fallbacks} observations, because this page was too slow.` : "";
    say(`${run.success ? "Success" : "Ended"} after ${run.seconds.toFixed(0)} s: ${run.reason}.${plain}`, run.success ? "good" : run.failed ? "bad" : "");
    plans.clear();
    tape?.stop();
  }
}

// The page is ready for the run, and films it.
function begin() {
  tape = new Tape(() => [get("view"), ...Object.values(views)], {
    piece: (data) => link.socket.send(new Blob([new Uint32Array(1), data])), // 0 is not the number of a shot
    end: () => order({ do: "filmed" }),
  });
  order({ do: "ready", film: tape.kind });
}

// Another robot has other cameras and arms, and may stand somewhere else.
function showRobot({ arms, cameras, desk: [x, y, z], eye: from, focus: at }) {
  const two = arms.length > 1, order = Object.keys(cameras);
  views = {};
  const figures = Object.fromEntries(order.map((name) => {
    const canvas = (views[name] = Object.assign(document.createElement("canvas"), { width: SMALL[0], height: SMALL[1] }));
    const figure = document.createElement("figure"), caption = document.createElement("figcaption");
    caption.textContent = name === "top" ? "Ego" : two ? `${NAMES[name]} wrist` : "Wrist";
    figure.append(canvas, caption);
    return [name, figure];
  }));
  get("cameras").replaceChildren(...["left", "top", "right"].filter((name) => figures[name]).map((name) => figures[name]));
  const entries = arms.map((name, i) => [["left", "right"][i], two ? `${NAMES[name]} hand's plan` : "The hand's plan"]);
  get("legend").replaceChildren(...[...entries, ["trail", "where the hand has been"]].map(([className, textContent]) => Object.assign(document.createElement("span"), { className, textContent })));
  plans.count = arms.length;
  view.look([x + from[0], y + from[1], z + from[2]], [x + at[0], y + at[1], z + at[2]]);
}

const options = (names, chosen) => Object.entries(names).map(([name, text]) => new Option(text, name, false, name === chosen));

async function showScene(message) {
  ready = false;
  const other = world.robot !== message.robot;
  await world.load(message);
  if (other) showRobot(message);
  latest = null;
  plans.clear(true);
  chart.clear(message.arms.length);
  get("robot").textContent = message.robots[message.robot];
  if (!message.job) showPlaces(message);
  const titles = Object.keys(message.tasks).map((name) => [name, name[0].toUpperCase() + name.slice(1)]);
  get("task").replaceChildren(...options(Object.fromEntries(titles), message.task));
  get("seed").value = message.seed;
  const { instruction, max_steps: steps, time_scale: speed } = message.job ?? { instruction: message.tasks[message.task] };
  get("instruction").value = instruction;
  if (steps) Object.assign(get("steps"), { value: steps });
  if (speed) get("speed").value = speed;
  showRun(message.run);
  showKey({ set: message.key, api: message.api }, false);
  get("start").disabled = get("reset").disabled = false;
  ready = true;
  if (message.film) warmup = 10; // the first frames are slow
}

const order = (what) => link.order(what);
const reset = () => order({ do: "reset", robot: world.robot, task: get("task").value, seed: Number(get("seed").value) });
get("reset").onclick = get("task").onchange = get("seed").onchange = reset;
get("plans").onchange = (event) => view.eye.layers[event.target.checked ? "enable" : "disable"](PLANS);
get("start").onclick = () => {
  if (get("start").textContent === "Stop") return order({ do: "stop" });
  order({ do: "start", instruction: get("instruction").value, max_steps: Number(get("steps").value), time_scale: Number(get("speed").value) });
};

const link = new Link({
  async hear(message) {
    if (message.type === "scene") await showScene(message);
    if (message.type === "run") showRun(message);
    if (message.type === "note") say(message.text, "bad");
    if (message.type === "over") {
      link.over = true;
      get("start").disabled = get("reset").disabled = true;
      say(`${get("note").textContent} ${message.text}`, get("note").className);
    }
    if (message.type === "plan") { message.arms.forEach((rows, i) => plans.show(rows, i)); chart.planned(message); }
  },
  see(frame) {
    if (!ready || frame.length !== world.head + 7 * world.bodies.length) return;
    if (frame[0] !== FRAME) return shoot(frame);
    latest = frame;
    plans.follow(frame);
    chart.moved(frame);
  },
  lost(text) {
    get("start").disabled = get("reset").disabled = true;
    say(text, "bad");
  },
});
window.studio = { world, eye: view.eye, controls: view.controls, renderer: view.renderer, darkroom, shoot, frame: () => latest }; // for a look from the console
