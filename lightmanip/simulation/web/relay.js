// The page of the relay: draws the robots, and tells whose turn it is.
import { Gallery } from "./gallery.js";
import { Hud } from "./hud.js";
import { Link, showKey, showPlaces } from "./link.js";
import { Plans } from "./plans.js";
import { View } from "./view.js";
import { PLANS } from "./world.js";

const get = (id) => document.getElementById(id);
const SMALL = [800, 600];

const view = await View.open(get("view"), get("cover"), Gallery), { world } = view, hud = new Hud(get("hud"));
let plans = null, names = [], pictures = {}, latest = null, ready = false;

export function draw() {
  const { canvas } = hud, { clientWidth, clientHeight } = canvas.parentElement, ratio = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(clientWidth * ratio) || canvas.height !== Math.round(clientHeight * ratio)) {
    [canvas.width, canvas.height] = [Math.round(clientWidth * ratio), Math.round(clientHeight * ratio)];
  }
  view.fit(SMALL);
  view.controls.update();
  world.apply(latest);
  if (hud.turn) view.draw(hud.turn, pictures[hud.turn], false); // the robot does not see the plans
  view.render();
  hud.draw(pictures);
}

view.renderer.setAnimationLoop(() => {
  if (!ready || !latest) return;
  draw();
  get("cover").hidden = true;
});

const say = (text, tone = "") => { get("note").textContent = text; get("note").className = tone; };

export function hear(message) {
  hud.hear(message);
  if (message.kind === "plan") plans.show(message.points, names.indexOf(message.name));
  if (message.kind === "turn") plans.clear();
  if (message.kind === "state") showState(message);
}

function showState({ state, seconds, problem }) {
  const running = state === "running";
  get("start").textContent = running ? "Stop" : "Start";
  get("reset").disabled = running;
  document.body.classList.toggle("running", running);
  if (state === "idle") say("Start sends camera pictures to the LightManip-0 API. A relay takes about 80 requests, and each counts toward your usage.");
  if (state === "running") say("");
  if (state === "passed") say(`Passed on to the last one in ${seconds} s.`, "good");
  if (state === "stopped") say(`Stopped after ${seconds} s.`);
  if (state === "failed") say(problem, "bad");
}

export async function showScene(message) {
  ready = false;
  view.wide = 16 / 9;
  if (!world.robot) view.look([5.1, -1.0, 1.5], [0.25, 0.1, 0.52]);
  await world.load(message);
  names = Object.keys(message.joints);
  plans ??= new Plans(world.scene, names.map(() => 0xf0560b));
  plans.clear(true);
  pictures = Object.fromEntries(names.map((name) => [name, Object.assign(document.createElement("canvas"), { width: SMALL[0], height: SMALL[1] })]));
  get("seed").value = message.seed;
  hud.clear(message);
  showPlaces(message);
  showState({ state: message.state });
  message.news.forEach(hear);
  showKey({ set: message.key, api: message.api }, false);
  get("start").disabled = false;
  get("reset").disabled = message.state === "running";
  latest = null;
  ready = true;
}

export function see(frame) {
  if (!ready || frame.length !== world.head + 7 * world.bodies.length) return;
  latest = frame;
  hud.time = frame[1];
}

const link = new Link({
  async hear(message) {
    if (message.type === "scene") await showScene(message);
    if (message.type === "news") hear(message);
    if (message.type === "note") say(message.text, "bad");
  },
  see,
  lost(text) {
    get("start").disabled = get("reset").disabled = true;
    say(text, "bad");
  },
});
get("reset").onclick = get("seed").onchange = () => link.order({ do: "reset", seed: Number(get("seed").value) });
get("start").onclick = () => link.order({ do: get("start").textContent === "Stop" ? "stop" : "start" });
get("plans").onchange = (event) => view.eye.layers[event.target.checked ? "enable" : "disable"](PLANS);
window.relay = { view, hud, plans: () => plans, pictures: () => pictures, draw, hear, see }; // for a look from the console
