// The photo studio in which the robots stand: a grey backdrop without corners, softboxes, and a table of pale oak.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { float, floor, fract, fwidth, hash, mix, mod, mx_noise_float, normalize, positionLocal, smoothstep, texture, uv, vec2, vec3 } from "three/tsl";
import { print, sign, wordmark } from "./brand.js";
import { softShadow, useGrades } from "./optics.js";

export const BURNT = { color: 0x5d3b22, roughness: 0.86, opacity: 0.82 };
const SOFT = 0.075; // half the angle under which the sun appears, in radians: it is a lamp close by

function toward(azimuth, elevation, far) {
  const [a, e] = [azimuth, elevation].map(THREE.MathUtils.degToRad);
  return new THREE.Vector3(Math.cos(a) * Math.cos(e), Math.sin(a) * Math.cos(e), Math.sin(e)).multiplyScalar(far);
}

// What lights the room and what shiny things mirror: softboxes in the dark, and two black flags that give edges contrast.
function softboxes() {
  const room = new THREE.Scene();
  const sky = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide });
  sky.colorNode = mix(vec3(0.34, 0.335, 0.33), vec3(0.62, 0.64, 0.67), smoothstep(-0.4, 0.8, normalize(positionLocal).z));
  room.add(new THREE.Mesh(new THREE.SphereGeometry(20, 48, 32), sky));
  for (const [wide, tall, azimuth, elevation, far, light, tint] of [
    [4.5, 3, 62, 52, 5, 4.2, 0xfff6ea], // the main one
    [1, 5, 172, 22, 5, 7, 0xeef4ff], // behind the robot, for its outline
    [1.4, 4.5, -62, 18, 5, 3.2, 0xf4f7ff],
    [5, 1, 0, 80, 5, 1.8, 0xffffff],
    [3, 4, 118, 5, 6, 0.06, 0xffffff],
    [2, 4, -112, 8, 6, 0.06, 0xffffff],
  ]) {
    const glow = new THREE.MeshBasicMaterial({ color: new THREE.Color(tint).multiplyScalar(light), side: THREE.DoubleSide });
    const box = new THREE.Mesh(new THREE.PlaneGeometry(wide, tall), glow);
    box.position.copy(toward(azimuth, elevation, far));
    box.up.set(0, 0, 1);
    box.lookAt(0, 0, 0);
    room.add(box);
  }
  return room;
}

// The floor, which bends up into the wall. Only its inside is drawn, so nothing is in the way from farther out.
function backdrop(wide) {
  const bend = new THREE.QuadraticBezierCurve(new THREE.Vector2(2.4, 0), new THREE.Vector2(4.6, 0), new THREE.Vector2(4.6, 2.2));
  const outline = [new THREE.Vector2(0, 0), ...bend.getPoints(60), new THREE.Vector2(4.6, 16)]; // tall windows show a lot of the wall
  const paper = new THREE.Mesh(new THREE.LatheGeometry(outline, 160).rotateX(Math.PI / 2).scale(wide, wide, wide), new THREE.MeshStandardMaterial({ color: 0xd2d3d4, roughness: 0.95, side: THREE.BackSide }));
  paper.receiveShadow = true;
  return paper;
}

// The dim floor under a table, which the softboxes' light does not know about.
function dimness(long, wide) {
  const shade = new THREE.MeshBasicNodeMaterial({ color: 0x000000, transparent: true, depthWrite: false });
  const soft = (across, half) => smoothstep(half - 0.34, half + 0.42, across.sub(0.5).abs()).oneMinus();
  shade.opacityNode = soft(uv().x.mul(2.1).sub(0.55), 0.53).mul(soft(uv().y.mul(2.5).sub(0.75), 0.75)).mul(0.45);
  return new THREE.Mesh(new THREE.PlaneGeometry(long + 1.2, wide + 1), shade);
}

// Where a spot is on the board, in meters: along the grain, across it, and deep below its face.
export function oak([along, across, deep], [colors, roughness, fibre]) {
  const grain = vec2(along, across), once = grain.div(vec2(1.5, 0.84));
  const fine = texture(fibre, grain.mul(8)).r.sub(0.5), coarse = texture(fibre, grain.mul(vec2(2.3, 3.1)).add(0.4)).r.sub(0.5);
  const top = new THREE.MeshStandardNodeMaterial();
  top.colorNode = texture(colors, once).rgb.mul(fine.mul(0.6).add(coarse.mul(0.32)).add(1));
  top.roughnessNode = texture(roughness, once).r.sub(0.55).mul(0.5).sub(fine.mul(0.12)).add(0.47);
  // The edge shows the plies of birch plywood, cut along and across the grain by turns.
  const edge = new THREE.MeshStandardNodeMaterial({ roughness: 0.6 }), ply = floor(deep.div(0.0017)), inside = fract(deep.div(0.0017));
  const streaks = mx_noise_float(vec3(along.mul(30), deep.mul(2400), ply)).mul(0.12).add(1), glue = smoothstep(0.42, 0.5, inside.sub(0.5).abs()).mul(0.3).oneMinus();
  const plies = mix(vec3(0.62, 0.47, 0.32), vec3(0.45, 0.31, 0.19), mod(ply, 2)).mul(streaks).mul(glue).mul(hash(ply).mul(0.2).add(0.9));
  edge.colorNode = mix(plies, vec3(0.51, 0.37, 0.24), smoothstep(0.25, 0.6, fwidth(deep.div(0.0017)))); // too fine to see from afar
  return { top, edge };
}

function block(size, at, surface, radius = 0.003) {
  const made = new THREE.Mesh(new RoundedBoxGeometry(...size, 3, radius), surface);
  made.position.set(...at);
  made.castShadow = made.receiveShadow = true;
  return made;
}

function table({ at: [x, y, top], size }, floor, pictures, word) {
  const made = new THREE.Group(), [long, wide, thick] = size;
  const { top: face } = oak([uv().y.mul(wide), uv().x.mul(long), float(0)], pictures);
  const { edge } = oak([positionLocal.x.add(positionLocal.y), float(0), float(thick / 2).sub(positionLocal.z)], pictures);
  // The top face alone carries the grain, so its picture runs once over it.
  const board = new THREE.Mesh(new THREE.PlaneGeometry(long - 0.004, wide - 0.004), face);
  board.position.z = 0.0002;
  board.receiveShadow = true;
  made.add(board, block(size, [0, 0, -thick / 2], edge, 0.002));
  print(made, word, { at: [long / 2 - 0.18, 0.335, 0], out: [0, 0, 1], along: [0, 1, 0], wide: 0.26, ...BURNT });
  print(made, word, { at: [long / 2, 0.65, -thick / 2], out: [1, 0, 0], along: [0, 1, 0], wide: 0.088, ...BURNT });
  const steel = new THREE.MeshStandardMaterial({ color: 0x1d1e20, roughness: 0.46 }), leg = 0.036, down = floor - top, a = long / 2 - 0.05, b = wide / 2 - 0.05;
  for (const u of [a, -a]) {
    for (const v of [b, -b]) made.add(block([leg, leg, -down - thick], [u, v, (down - thick) / 2], steel));
    made.add(block([0.026, 2 * b, leg], [u, 0, -thick - leg / 2], steel));
  }
  for (const v of [b, -b]) made.add(block([2 * a, 0.026, leg], [0, v, -thick - leg / 2], steel));
  made.position.set(x, y, top);
  return made;
}

async function load(name, wrap, space = THREE.NoColorSpace) {
  const picture = await new THREE.TextureLoader().loadAsync(new URL(`oak/${name}.webp`, import.meta.url).href);
  return Object.assign(picture, { colorSpace: space, wrapS: wrap, wrapT: wrap, anisotropy: 16 });
}

// The light, and what every room in the studio has.
export class Studio {
  constructor(scene, renderer) {
    this.scene = scene;
    this.grade = useGrades(renderer);
    this.grade("large");
    scene.environment = new THREE.PMREMGenerator(renderer).fromScene(softboxes(), 0, 0.1, 100).texture;
    scene.environmentIntensity = 0.61;
    const sun = (this.sun = new THREE.DirectionalLight(0xfff3e4, 5.1));
    sun.castShadow = true;
    sun.shadow.bias = -0.00008;
    sun.shadow.normalBias = 0.0008;
    scene.add(sun, sun.target);
    const mirrored = THREE.MirroredRepeatWrapping;
    this.pictures = Promise.all([load("color", mirrored, THREE.SRGBColorSpace), load("roughness", mirrored), load("fibre", THREE.RepeatWrapping)]);
    this.word = wordmark();
  }

  // The sun lights what is within reach of a place. From: its azimuth and elevation in degrees.
  light(place, reach, from, sharp) {
    const { sun } = this, away = 2.5 * reach, depth = 4.4 * reach;
    sun.target.position.set(...place);
    sun.position.copy(sun.target.position).add(toward(...from, away));
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 0.1, far: depth });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.mapSize.set(sharp, sharp);
    sun.shadow.filterNode ??= softShadow((SOFT * depth) / (2 * reach));
  }

  // Replaces the furniture, around which the backdrop stands.
  furnish(place, wide, furniture) {
    if (this.furniture) this.scene.remove(this.furniture);
    const paper = backdrop(wide);
    paper.position.set(...place);
    this.furniture = new THREE.Group().add(paper, ...furniture);
    this.scene.add(this.furniture);
  }

  async dress(bodies) {
    sign(bodies, await this.word);
  }
}

export class Room extends Studio {
  async build({ tables, floor, desk: [x, y, z], reach }) {
    const pictures = await this.pictures, word = await this.word;
    this.light([x + 0.36, y, z], 1.2 * reach, [66, 50], 3072);
    this.furnish([x + 0.42, y, floor], 1, tables.flatMap((each) => {
      const { at, size: [long, wide] } = each, under = dimness(long, wide);
      under.position.set(at[0] - 0.12, at[1], floor + 0.002);
      return [table(each, floor, pictures, word), under];
    }));
  }
}
