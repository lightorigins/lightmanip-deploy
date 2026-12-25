// The model's plans, drawn over the scene: the path of each hand's TCP, and the way that it came.
import * as THREE from "three";
import { PLANS } from "./world.js";

export const COLORS = [0x1f78ff, 0xff7a1a]; // of the first arm, which is the left one if there are two, and the second
const UP = new THREE.Vector3(0, 1, 0);
const TRAIL = 90, STRIDE = 3; // dots, and frames from one to the next: 4.5 seconds

const surface = (color, opacity = 1) =>
  new THREE.MeshBasicMaterial({ color, opacity, transparent: true, depthTest: false, depthWrite: false, toneMapped: false, fog: false });

function many(geometry, color, count, opacity) {
  const made = new THREE.InstancedMesh(geometry, surface(color, opacity), count);
  made.count = 0;
  made.frustumCulled = false;
  made.setColorAt(0, new THREE.Color(1, 1, 1));
  return made;
}

class Hand {
  constructor(color) {
    this.color = new THREE.Color(color);
    this.group = new THREE.Group();
    this.trail = many(new THREE.SphereGeometry(0.0021, 8, 6), 0xffffff, TRAIL, 0.75);
    this.path = many(new THREE.CylinderGeometry(1, 1, 1, 10), 0xffffff, 32, 0.95);
    this.dots = many(new THREE.SphereGeometry(1, 14, 10), 0xffffff, 32, 1);
    [this.trail, this.path, this.dots].forEach((item, i) => {
      item.renderOrder = 10 + i;
      item.layers.set(PLANS);
      this.group.add(item);
    });
    this.places = [];
  }

  plan(places) {
    const points = places.map((place) => new THREE.Vector3(...place)), matrix = new THREE.Matrix4(), quat = new THREE.Quaternion();
    this.path.count = this.dots.count = 0;
    points.forEach((point, i) => {
      const fade = i / (points.length - 1);
      const tone = this.color.clone().lerp(new THREE.Color(0xffffff), 0.45 * (1 - fade));
      const size = 0.003 + 0.0018 * fade;
      matrix.makeScale(size, size, size).setPosition(point);
      this.dots.setMatrixAt(i, matrix);
      this.dots.setColorAt(i, tone);
      this.dots.count++;
      if (!i) return;
      const step = point.clone().sub(points[i - 1]), length = step.length();
      if (length < 1e-5) return;
      quat.setFromUnitVectors(UP, step.divideScalar(length));
      matrix.compose(point.clone().add(points[i - 1]).multiplyScalar(0.5), quat, new THREE.Vector3(0.0022, length, 0.0022));
      this.path.setMatrixAt(this.path.count, matrix);
      this.path.setColorAt(this.path.count++, tone);
    });
    this.changed(this.path);
    this.changed(this.dots);
  }

  moved(x, y, z) {
    this.places.push(new THREE.Vector3(x, y, z));
    if (this.places.length > TRAIL) this.places.shift();
    const matrix = new THREE.Matrix4(), tone = this.color.clone().lerp(new THREE.Color(0xffffff), 0.7);
    this.places.forEach((place, i) => {
      const size = 0.35 + (0.65 * i) / TRAIL;
      this.trail.setMatrixAt(i, matrix.makeScale(size, size, size).setPosition(place));
      this.trail.setColorAt(i, tone);
    });
    this.trail.count = this.places.length;
    this.changed(this.trail);
  }

  changed(item) {
    item.instanceMatrix.needsUpdate = item.instanceColor.needsUpdate = true;
  }

  clear() {
    this.path.count = this.dots.count = 0;
  }
}

export class Plans {
  constructor(scene, colors) {
    this.hands = colors.map((color) => new Hand(color));
    this.hands.forEach((hand) => scene.add(hand.group));
    this.frames = 0;
    this.count = 0; // of the robot's arms
  }

  // Where the model wants a hand to go. Without points nothing is drawn.
  show(points, hand) {
    if (points.length) this.hands[hand].plan(points);
    else this.hands[hand].clear();
  }

  follow(frame) {
    if (this.frames++ % STRIDE) return;
    for (let i = 0; i < this.count; i++) this.hands[i].moved(...frame.subarray(2 + 3 * i, 5 + 3 * i));
  }

  clear(trails = false) {
    for (const hand of this.hands) {
      hand.clear();
      if (trails) { hand.places = []; hand.trail.count = 0; }
    }
  }
}
