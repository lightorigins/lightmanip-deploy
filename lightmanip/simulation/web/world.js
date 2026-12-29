// The robots and the loose objects in a room. Units are meters, Z is up, as in the simulation.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { part } from "./parts.js";

// Layers that the model's pictures do not have: the plans that are drawn on top, and what is there for people only.
export const PLANS = 1, EYES = 2;

// A shape of the robot's MuJoCo model, with the size as MuJoCo gives it.
const shapes = {
  box: ([x, y, z]) => new RoundedBoxGeometry(2 * x, 2 * y, 2 * z, 3, Math.min(0.003, x, y, z)),
  sphere: ([r]) => new THREE.SphereGeometry(r, 40, 24),
  capsule: ([r, half]) => new THREE.CapsuleGeometry(r, 2 * half, 12, 32).rotateX(Math.PI / 2),
  cylinder: ([r, half]) => new THREE.CylinderGeometry(r, r, 2 * half, 48).rotateX(Math.PI / 2),
};

function finish([r, g, b], metal, rough) {
  const color = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
  color.setRGB(...color.toArray().map((part) => Math.max(part, 0.014))); // no paint is blacker than that
  const coat = metal || rough > 0.7 ? 0 : 0.35;
  return new THREE.MeshPhysicalMaterial({ color, metalness: metal, roughness: rough, clearcoat: coat, clearcoatRoughness: 0.35 });
}

export class World {
  // Room has the light and the furniture: a class with a method build, which gets the scene's message. It can also
  // have dress, which gets the bodies by their names and can add something to them, and grade, see optics.js.
  constructor(renderer, Room) {
    this.scene = new THREE.Scene();
    this.room = new Room(this.scene, renderer);
    this.bodies = [];
  }

  async load(message) {
    this.head = 2 + 3 * message.arms.length; // values in a frame before the bodies' poses
    if (this.robot !== message.robot) {
      await this.fetch(message.meshes);
      await this.room.build(message);
      this.robot = message.robot;
    }
    for (const body of this.bodies) this.scene.remove(body);
    this.bodies = message.bodies.map((name) => {
      const body = new THREE.Group();
      if (message.looks[name]) body.add(part(message.looks[name]));
      this.scene.add(body);
      return body;
    });
    const finishes = {};
    for (const { body, kind, mesh, size, color, metal, rough, pos, quat } of message.shapes) {
      const surface = (finishes[[color, metal, rough]] ??= finish(color, metal, rough));
      const shape = new THREE.Mesh(kind === "mesh" ? this.meshes[mesh] : shapes[kind](size), surface);
      shape.position.set(...pos);
      shape.quaternion.set(quat[1], quat[2], quat[3], quat[0]);
      this.bodies[body].add(shape);
    }
    this.cameras = {};
    for (const [name, { body, pos, quat, fovy }] of Object.entries(message.cameras)) {
      const camera = new THREE.PerspectiveCamera(fovy, 4 / 3, 0.004, 20);
      camera.position.set(...pos);
      camera.quaternion.set(quat[1], quat[2], quat[3], quat[0]);
      this.bodies[body].add((this.cameras[name] = camera));
    }
    for (const body of this.bodies) body.traverse((child) => { child.castShadow = child.receiveShadow = true; });
    await this.room.dress?.(Object.fromEntries(message.bodies.map((name, i) => [name, this.bodies[i]])));
  }

  async fetch(contents) {
    const data = await (await fetch("meshes.bin")).arrayBuffer();
    this.meshes = {};
    for (const [name, { offset, vertices, indices }] of Object.entries(contents)) {
      const shared = new THREE.InterleavedBuffer(new Float32Array(data, offset, 6 * vertices), 6);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.InterleavedBufferAttribute(shared, 3, 0));
      geometry.setAttribute("normal", new THREE.InterleavedBufferAttribute(shared, 3, 3));
      geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(data, offset + 24 * vertices, indices), 1));
      this.meshes[name] = geometry;
    }
  }

  // Puts every body where a frame from the server says it is.
  apply(frame) {
    this.bodies.forEach((body, i) => {
      const k = this.head + 7 * i;
      body.position.set(frame[k], frame[k + 1], frame[k + 2]);
      body.quaternion.set(frame[k + 4], frame[k + 5], frame[k + 6], frame[k + 3]);
    });
  }
}
