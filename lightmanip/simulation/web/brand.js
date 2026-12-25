// Prints the company's name on the robots and on the tables.
import * as THREE from "three";
import { EYES } from "./world.js";

// Where the robots carry it, in the frames of their bodies, and how wide it is there in meters.
const INK = 0x1b1a18;
const ARM = { at: [0.028, -0.031, 0.142], out: [1, 0, 0], along: [0, 0, 1], wide: 0.125, color: INK };
const PLACES = {
  payload: { at: [0, -0.065, 0.018], out: [0, -1, 0], along: [1, 0, 0], wide: 0.2, color: 0xffffff },
  torso_link: { at: [0.078, 0, 0.135], out: [1, 0, 0], along: [0, 1, 0], wide: 0.13, color: INK },
  left_link2: ARM,
  right_link2: ARM,
};

export async function wordmark() {
  const picture = new Image();
  picture.src = new URL("light.svg", import.meta.url);
  await picture.decode();
  const canvas = Object.assign(document.createElement("canvas"), { width: 2048, height: Math.round((2048 * picture.height) / picture.width) });
  canvas.getContext("2d").drawImage(picture, 0, 0, canvas.width, canvas.height);
  return Object.assign(new THREE.CanvasTexture(canvas), { colorSpace: THREE.SRGBColorSpace, anisotropy: 16 });
}

// Lays a word on a surface, so that it follows its curves. All in the frame of the body, which has to be at the origin:
// at is a point on the surface or close to it, out is where the surface faces, along is the direction of reading.
export function print(body, word, { at, out, along, wide, color, roughness = 0.45, opacity = 1 }) {
  const tall = (wide * word.image.height) / word.image.width, sheet = new THREE.PlaneGeometry(wide, tall, 24, 6);
  const z = new THREE.Vector3(...out).normalize(), x = new THREE.Vector3(...along).projectOnPlane(z).normalize();
  sheet.applyMatrix4(new THREE.Matrix4().makeBasis(x, z.clone().cross(x), z).setPosition(...at));
  body.updateMatrixWorld(true);
  const ray = new THREE.Raycaster(), spots = sheet.attributes.position, spot = new THREE.Vector3();
  for (let i = 0; i < spots.count; i++) {
    ray.set(spot.fromBufferAttribute(spots, i).addScaledVector(z, 0.05), z.clone().negate());
    const [hit] = ray.intersectObjects(body.children, false);
    if (hit?.distance < 0.1) spots.setXYZ(i, ...hit.point.addScaledVector(z, 0.0006));
  }
  sheet.computeVertexNormals();
  const ink = new THREE.MeshPhysicalMaterial({ map: word, color, roughness, opacity, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  const made = new THREE.Mesh(sheet, ink);
  made.receiveShadow = true;
  made.layers.set(EYES);
  body.add(made);
}

// Prints it on every robot. A body in the relay has the robot's name in front, such as g1/torso_link.
export function sign(bodies, word) {
  for (const [name, body] of Object.entries(bodies)) {
    const place = PLACES[name.split("/").at(-1)];
    if (place) print(body, word, place);
  }
}
