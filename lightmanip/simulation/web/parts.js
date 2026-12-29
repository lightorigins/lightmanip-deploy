// What the loose objects look like. Their sizes come from tasks.py, where their collision shapes are.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { brushed } from "./textures.js";

const scratches = brushed();
// Paint and plastic are matt, so that things keep their color under the studio's sun.
const material = {
  steel: (color) => new THREE.MeshPhysicalMaterial({ color, metalness: 1, roughness: 0.38, roughnessMap: scratches }),
  plastic: (color) => new THREE.MeshPhysicalMaterial({ color, roughness: 0.6, specularIntensity: 0.5 }),
  painted: (color) => new THREE.MeshPhysicalMaterial({ color, roughness: 0.52, specularIntensity: 0.55 }),
  dark: () => new THREE.MeshStandardMaterial({ color: 0x0b0c0d, roughness: 0.7 }),
};

function mesh(geometry, surface, place = {}) {
  const made = new THREE.Mesh(geometry, surface);
  made.position.set(...(place.at ?? [0, 0, 0]));
  made.rotation.set(...(place.turn ?? [0, 0, 0]));
  return made;
}

function polygon(count, radius, from = 0) {
  return Array.from({ length: count }, (_, i) => {
    const angle = from + (2 * Math.PI * i) / count;
    return new THREE.Vector2(radius * Math.cos(angle), radius * Math.sin(angle));
  });
}

function circle(radius, x = 0, y = 0) {
  return new THREE.Path().absarc(x, y, radius, 0, 2 * Math.PI, true);
}

// A plate of the given height with its middle at Z = 0 and a small chamfer. The outline stays the outermost size.
function plate(outline, holes, height, chamfer = 0.0006) {
  const shape = new THREE.Shape(outline);
  shape.holes = holes;
  const options = { depth: height - 2 * chamfer, bevelThickness: chamfer, bevelSize: chamfer, bevelOffset: -chamfer, bevelSegments: 2, curveSegments: 40 };
  return new THREE.ExtrudeGeometry(shape, options).translate(0, 0, chamfer - height / 2);
}

const lathe = (points, segments = 64) =>
  new THREE.LatheGeometry(points.map(([r, z]) => new THREE.Vector2(r, z)), segments).rotateX(Math.PI / 2);

// Rings of a thread between two heights. Side is 1 for a shaft and -1 for a hole.
function thread(radius, from, to, side = 1, pitch = 0.0022, depth = 0.0011) {
  const points = [], turns = Math.floor((to - from) / pitch);
  for (let i = 0; i < turns; i++) {
    points.push([radius - side * depth, from + i * pitch], [radius, from + (i + 0.5) * pitch]);
  }
  points.push([radius - side * depth, to]);
  return points;
}

const build = {
  block(half, color) {
    return [mesh(new RoundedBoxGeometry(...half.map((side) => 2 * side), 4, 0.0018), material.painted(color))];
  },
  bar(half, color) {
    const matte = new THREE.MeshPhysicalMaterial({ color: color.clone().offsetHSL(0.011, 0, 0), roughness: 0.62, specularIntensity: 0.4 }); // the tone curve makes orange redder
    return [mesh(new RoundedBoxGeometry(...half.map((side) => 2 * side), 4, 0.003), matte)];
  },
  nut([flat, half], color) {
    const steel = material.steel(color), hole = flat * 0.58;
    const tube = lathe(thread(hole + 0.0006, -half, half, -1));
    steel.side = THREE.DoubleSide;
    return [
      mesh(plate(polygon(6, flat / Math.cos(Math.PI / 6), Math.PI / 6), [circle(hole)], 2 * half, 0.0011), steel),
      mesh(tube, steel),
    ];
  },
  gear([radius, half], color) {
    const teeth = 18, root = radius * 0.84, outline = [];
    for (let i = 0; i < teeth; i++) {
      for (const [at, r] of [[-0.27, root], [-0.14, radius], [0.14, radius], [0.27, root]]) {
        const angle = (2 * Math.PI * (i + at)) / teeth;
        outline.push(new THREE.Vector2(r * Math.cos(angle), r * Math.sin(angle)));
      }
    }
    const plastic = material.plastic(color), windows = Array.from({ length: 5 }, (_, i) => {
      const angle = (2 * Math.PI * i) / 5;
      return circle(radius * 0.13, radius * 0.56 * Math.cos(angle), radius * 0.56 * Math.sin(angle));
    });
    return [
      mesh(plate(outline, [circle(radius * 0.2), ...windows], 2 * half * 0.8), plastic),
      mesh(plate(polygon(48, radius * 0.36), [circle(radius * 0.2)], 2 * half), plastic),
    ];
  },
  bearing([radius, half], color) {
    const steel = material.steel(0xc9ccd0), seal = material.plastic(color);
    const ring = (inner, outer, h) => plate(polygon(96, outer), [circle(inner)], 2 * h);
    return [
      mesh(ring(radius * 0.8, radius, half), steel),
      mesh(ring(radius * 0.4, radius * 0.56, half), steel),
      mesh(ring(radius * 0.55, radius * 0.81, half * 0.86), seal),
    ];
  },
  bolt([flat, headHalf, radius, length], color) {
    const steel = material.steel(color), alongX = [0, Math.PI / 2, 0];
    const head = plate(polygon(6, flat / Math.cos(Math.PI / 6), 0), [], 2 * headHalf, 0.0011);
    const smooth = [[0, -length], [radius, -length], [radius, -length * 0.3]];
    const tip = [[radius - 0.0014, length - 0.0002], [0, length]];
    const shaft = lathe([...smooth, ...thread(radius, -length * 0.3, length - 0.001), ...tip]);
    return [mesh(head, steel, { at: [-length, 0, 0], turn: alongX }), mesh(shaft, steel, { at: [headHalf, 0, 0], turn: alongX })];
  },
  bracket([x, y, thick, tall], color) {
    const coat = material.painted(color);
    const corner = 0.003, outline = (a, b) => [
      [-a, -b], [a - corner, -b], [a, corner - b], [a, b - corner], [a - corner, b], [-a, b],
    ].map(([u, v]) => new THREE.Vector2(u, v));
    const foot = plate(outline(x, y), [circle(0.0042, x * 0.45, 0)], 2 * thick);
    const wall = plate(outline(tall, y), [circle(0.0055, tall * 0.35, 0)], 2 * thick);
    return [mesh(foot, coat), mesh(wall, coat, { at: [thick - x, 0, tall - thick], turn: [0, -Math.PI / 2, 0] })];
  },
  housing([x, y, z], color) {
    const coat = material.painted(color), steel = material.steel(0xb9bdc2), made = [];
    made.push(mesh(new RoundedBoxGeometry(2 * x, 2 * y, 2 * z, 4, 0.0022), coat));
    for (const side of [-1, 1]) {
      made.push(mesh(plate(polygon(64, y * 0.62), [circle(y * 0.42)], 0.0012, 0.0003), steel, { at: [0, 0, side * z] }));
      made.push(mesh(new THREE.CircleGeometry(y * 0.42, 48), material.dark(), { at: [0, 0, side * (z + 0.0002)], turn: [side > 0 ? 0 : Math.PI, 0, 0] }));
    }
    for (const [a, b] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      made.push(mesh(new THREE.CylinderGeometry(0.0022, 0.0022, 0.0012, 24), steel, { at: [a * x * 0.78, b * y * 0.7, z], turn: [Math.PI / 2, 0, 0] }));
    }
    return made;
  },
  box([x, y, z, wall], color) {
    const plastic = material.plastic(color);
    const rounded = (a, b, r, Kind) => {
      const path = new Kind();
      path.moveTo(-a + r, -b).lineTo(a - r, -b).absarc(a - r, -b + r, r, -Math.PI / 2, 0, false);
      path.lineTo(a, b - r).absarc(a - r, b - r, r, 0, Math.PI / 2, false);
      path.lineTo(-a + r, b).absarc(-a + r, b - r, r, Math.PI / 2, Math.PI, false);
      path.lineTo(-a, -b + r).absarc(-a + r, -b + r, r, Math.PI, 1.5 * Math.PI, false);
      return path;
    };
    const slab = (grow, inner, height, at) => {
      const shape = rounded(x + grow, y + grow, 0.006, THREE.Shape);
      if (inner) shape.holes = [rounded(x - 2 * wall, y - 2 * wall, 0.004, THREE.Path)];
      const chamfer = 0.0007, options = { depth: height - 2 * chamfer, bevelThickness: chamfer, bevelSize: chamfer, bevelOffset: -chamfer, bevelSegments: 2, curveSegments: 10 };
      return mesh(new THREE.ExtrudeGeometry(shape, options).translate(0, 0, chamfer), plastic, { at: [0, 0, at] });
    };
    return [slab(0, false, 2 * wall, -wall), slab(0, true, 2 * z, 0), slab(0.0015, true, 0.007, 2 * z - 0.0065)];
  },
};

export function part({ kind, size, color }) {
  const group = new THREE.Group(), tint = new THREE.Color().setRGB(color[0], color[1], color[2], THREE.SRGBColorSpace);
  group.add(...build[kind](size, tint));
  return group;
}
