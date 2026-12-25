// The relay's room in the studio: a bench of pale oak, folded into two steps.
import * as THREE from "three";
import { attribute, positionLocal } from "three/tsl";
import { print } from "./brand.js";
import { BURNT, oak, Studio } from "./room.js";

// The board of the bench, folded along its corners, with soft edges. It is an outline in Y and Z, drawn out along X.
function ribbon({ corners, edges, thick }) {
  const point = ([y, z]) => new THREE.Vector2(y, z), outer = corners.map(point);
  const sides = outer.slice(1).map((end, i) => end.clone().sub(outer[i]).normalize()), left = (d) => new THREE.Vector2(-d.y, d.x);
  const inner = outer.map((corner, i) => {
    const [a, b] = [sides[i - 1] ?? sides[i], sides[i] ?? sides[i - 1]], shift = left(a);
    if (a !== b) shift.add(left(b));
    return corner.clone().addScaledVector(shift, thick);
  });
  const shape = new THREE.Shape(), ring = [...outer, ...inner.toReversed()];
  ring.forEach((corner, i) => {
    const before = ring.at(i - 1), after = ring[(i + 1) % ring.length], short = Math.min(corner.distanceTo(before), corner.distanceTo(after));
    const radius = short < 1.5 * thick ? 0.003 : i < outer.length ? 0.022 : 0.012;
    const from = before.clone().sub(corner).setLength(radius).add(corner), to = after.clone().sub(corner).setLength(radius).add(corner);
    i ? shape.lineTo(from.x, from.y) : shape.moveTo(from.x, from.y);
    shape.quadraticCurveTo(corner.x, corner.y, to.x, to.y);
  });
  const soft = 0.003, options = { depth: edges[1] - edges[0] - 2 * soft, bevelThickness: soft, bevelSize: soft, bevelOffset: -soft, bevelSegments: 3, curveSegments: 12 };
  // The outline's X and Y become Y and Z, and what it is drawn along becomes X.
  const turn = new THREE.Matrix4().set(0, 0, 1, edges[0] + soft, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1);
  return new THREE.ExtrudeGeometry(shape, options).applyMatrix4(turn);
}

// Tells every spot of the board how far it is along the outline, across the board and deep below the upper side, so that
// the grain runs over the folds and the plies follow them.
function measure(board, { corners, edges }) {
  const points = corners.map(([y, z]) => new THREE.Vector2(y, z)), spots = board.attributes.position, places = [];
  for (let i = 0; i < spots.count; i++) {
    const spot = new THREE.Vector2(spots.getY(i), spots.getZ(i)), best = { deep: Infinity };
    points.slice(1).reduce((before, end, k) => {
      const side = end.clone().sub(points[k]), long = side.length(), run = THREE.MathUtils.clamp(spot.clone().sub(points[k]).dot(side) / long, 0, long);
      const deep = spot.distanceTo(side.setLength(run).add(points[k]));
      if (deep < best.deep) Object.assign(best, { deep, along: before + run });
      return before + long;
    }, 0);
    places.push(best.along, spots.getX(i) - edges[0], best.deep);
  }
  return board.setAttribute("place", new THREE.Float32BufferAttribute(places, 3));
}

export class Gallery extends Studio {
  async build({ bench }) {
    const pictures = await this.pictures, word = await this.word, { x: along, y: across, z: deep } = attribute("place", "vec3");
    const { top, edge } = oak([along, across, deep], pictures), board = new THREE.Mesh(measure(ribbon(bench), bench), [edge, top]);
    // The apron hangs under the front edge of the high step, a little behind it.
    const [, near] = bench.edges, [, [right, high], [left]] = bench.corners, tall = bench.apron, wide = right - left - 2 * bench.thick, back = 0.002;
    const face = oak([positionLocal.y, positionLocal.z, positionLocal.x], pictures).top;
    const front = new THREE.Group(), apron = new THREE.Mesh(new THREE.BoxGeometry(bench.thick, wide, tall), face);
    apron.position.set(near - back - bench.thick / 2, (left + right) / 2, high - bench.thick - tall / 2);
    front.add(apron);
    for (const each of [board, apron]) each.castShadow = each.receiveShadow = true;
    print(front, word, { ...BURNT, at: [near - back, (left + right) / 2, apron.position.z], out: [1, 0, 0], along: [0, 1, 0], wide: 0.36 });
    this.light([0.3, 0.1, 0.4], 2.2, [28, 56], 4096);
    this.furnish([0.3, 0.1, 0], 1.25, [board, front]);
  }
}
