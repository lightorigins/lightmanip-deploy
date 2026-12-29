// How the studio is photographed: the curve from light to color, and shadows that are sharp where things touch.
import * as THREE from "three";
import {
  Fn, If, Loop, clamp, dFdx, dFdy, dot, float, interleavedGradientNoise, ivec2, log2, mat3, max, min, mix, pow, screenCoordinate, select, step,
  textureLoad, uniform, vec2, vec3, vogelDiskSample,
} from "three/tsl";

// One grade for the large view and one for the small pictures from the robots' cameras.
const GRADES = { large: { exposure: 1.31, power: 1.24, colorful: 1.24 }, small: { exposure: 1.375, power: 1.3, colorful: 1.42 } };
const power = uniform(1), colorful = uniform(1);

// AgX as in three.js, with more contrast and color where AgX has its place for them: after the curve.
const agx = Fn(([light, exposure]) => {
  const inset = mat3(vec3(0.856627153315983, 0.137318972929847, 0.11189821299995), vec3(0.0951212405381588, 0.761241990602591, 0.0767994186031903), vec3(0.0482516061458583, 0.101439036467562, 0.811302368396859));
  const outset = mat3(vec3(1.1271005818144368, -0.1413297634984383, -0.14132976349843826), vec3(-0.11060664309660323, 1.157823702216272, -0.11060664309660294), vec3(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
  const wide = mat3(vec3(0.6274, 0.0691, 0.0164), vec3(0.3293, 0.9195, 0.088), vec3(0.0433, 0.0113, 0.8956));
  const back = mat3(vec3(1.6605, -0.1246, -0.0182), vec3(-0.5876, 1.1329, -0.1006), vec3(-0.0728, -0.0083, 1.1187));
  const x = clamp(log2(max(inset.mul(wide.mul(light.mul(exposure))), 1e-10)).add(12.47393).div(16.5), 0, 1).toVar();
  const curve = [15.5, -40.14, 31.96, -6.868, 0.4298, 0.1191, -0.00232].reduce((sum, factor) => (sum === null ? vec3(factor) : sum.mul(x).add(factor)), null);
  const strong = pow(max(curve, 0), vec3(power)).toVar();
  const tinted = mix(vec3(dot(strong, vec3(0.2126, 0.7152, 0.0722))), strong, colorful);
  return clamp(back.mul(pow(max(outset.mul(tinted), 0), vec3(2.2))), 0, 1);
});

export function useGrades(renderer) {
  renderer.library.addToneMapping(agx, THREE.CustomToneMapping);
  renderer.toneMapping = THREE.CustomToneMapping;
  return (name) => {
    renderer.toneMappingExposure = GRADES[name].exposure;
    power.value = GRADES[name].power;
    colorful.value = GRADES[name].colorful;
  };
}

// The farther a thing is from what it shades, the softer its shadow. spread: how much wider a shadow gets on its way,
// from the front to the back of the shadow's camera and as a part of the picture's width.
export const softShadow = (spread) => Fn(({ depthTexture, shadowCoord, shadow }) => {
  // The depths themselves are needed, not only whether they are larger. WebGL gives them only without a filter.
  Object.assign(depthTexture, { compareFunction: null, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const texel = 1 / shadow.mapSize.width, reach = Math.max(spread * 0.14, 2 * texel), at = shadowCoord.toVar();
  const depth = (offset) => textureLoad(depthTexture, ivec2(at.xy.add(offset).clamp(0, 0.9999).div(texel))).r;
  // The slope of what receives the shadow, or a wide shadow would darken the surface itself.
  const dx = dFdx(at).toVar(), dy = dFdy(at).toVar(), area = dx.x.mul(dy.y).sub(dx.y.mul(dy.x)).toVar();
  const slope = select(area.abs().greaterThan(1e-14), vec2(dy.y.mul(dx.z).sub(dx.y.mul(dy.z)), dx.x.mul(dy.z).sub(dy.x.mul(dx.z))).div(area), vec2(0)).clamp(-1.5, 1.5).toVar();
  const surface = (offset) => at.z.add(min(dot(slope, offset), 0));
  const turn = interleavedGradientNoise(screenCoordinate.xy).mul(2 * Math.PI).toVar();
  const near = float(0).toVar(), hits = float(0).toVar(), lit = float(1).toVar();
  // What is in the light's way? It mostly looks close by, so that small things on the table are not missed.
  Loop(16, ({ i }) => {
    const away = float(i).add(0.5).div(16), offset = vogelDiskSample(i, 16, turn).mul(away.sqrt()).mul(reach).toVar(), found = depth(offset).toVar();
    If(found.lessThan(surface(offset).sub(0.00003)), () => { near.addAssign(found); hits.addAssign(1); });
  });
  If(hits.greaterThan(0.5), () => {
    const blur = clamp(at.z.sub(near.div(hits)).mul(spread), 1.2 * texel, reach).toVar();
    lit.assign(0);
    Loop(24, ({ i }) => {
      const offset = vogelDiskSample(i, 24, turn.add(1)).mul(blur).toVar();
      lit.addAssign(step(surface(offset), depth(offset)).div(24));
    });
  });
  return lit;
});
