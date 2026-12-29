// Draws the world: the large view, and small pictures from other cameras.
import * as THREE from "three";
import { mrt, normalView, output, pass, vec4 } from "three/tsl";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { ao } from "three/addons/tsl/display/GTAONode.js";
import { EYES, PLANS, World } from "./world.js";

const FIELD = 34; // degrees from the lower to the upper edge of the large view

export class View {
  // WebGPU where the browser has it, otherwise WebGL 2. Add ?webgl to the address to try the second one.
  static async open(canvas, cover, Room) {
    const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, forceWebGL: new URLSearchParams(location.search).has("webgl") });
    try {
      await renderer.init();
    } catch (problem) {
      cover.textContent = "This page needs WebGPU or WebGL 2. Use a current browser, and turn on its hardware acceleration.";
      throw problem;
    }
    return new View(renderer, Room);
  }

  constructor(renderer, Room) {
    this.renderer = renderer;
    renderer.shadowMap.enabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.95;
    this.world = new World(renderer, Room);
    const eye = (this.eye = new THREE.PerspectiveCamera(FIELD, 1, 0.02, 30));
    eye.up.set(0, 0, 1);
    for (const layer of [PLANS, EYES]) eye.layers.enable(layer);
    this.wide = 0; // a picture that is narrower than this, as width by height, shows as much from left to right
    this.controls = new OrbitControls(eye, renderer.domElement);
    Object.assign(this.controls, { enableDamping: true, minDistance: 0.3, maxDistance: 7, maxPolarAngle: 1.5 });
    // The large view has ambient occlusion, which darkens the places where things touch.
    const picture = pass(this.world.scene, eye);
    picture.setMRT(mrt({ output, normal: normalView }));
    const shade = ao(picture.getTextureNode("depth"), picture.getTextureNode("normal"), eye);
    shade.radius.value = 0.06;
    shade.resolutionScale = 0.5;
    this.pipeline = new THREE.RenderPipeline(renderer);
    const occlusion = shade.getTextureNode().r.mul(0.75).add(0.25);
    this.pipeline.outputNode = vec4(picture.getTextureNode("output").rgb.mul(occlusion), 1);
  }

  look(from, at) {
    this.eye.position.set(...from);
    this.controls.target.set(...at);
  }

  // Follows the size of the page. The canvas is never smaller than the small pictures that are drawn into it.
  fit(least) {
    const { renderer, eye } = this, { clientWidth: width, clientHeight: height } = renderer.domElement.parentElement;
    if (!width || !height) return;
    const ratio = Math.max(Math.min(devicePixelRatio, 2), (least[0] + 1) / width, (least[1] + 1) / height);
    const size = renderer.getSize(new THREE.Vector2());
    if (size.x === width && size.y === height && renderer.getPixelRatio() === ratio) return;
    renderer.setPixelRatio(ratio);
    renderer.setSize(width, height, false);
    eye.aspect = width / height;
    eye.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(Math.tan(THREE.MathUtils.degToRad(FIELD / 2)) * Math.max(1, this.wide / eye.aspect)));
    eye.updateProjectionMatrix();
  }

  render() {
    this.pipeline.render();
  }

  // What another camera sees. It is drawn into a corner of the large canvas and copied from there, before anybody can see
  // it: with WebGL a renderer has only one canvas. After that the large view has to be drawn again.
  draw(name, canvas, withPlans) {
    const { renderer, world } = this, camera = world.cameras[name], ratio = renderer.getPixelRatio(), { width, height } = canvas;
    camera.layers[withPlans ? "enable" : "disable"](PLANS);
    renderer.setViewport(0, 0, (width + 0.01) / ratio, (height + 0.01) / ratio); // it is rounded down
    world.room.grade?.("small");
    renderer.render(world.scene, camera);
    world.room.grade?.("large");
    renderer.setViewport(0, 0, ...renderer.getSize(new THREE.Vector2()));
    canvas.getContext("2d").drawImage(renderer.domElement, 0, 0, width, height, 0, 0, width, height);
  }
}
