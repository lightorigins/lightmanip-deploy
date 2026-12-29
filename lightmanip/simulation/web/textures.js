// Surfaces drawn from noise when the page loads, so there are no picture files to ship.
import * as THREE from "three";

function noise(seed) {
  const values = new Float32Array(65536);
  let state = seed;
  for (let i = 0; i < values.length; i++) {
    state = (state * 1664525 + 1013904223) >>> 0;
    values[i] = state / 2 ** 32;
  }
  const at = (x, y) => values[((x & 255) + (y & 255) * 256) & 65535];
  return (x, y) => {
    const i = Math.floor(x), j = Math.floor(y);
    const u = (x - i) ** 2 * (3 - 2 * (x - i)), v = (y - j) ** 2 * (3 - 2 * (y - j));
    return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v;
  };
}

function paint(width, height, color, { srgb = true, repeat = null } = {}) {
  const canvas = new OffscreenCanvas(width, height), context = canvas.getContext("2d");
  const image = context.createImageData(width, height);
  for (let y = 0, k = 0; y < height; y++) {
    for (let x = 0; x < width; x++, k += 4) {
      const [r, g, b] = color(x / width, y / height);
      image.data[k] = 255 * r; image.data[k + 1] = 255 * g; image.data[k + 2] = 255 * b; image.data[k + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  texture.anisotropy = 8;
  if (repeat) {
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(...repeat);
  }
  return texture;
}

// The fine lines of brushed metal, for the roughness.
export function brushed() {
  const n = noise(5);
  return paint(512, 512, (u, v) => {
    const r = 0.62 + 0.38 * (0.6 * n(u * 256, v * 4) + 0.4 * n(u * 128, v * 9));
    return [r, r, r];
  }, { srgb: false, repeat: [2, 2] });
}
