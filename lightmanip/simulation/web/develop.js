// Worker: turns the model's pictures into JPEG files. On the page itself the browser would wait for idle time.
onmessage = async ({ data: { id, pictures } }) => {
  const files = await Promise.all(pictures.map(async (picture) => {
    const canvas = new OffscreenCanvas(picture.width, picture.height);
    canvas.getContext("2d").drawImage(picture, 0, 0);
    picture.close();
    return (await canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 })).arrayBuffer();
  }));
  const head = new Uint32Array([id, ...files.map((file) => file.byteLength)]);
  const answer = new Uint8Array(files.reduce((size, file) => size + file.byteLength, head.byteLength));
  answer.set(new Uint8Array(head.buffer));
  files.reduce((at, file) => (answer.set(new Uint8Array(file), at), at + file.byteLength), head.byteLength);
  postMessage(answer.buffer, [answer.buffer]);
};
