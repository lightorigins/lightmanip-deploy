// Films what the page shows, and hands it over piece by piece while the run goes on.
const KINDS = [["mp4", "video/mp4;codecs=avc1.640028"], ["mp4", "video/mp4"], ["webm", "video/webm;codecs=vp9"], ["webm", "video/webm"]];
const HEIGHT = 720, RATE = 30;

export class Tape {
  // canvases gives what to film: the first one is the whole picture, the others lie on it.
  constructor(canvases, { piece, end }) {
    const [kind, mimeType] = KINDS.find(([, type]) => window.MediaRecorder?.isTypeSupported(type)) ?? [null];
    Object.assign(this, { canvases, kind, last: 0 });
    if (!kind) return;
    const { width, height } = canvases()[0].getBoundingClientRect();
    this.canvas = Object.assign(document.createElement("canvas"), { width: 2 * Math.round((HEIGHT * width) / height / 2), height: HEIGHT });
    this.pen = this.canvas.getContext("2d");
    this.recorder = new MediaRecorder(this.canvas.captureStream(RATE), { mimeType, videoBitsPerSecond: 8e6 });
    this.recorder.ondataavailable = ({ data }) => piece(data);
    this.recorder.onstop = end;
  }

  // Right after the page has been drawn: later its canvas may be empty.
  frame(now = performance.now()) {
    if (!this.kind || now - this.last < 900 / RATE) return;
    this.last = now;
    const [whole, ...others] = this.canvases(), all = whole.getBoundingClientRect(), scale = this.canvas.width / all.width;
    this.pen.drawImage(whole, 0, 0, this.canvas.width, all.height * scale);
    for (const canvas of others) {
      const { left, top, width, height } = canvas.getBoundingClientRect();
      this.pen.drawImage(canvas, (left - all.left) * scale, (top - all.top) * scale, width * scale, height * scale);
    }
    if (this.recorder.state === "inactive" && !this.ended) this.recorder.start(1000); // a piece in each second
  }

  stop() {
    this.ended = true;
    if (this.recorder?.state === "recording") this.recorder.stop();
  }
}
