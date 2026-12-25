// What every page needs: the connection to the server, the way to the other pages, and the form for the API key.
const get = (id) => document.getElementById(id);

export class Link {
  // hear gets the server's messages, see its binary ones, and lost is called when the server is gone.
  constructor({ hear, see, lost }) {
    const socket = (this.socket = new WebSocket(new URL(`socket${location.search}`, location.href.replace("http", "ws"))));
    socket.binaryType = "arraybuffer";
    socket.onmessage = async ({ data }) => {
      if (typeof data !== "string") return see(new Float32Array(data));
      const message = JSON.parse(data);
      if (message.type === "key") return showKey(message);
      await hear(message);
    };
    socket.onclose = () => {
      if (this.over) return; // the server has said goodbye
      lost("The server is gone. Trying again…");
      const again = () => fetch(location.href).then(() => location.reload(), () => setTimeout(again, 2000)); // it may have a newer page
      setTimeout(again, 1000);
    };
    get("access").onsubmit = (event) => {
      event.preventDefault();
      get("save").disabled = true;
      Object.assign(get("keynote"), { textContent: "Asking the API…", className: "" });
      this.order({ do: "key", key: get("key").value });
    };
  }

  order(what) {
    this.socket.send(JSON.stringify(what));
  }
}

// The buttons that lead to the relay and to each robot on its own.
export function showPlaces({ robot, robots }) {
  const places = [["relay", "All three", "Two arms, a humanoid and a dog pass a bar on", "/"]];
  for (const [name, title] of Object.entries(robots)) places.push([name, name.toUpperCase(), title, `/studio/?robot=${name}`]);
  get("places").replaceChildren(...places.map(([name, textContent, title, href]) => {
    const link = Object.assign(document.createElement("a"), { textContent, title, href });
    if (name === robot) link.setAttribute("aria-current", "page");
    return link;
  }));
}

export function showKey({ set, problem, api }, tried = true) {
  get("save").disabled = false;
  get("key").placeholder = set ? "Enter another key to change it" : "Enter your key";
  const note = get("keynote");
  note.className = problem ? "bad" : set ? "good" : "";
  if (problem) return void (note.textContent = problem);
  if (tried) get("key").value = "";
  if (set) return void (note.textContent = "The key is set. Only this server has it, until it stops.");
  const href = `https://platform-docs.lightorigins.${api?.endsWith(".com") ? "com" : "cn"}/en/quickstart/api-key/`; // from the same place as the API
  const link = Object.assign(document.createElement("a"), { textContent: "Create one", target: "_blank", rel: "noopener", href });
  note.replaceChildren(`You need a key for ${api ?? "the API"}. `, link);
}
