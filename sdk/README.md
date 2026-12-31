# lightorigins

Python client for [Light Origins](https://www.lightorigins.com/). This release supports LightManip-0.
Python 3.10 or later. The client uses the standard library only.

## Install

```bash
python -m pip install lightorigins
# or
uv add lightorigins
```

## Request a chunk from recorded data

Set LIGHT_API_KEY in your environment. Use the endpoint for the region that issued the key.
LIGHT_API_BASE defaults to https://api.lightorigins.cn. For international accounts set it to https://api.lightorigins.com.

The following example makes a live API request using local files and sends no commands to hardware.
Use synchronized JPEG or PNG images and a JSON array of 20 measured values for a dual-arm setup.

```python
import json
from pathlib import Path

from lightorigins import Client

client = Client()
with client.manipulation(views=["top", "left", "right"], arm_order=["left", "right"]) as session:
    images = [Path(f"{view}.jpg").read_bytes() for view in session.config["views"]]
    state = json.loads(Path("state.json").read_text())
    reply = session.step("Put the cup on the plate.", images, state)
    print(reply["stop"], reply["moving"], len(reply["relative_actions"]))
```

Send one step at a time. Follow the returned view order. A timeout can leave the step outcome unknown.
Do not resend it blindly. The response contains relative poses and absolute gripper targets.
See the [API guide](https://platform-docs.lightorigins.com/en/models/manipulation/) for the state format,
timing and stop semantics. See [LightManip-Deploy](https://github.com/lightorigins/lightmanip-deploy)
for simulation, action placement and hardware examples.
