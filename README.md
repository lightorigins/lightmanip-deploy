<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/light_white.png">
  <img src="docs/assets/light_black.png" width="200" alt="LIGHT" />
</picture>

# LightManip-Deploy

**One API. All Robots. Zero Shot.**

[Quick start](#quick-start) &nbsp;·&nbsp;
[How it fits together](#how-it-fits-together) &nbsp;·&nbsp;
[Your robot](#integrate-your-robot) &nbsp;·&nbsp;
[Best practices](#best-practices) &nbsp;·&nbsp;
[Tech blog](https://www.lightorigins.com/en/blog/lightmanip-0) &nbsp;·&nbsp;
[API docs](https://platform-docs.lightorigins.com/en/models/manipulation/)

<img src="docs/assets/relay.webp" alt="Two arms, a humanoid and a quadruped pass an orange bar on, from hand to hand. A small picture shows what the robot whose turn it is sees." />

</div>

This repository is a worked example. It brings one API, [LightManip-0](https://www.lightorigins.com/en/blog/lightmanip-0),
to three very different robots, and shows what it takes to connect it, to run it, and to make it work well:

| | I2RT YAM | Unitree G1 | Unitree AS2 |
| :--- | :--- | :--- | :--- |
| **Body** | Two arms on a table | Humanoid | Quadruped with a PiPER arm |
| **Hands in the API** | `left`, `right` | `left`, `right`, or one as `single` | `single` |
| **Cameras** | Above the table, both wrists | Head, both wrists | Wrist |
| **From hand to joints** | Inverse kinematics, 12 joints | Learned whole-body controller, 29 joints | Learned whole-body controller, 18 joints |
| **Simulation** | ✓ | ✓ | ✓ |
| **Real robot** | [Guide](docs/yam.md) | [Guide](docs/g1.md) | [Guide](docs/as2.md) |
| **Code** | [robots/yam](lightmanip/robots/yam/) | [robots/g1](lightmanip/robots/g1/) | [robots/as2](lightmanip/robots/as2/) |

> [!WARNING]
> **This repository contains code that moves real robots, and so far it has only been tested offline.** Run it on a robot
> only where a failure can hurt nobody. Read the [disclaimer](#disclaimer) first, then follow the guide step by step.

## Quick start

You need no robot and no weights, only [uv](https://docs.astral.sh/uv/getting-started/installation/),
[Git LFS](https://git-lfs.com) and an [API key](#which-address).

```bash
git lfs install && git lfs pull
uv run lightmanip            # the film above, live. Buttons on the page lead to each robot and its own tasks
uv run lightmanip studio     # the same page, but it begins with one robot
uv run lightmanip simulate   # one task from start to end, with a video and a result file. Needs LIGHT_API_KEY
```

Each command opens its page in your browser: MuJoCo computes the physics, and the page draws it. Tasks, options and
supported systems are in the [simulation guide](docs/simulation.md).

### Which address

LightManip-0 runs at two addresses. Use the one near you, and take your key from the same one:

| You are | Create your key | Address of the API |
| :--- | :--- | :--- |
| **In mainland China** | [lightorigins.cn](https://platform-docs.lightorigins.cn/en/quickstart/api-key/) | `https://api.lightorigins.cn`, the default |
| **Anywhere else** | [lightorigins.com](https://platform-docs.lightorigins.com/en/quickstart/api-key/) | `https://api.lightorigins.com`, which you set once in each terminal: |

```bash
export LIGHT_API_BASE=https://api.lightorigins.com
```

In PowerShell: `$env:LIGHT_API_BASE = "https://api.lightorigins.com"`

## How it fits together

The API knows hands, not robots. It gets pictures, the poses of the hands and an instruction, and returns where the hands
should go next. One loop talks to it, and it is the same for every robot. What differs sits behind four methods.

```mermaid
flowchart TB
    api(["LightManip-0 API"])
    loop["client.run<br/>one loop for every robot"]
    robot["client.Robot<br/>observe, measure, move_to, hold"]
    arms["real/arms.py<br/>real YAM"]
    sim["simulation/station.py<br/>YAM, G1 and AS2 in MuJoCo"]
    onboard["real/onboard.py<br/>real G1 and AS2"]
    ik["Arms on a fixed base<br/>inverse kinematics"]
    body["Robots that balance<br/>whole-body controller"]

    loop -- "pictures, hand poses" --> api
    api -- "16 hand targets" --> loop
    loop <--> robot
    robot --> arms & sim & onboard
    arms --> ik
    sim --> ik & body
    onboard --> body

    classDef hot fill:#f0560b,stroke:#f0560b,color:#ffffff
    classDef core fill:#1b1a18,stroke:#8f8b84,color:#ffffff
    classDef part fill:#f6f5f2,stroke:#8f8b84,color:#1b1a18
    class api hot
    class loop,robot core
    class arms,sim,onboard,ik,body part
```

**One turn of the loop** takes about half a second:

1. `observe()` freezes the pictures and the poses of the hands at the same moment.
2. The request goes out in the background: `POST /v1/inference`.
3. The reply has 16 targets for each hand, relative to where the hand was. `place()` turns them into poses.
4. `move_to()` gets one of them 30 times a second, and the robot follows.
5. After the 8th, the loop looks again and sends the next request, while the hands are still moving.

**Where to look**, for people and for coding agents:

```text
lightmanip/
├── client.py         Start here. Session (HTTP), Robot (the four methods), run (the loop). Standard library only.
├── robots/           One folder for each robot. __init__.py says what a robot has to describe.
│   ├── yam/          Two arms on a fixed base, moved by inverse kinematics
│   ├── g1/           Humanoid                 ┐ moved by a learned controller. For the real robot,
│   └── as2/          Quadruped with an arm    ┘ onboard/ is the C++ program that runs on it
├── kinematics.py     Hand pose to joint angles               ┐
├── motion.py         Smooth path of the joints               ├ the same in simulation and on real robots
├── hands.py          Smooth path of the hands                ┘
├── real/             Real robots: arms.py moves arms itself, onboard.py talks to a robot that balances
└── simulation/       MuJoCo, and the pages: the relay, and each robot on its own
tests/                Run without a key, a robot or a camera: uv run --group dev pytest
```

## Integrate your robot

**1. Speak the API's language.** Each hand has 10 numbers, both in what you measure and in what you get:

| Numbers | Meaning |
| :--- | :--- |
| 3 | Position of the TCP, where the fingertips end when they are closed, in meters |
| 3 | Its X axis, which points out of the fingertips |
| 3 | Its Y axis, along which the jaw opens |
| 1 | Gripper, from 0 for open to 1 for closed |

Use one fixed frame for each hand: the base of its arm, or the world if the robot walks.

**2. Write four methods.**

```python
from lightmanip import client


class MyRobot(client.Robot):
    views = ("top", "left", "right")  # your cameras
    arm_order = ("left", "right")  # your hands, or ("single",)

    def observe(self, views): ...  # pictures and hand poses, from the same moment
    def measure(self): ...  # hand poses
    def move_to(self, row, upcoming, interval): ...  # follow this target. Return at once
    def hold(self): ...  # stay


client.run(MyRobot(), ["Take the orange bar."], max_steps=60)
```

**3. Copy the example that is closest to yours.** For arms on a fixed base that is [YAM](lightmanip/robots/yam/). For a
robot that balances or walks, it is [G1](lightmanip/robots/g1/) or [AS2](lightmanip/robots/as2/): your own controller
keeps the body up and brings the hands to their targets.

**4. Go live in steps.** Look at the pictures and compare the hand poses with a ruler. Print the model's targets without
following them. Then run at half speed, and only then at full speed. The guides for [YAM](docs/yam.md),
[G1](docs/g1.md) and [AS2](docs/as2.md) do it in this order.

## Best practices

What made the difference on these three robots, and where the code does it.

**Seeing**

- **A camera on every wrist comes first.** The relay needs none in the room: each hand works with the one on its wrist,
  and the humanoid also with the one in its head.
- **Freeze pictures and poses together, encode later.** While a hand moves, a pose that is younger than its picture
  shifts every target. → [`Camera.at`](lightmanip/real/cameras.py)

**Moving**

- **Ask for the next targets while the hands still move.** At 30 targets a second, looking after the 8th of 16 leaves
  267 ms for the reply. In our runs, slower replies came with more second tries. → [`run`](lightmanip/client.py)
- **Follow a curve, not the points.** Lay a smooth path through all targets that you know, and blend into it when new ones
  arrive. → [`Curve`](lightmanip/motion.py), [`Hands`](lightmanip/hands.py)
- **Let the model move the hands, and nothing else.** Balance and legs belong to a controller on the robot, which goes on
  when the network does not. → [`Onboard`](lightmanip/real/onboard.py)
- **A body that trails its targets continues from the last target**, not from the measured hand. Otherwise, each chunk
  starts with a step back. → [`Hands.begin`](lightmanip/hands.py)

**Staying safe**

- **Check all 16 targets before the first one moves the robot:** finite, inside the workspace, within reach, no jumps.
  Refuse the whole chunk if one of them fails. → [`Arms.plan`](lightmanip/real/arms.py)
- **If a reply is late, hold the last target.** If the service is busy, wait, look again, and send the new picture, not
  the old one. → [`run`](lightmanip/client.py)

**Getting it done**

- **Ask for one thing, in a few words.** All four hands of the relay get the same one, *Take the orange bar*, each in a
  session of its own.
- **Decide yourself when it is done.** Use a sensor, a check or a person, and not only the model's `stop`.
  → [`Robot.finished`](lightmanip/client.py)
- **Plan for the second try.** In the relay, 77 of 100 single tries worked, and yet 20 of 20 relays arrived. After every
  try the program only asks where the bar is now, and the nearest hand takes it from there.
  → [`Relay.run`](lightmanip/simulation/relay.py)

## Disclaimer

The programs for real robots are examples for research and development. They are not a finished product and not a
certified safety system. The targets come from a learned model, over a network: they can be wrong, late or missing, and
no check in this code rules out a collision or a fall. Before you run anything on a robot:

- **Clear the space.** Keep people, animals and everything fragile out of the reach of the robot, also if it falls.
- **Watch it all the time.** Somebody who knows the robot has the emergency stop, the remote or the power switch in hand,
  and has tried it before.
- **Know what a stop does.** The G1 and the AS2 drop to the floor, and the arms of the YAM sink. Support them.
- **Go in steps.** First the simulation, then the model without following it, then half speed, and full speed last.

You use the code and the weights at your own risk. You are responsible for the safety of your setup, and for the laws and
rules that apply to it. As the [license](LICENSE) says, everything here comes "as is", without warranties of any kind. As
far as the law allows, Light Origins is not liable for injuries, damage or other losses that come from its use.

## Contact us

For problems, or to have your account activated, email us:

**[platform-support@lightorigins.com](mailto:platform-support@lightorigins.com)**

Add Light on WeChat to join our developer community:

```text
LightOrigins
```

<sub>Bugs belong in an issue, with the `X-Request-Id` if the API returned an error, and never with your key.<br>
For business, write to [business@lightorigins.com](mailto:business@lightorigins.com).</sub>

## Citation

```bibtex
@techreport{lightorigins2026lightmanip0,
  title  = {LightManip-0: The Shape of Physical Intelligence},
  author = {{Light Origins Team}},
  year   = {2026},
  month  = {December},
  note   = {Technical Report}
}
```

<sub>The code and the weights of our whole-body controllers for the G1 and the AS2 are under the [Apache License 2.0](LICENSE). Robot models and
other third-party parts keep [their own licenses](THIRD_PARTY_NOTICES.md). The weights of LightManip-0 itself are not part of this repository.</sub>
