# Simulation

LightManip-0 on a simulated robot at a table. MuJoCo computes the dynamics in real time: motors, contacts, friction and
loose objects, and your browser draws them. You need no weights and no robot, only [uv](https://docs.astral.sh/uv/getting-started/installation/),
which also installs the right Python, and an API key. Each request counts toward your usage.
The API has [two addresses](../README.md#which-address), one for mainland China and one for everywhere else.

| Robot | How it moves |
| --- | --- |
| `yam` | Two arms on a table. Inverse kinematics find their joint angles, and motors with limited torque follow them. |
| `g1` | A Unitree G1 on its own feet. Its [whole-body controller](../lightmanip/robots/g1/whole_body.py) moves all 29 joints to bring the hands to their targets, so the robot leans, steps or kneels, and it can fall. |
| `as2` | A Unitree AS2 quadruped with a PiPER arm and one camera, on the wrist. Its [whole-body controller](../lightmanip/robots/as2/controller.py) moves the legs and the arm together, so the dog walks, crouches or leans, and it can fall. |

The controllers of `g1` and `as2` are in Git LFS: run `git lfs install && git lfs pull` once.

| System | Works on |
| --- | --- |
| macOS | Apple silicon. MuJoCo 3.11.0 has no package for Intel. |
| Windows | 64-bit x86 |
| Linux, such as Ubuntu | 64-bit x86 and ARM |

## In the browser

```bash
uv run lightmanip
```

Your browser opens <http://127.0.0.1:8000>. The buttons at the top lead to [all three robots](#one-api-all-robots), who
pass a bar on, and to each robot on its own. Choose one, enter your key, choose a [task](#tasks), and press Start.
`uv run lightmanip studio --robot g1` begins with one robot, and with `--no-open` you open the page yourself.

The page shows how many requests there were. A run ends after the number that you allow, and when you close the page or
go to another robot. What nobody looks at is not simulated.

- **Blue and orange paths** are the next 16 targets of the left and the right hand, about half a second. A single hand's is blue.
- **Small white dots** show where each hand has been.
- **The small views** are the model's cameras with the plans drawn on top. The model gets them without the plans.
  The lettering on the table and on the robots is not in them.
- **The curves** compare plan and motion for each hand. Pale lines are earlier plans, dashed ones are still ahead.

The server only listens on your own machine. It checks the key with a request that runs no model, keeps it in memory
until it stops, writes it to no file, and never sends it to a page. If `LIGHT_API_KEY` is set, you need not enter one.

The page draws with WebGPU, and with WebGL 2 where the browser has no WebGPU, as is common on Linux. Hardware
acceleration has to be on. Add `?webgl` to the address to compare the two. The page also takes the model's pictures, from
exactly the state that the request describes. If it does not answer within 1.5 seconds, MuJoCo's own renderer draws them,
and the page says how often that happened.

## One API, all robots

This is what `uv run lightmanip` shows first. It is short for `uv run lightmanip relay`, which also takes options.

Two YAM arms stand side by side on a bench. The left one takes an orange bar from it, and the right one takes the bar out
of the left one's gripper. Then the G1 takes it out of the right arm's gripper, and the AS2 takes it out of the G1's
hand. All of them get the same instruction, *Take the orange bar.*, from the same model, without any fine-tuning. Each
hand has a session of its own and **sees only through the cameras on its robot's body**: the arms and the dog through
the one on their wrist, the G1 through the ones on its head and its right wrist. There is no camera in the room.

**What the model does:** it moves the hand that takes the bar, from the camera pictures and the hand's pose. It is not
told that the bar is in another hand.

**What the program does:** all the rest, in [relay.py](../lightmanip/simulation/relay.py).

- Who has the bar holds it out and keeps still, and the next one gets its hand ready. The free end is always at the same
  place, however the bar has been gripped.
- When both fingers of the next one touch the bar in two replies in a row, the first one lets go. The simulation knows
  what touches what. A real robot would need a sensor for that.
- With the bar in its hand, a robot turns past its front, and keeps the bar level.
- Where the bar is decides whose turn it is. If it is in a hand, the next one takes it. If it lies on the bench, the
  hand that is the nearest takes it from there. So a try that fails is simply repeated, and a bar that has slipped is
  picked up again. The relay fails if the bar falls to the floor, if it takes longer than ten minutes, or if the API
  does not answer five times in a row.

Everything goes by the clock of the simulation. On a slow computer it falls behind real time, and the robots behave the
same. MuJoCo draws the pictures for the model. The page draws the same view in its own way, so the small picture does
not look exactly like what the model gets.

### How often it works

```bash
IFS= read -rsp "Light Origins API key: " LIGHT_API_KEY && export LIGHT_API_KEY
uv run lightmanip relay --trials 10
```

This does it ten times without a page, in the layouts 0 to 9, and prints how often each robot got the bar. The results
go into `runs/relay.json`. `--seed 10` begins with another layout.

Results from December 25, 2026, for the layouts 0 to 19 in real time: **20 of 20 relays reached the last robot**, 10 of
them without a second try. They took 80 seconds in the median, the fastest 57 and the slowest 241. Single tries fail more
often than relays do, because they are repeated:

| Who takes the bar | From | Worked | Tries |
| :--- | :--- | ---: | ---: |
| Left arm | Bench | 18 | 25 |
| Right arm | Left arm | 18 | 23 |
| Right arm | Bench, after a fall | 2 | 5 |
| G1 | Right arm | 19 | 23 |
| AS2 | G1 | 19 | 22 |
| AS2 | Bench, after a fall | 1 | 2 |

In four relays, the connection to the API broke during a try in which the robot got the bar anyway. These four tries are
not in the table. The limit was five minutes at that time, and the bench did not have its apron yet, which no robot's
camera sees.

Fast replies help. The API took 159 milliseconds in the median here. In six more relays later that day, with the apron, the
medians were 156 to 351 milliseconds, with gaps of up to six seconds. All six arrived, each after one to three more tries.

The simulated G1 and AS2 were simplified after these runs. The layouts 0 to 5 were run again with them on the same day:
**6 of 6 arrived**, 3 of them without a second try.

## From the command line

This runs one task from start to end. The robot's page opens in your browser and starts by itself. In the end you find
a video of the page and a result file in a new folder in `runs`.

```bash
IFS= read -rsp "Light Origins API key: " LIGHT_API_KEY && export LIGHT_API_KEY
uv run lightmanip simulate --robot yam --task stack
```

Keep the page in front while it runs, because a browser stops drawing a hidden one. The video is `run.mp4`, or `run.webm`
where the browser has no MP4. A task that worked has `success: true` and `error: null` in `result.json`. Only the simulator
decides that, not the model's `stop`. `--seed` changes the layout, `--instruction` the request, `--max-steps` the number
of requests, and `--time-scale 0.5` lets the hands take twice as long. `--out` names another folder.

On a computer without a browser, such as a server, add `--headless`. MuJoCo's own renderer then draws the model's
pictures and the video. That looks plain, and the model sees other pictures than from the page, so do not compare the two
results. It needs FFmpeg with `libx264`. On Linux it uses EGL. Without a graphics card, install `libosmesa6` and set
`MUJOCO_GL=osmesa`.

| Field | Measurement |
| --- | --- |
| `drawn_by` | `browser`, or `mujoco` with `--headless` |
| `fallbacks` | Observations with pictures from MuJoCo, because the page did not answer in time |
| `steps` | Inference attempts, including a failed one |
| `round_trip_ms` | Median and maximum from preparing a request to its checked reply |
| `observation_to_reply_ms` | The same from the snapshot, including the pictures |
| `row_interval_ms` | Median, P95 and maximum between two rows of a chunk. Waits between chunks do not count. |
| `unreachable_targets` | For arms, targets that the inverse kinematics missed by more than 2 cm. For the G1 and the AS2, how often a hand was more than 4 cm or 12° behind when a chunk began, so that the chunk started at the hand instead of the last target. |

At 30 Hz the next observation is taken after row 8 of 16. That leaves 267 ms for pictures, transport and the model. A
later reply delays the next chunk, and the arms hold their last target meanwhile.

## Tasks

| Task | What the robot has to do | Arms |
| --- | --- | --- |
| `pack` | Put six machine parts, which lie on both sides of a box, into it | 2 |
| `sort` | Put gears into the blue box and nuts into the grey one. Some start on the wrong side. | 2 |
| `lift` | Raise the loaded box 6 cm with a hand at each end, without spilling it | 2 |
| `tray` | Put the red block into the tray | 1 |
| `stack` | Put the yellow block on the red one | 1 |
| `pair` | Raise a block with each hand by 5 cm | 2 |

A robot gets the tasks for which it has enough arms. Except for `lift` and `pair`, the hands also have to let go. The
layout number, or `--seed`, places the objects: the same number always gives the same layout. Add your own task to
[tasks.py](../lightmanip/simulation/tasks.py). Tasks measure from the robot's desk point, so they fit every robot.
The AS2 has one arm and does `tray` and `stack`.

The cameras are ideal, and joints have no friction, backlash or speed limits.
