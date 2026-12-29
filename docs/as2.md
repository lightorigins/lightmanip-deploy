# Real robot: Unitree AS2

Run an AS2 with a PiPER arm and AgileX's gripper on its back through the hosted API. The API moves the hand, and a
learned whole-body controller moves the rest: legs and arm work together to bring the hand to its target, and the robot
steps when it has to. Try the [simulation](simulation.md) first: it runs the same controller on the same path of the
hand.

> **At your own risk, and only where a failure can hurt nobody.** Read the [disclaimer](../README.md#disclaimer) first.
>
> **L2+B makes the legs limp at once, so the robot drops to the floor.** Hold the remote all the time, keep people away,
> and begin with the robot supported, on a gantry with slack or by a second person. The program does not avoid
> collisions and does not limit where the hand goes.
>
> `as2_robot` has not run on a robot yet. Its modes, controller, odometry, link and the messages for the arm are tested
> with a simulated robot. The part that talks to the motors is only checked against Unitree's headers. Go through the
> steps below in order.

Two programs run on a Linux computer on the robot:

- `as2_robot`, in C++, has the legs, the arm, the gripper, the remote, the odometry and the whole-body controller.
- `lightmanip real` reads the wrist camera, calls the API and sends the path of the hand to `as2_robot`.

## Set up the robot

You need Ubuntu 22.04, [uv](https://docs.astral.sh/uv/), a network cable to the robot, a USB-CAN adapter to the arm, and
a USB camera on the gripper. The arm needs the firmware S-V1.8-8 or later. Its base sits 21.5 cm ahead of the center of
the trunk and 14.5 cm above it, as in [as2_piper.xml](../lightmanip/robots/as2/model/as2_piper.xml): the controller
expects it there.

1. Fetch the weights and build `as2_robot`. On a PC take the `x64` package of ONNX Runtime instead.

   ```bash
   sudo apt install git-lfs cmake g++ libeigen3-dev nlohmann-json3-dev
   git lfs install && git lfs pull
   git clone https://github.com/unitreerobotics/unitree_sdk2 ~/unitree_sdk2
   curl -L https://github.com/microsoft/onnxruntime/releases/download/v1.29.0/onnxruntime-linux-aarch64-1.29.0.tgz | tar xz -C ~
   cd lightmanip/robots/as2/onboard
   cmake -B build -DUNITREE_SDK2=$HOME/unitree_sdk2 -DONNXRUNTIME=$HOME/onnxruntime-linux-aarch64-1.29.0
   cmake --build build -j4
   ```

2. Bring up the CAN bus of the arm after every boot. Only one program may use it at a time.

   ```bash
   sudo ip link set can0 up type can bitrate 1000000
   ```

3. Set the zero of the gripper once, with
   [piper_set_gripper_zero.py](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/demo/V2/piper_set_gripper_zero.py)
   from AgileX's SDK. It lets the fingers go for 1.5 s before it takes their place as zero, so hold them closed by hand.

4. Tell the program how stiff your arm is. The motor drives of a PiPER are many times stiffer than their messages say,
   and `as2_robot` has to know by how much. Copy
   [piper.conf.example](../lightmanip/robots/as2/onboard/config/piper.conf.example) to `piper.conf` in the same folder,
   and fill in what you measured on your arm. With wrong numbers it chatters or sags. Without the file `as2_robot` does
   not start.

   ```bash
   cp config/piper.conf.example config/piper.conf
   ```

5. Watch what the robot reports. This sends nothing to the motors. `eth0` is the network interface to the robot. Move
   the arm by hand and compare the printed place of the fingertips with a ruler.

   ```bash
   build/as2_robot eth0 can0 --observe
   ```

6. Back in the root of the repository, install the Python side and describe your robot: where a task begins, and the
   camera.

   ```bash
   uv sync --locked --extra as2
   cp lightmanip/robots/as2/station.toml station.toml
   ```

## Go live in steps

Run both programs in `tmux`. When a lost connection ends `as2_robot`, the legs go limp.

**Stand and reach out.** Let the robot lie on the floor with its arm folded and 1 m of free space ahead: even the folded
hand is half a meter in front of the body, lower than most tables. `as2_robot` does not start while Unitree's own
controller runs. `--release` stops that controller, and the legs go limp.

```bash
cd lightmanip/robots/as2/onboard && build/as2_robot eth0 can0 --release
```

| Remote | From | Mode |
| --- | --- | --- |
| | | **Damping**: limp legs. The program starts here. |
| L2+Up | Damping | **Stand**: takes 2.5 s, with the arm folded. |
| R1+X | Stand | **Hands**: the arm reaches out for 3 s, then the body follows the hand. |
| Sticks | Hands | The left one moves the hand, the right one turns it, and the body walks along. |
| B | Hands | Holds the hand where it is and ends `lightmanip real`. The gripper keeps its grip. |
| L2+Down | Hands | Back to **stand**. The arm folds. |
| L2+Down | Stand | **Lies down**, then damping. |
| L2+Down | Damping | Folds the arm after an L2+B. |
| **L2+B** | Every mode | Damping. **The robot drops.** The arm stays where it is. |

The arm has no brakes and stays powered. Fold it before you end `as2_robot` or cut its power. Ctrl+C lets the robot lie
down first and folds the arm. A second Ctrl+C makes the legs limp at once.

**Go to the table.** Use the sticks in the hands mode, slowly. The hand is then 76 cm above the floor.

**Look.** This moves nothing. Check the picture and the printed position of the hand, which is that of the TCP, the front
end of the closed fingertips.

```bash
uv run --extra as2 lightmanip real check
```

**Watch the model without following it.** The gripper opens, the hand goes to the start pose and stays there. Every chunk
is printed and checked. Requests count toward your usage. Outside of mainland China, set the API's
[address](../README.md#which-address) first.

```bash
IFS= read -rsp "Light Origins API key: " LIGHT_API_KEY && export LIGHT_API_KEY
uv run --extra as2 lightmanip real run "Pick up the red cup." --dry-run --max-steps 5
```

**Run at half speed**, which is the default. Then at full speed.

```bash
uv run --extra as2 lightmanip real run "Pick up the red cup."
uv run --extra as2 lightmanip real run "Pick up the red cup." --time-scale 1
```

Press Enter when the task is done, or Ctrl+C to stop. The robot goes on standing and holds its hand until you let it lift
the hand above the table. Drive back from the table before you fold the arm.

## When something fails

| What happens | What the robot does |
| --- | --- |
| A target is not finite or jumps by more than 3 cm, an API error, a stalled camera | Stands and holds its hand. The run ends. |
| `lightmanip real` is silent for 1 s, or the gripper is for 0.5 s | The same. The gripper keeps its last target. |
| The hand is more than 30 cm away from its target | The same, where the hand is now. |
| No state from the arm for 50 ms | Damping. **The robot drops.** |
| The robot tilts by more than 60° | The same. |
| No state from the robot, or no result for 100 ms | The same, and `as2_robot` ends. |

## How it fits together

| File | What it does |
| --- | --- |
| [driver.py](../lightmanip/robots/as2/driver.py) | What the AS2 has in its own way |
| [onboard.py](../lightmanip/real/onboard.py) | The methods that the client calls, and the link to `as2_robot`. The G1 shares it. |
| [hands.py](../lightmanip/hands.py) | The path of the hand, in the simulation and on the robot |
| [controller.py](../lightmanip/robots/as2/controller.py) | The whole-body controller of the simulation |
| [onboard/src/main.cpp](../lightmanip/robots/as2/onboard/src/main.cpp) | Legs at 1 kHz, the arm at 200 Hz, the controller at 50 Hz |
| [onboard/src/machine.cpp](../lightmanip/robots/as2/onboard/src/machine.cpp) | The remote, the modes, and when to hold or to stop |
| [onboard/src/policy.cpp](../lightmanip/robots/as2/onboard/src/policy.cpp) | The whole-body controller once more |
| [onboard/src/body.cpp](../lightmanip/robots/as2/onboard/src/body.cpp) | Where the hand and the feet are, and the odometry from the legs |
| [onboard/src/piper.cpp](../lightmanip/robots/as2/onboard/src/piper.cpp) | The messages of the arm and its gripper |

The odometry comes from the legs and the IMU alone, so it needs no other sensor. It drifts by a few percent of the way,
which does not matter for the hand: every chunk begins where the hand is.

Both programs read the [network and dimensions](../lightmanip/robots/as2/model/) from the same files. This tests them
against each other on a simulated robot, without a key, robot or camera. It needs a C++ compiler, Eigen and
nlohmann-json:

```bash
uv run --extra as2 --group dev pytest tests/test_as2_real.py
```
