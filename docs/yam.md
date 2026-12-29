# Real robot: YAM

Run two I2RT YAM arms with LINEAR_4310 grippers and three cameras through the hosted API. The arms are driven through
the official [i2rt SDK](https://github.com/i2rt-robotics/i2rt), pinned to one commit. Try the
[simulation](simulation.md) first: it uses the same client, model of the robot and path of the hands.

> **At your own risk, and only where a failure can hurt nobody.** Read the [disclaimer](../README.md#disclaimer) first.
>
> **YAM has no brakes.** When the program ends, crashes or loses the CAN bus, the arms sink. Keep people and hands out
> of reach, keep the power switch within yours, and support the arms before you cut the power.
>
> The offline tests run the SDK's own robot class on simulated motors. They are no proof for your station: go through
> the steps below in order.

## Set up the station

You need Linux with SocketCAN, one USB-CAN adapter for each arm, and [uv](https://docs.astral.sh/uv/). Both arms stand
upright on the same table and face the same way. The top camera sees the table, and each wrist has a camera.

1. Give the CAN interfaces fixed names, so left and right never swap. Read each adapter's serial number with
   `udevadm info -a -p /sys/class/net/can0 | grep -m1 serial`, put both in `/etc/udev/rules.d/90-can.rules`, and plug
   the adapters in again:

   ```text
   SUBSYSTEM=="net", ACTION=="add", ATTRS{serial}=="<left serial>", NAME="can_left"
   SUBSYSTEM=="net", ACTION=="add", ATTRS{serial}=="<right serial>", NAME="can_right"
   ```

2. Bring both up after every boot:

   ```bash
   sudo ip link set can_left up type can bitrate 1000000
   sudo ip link set can_right up type can bitrate 1000000
   ```

3. Install the SDK. The first time takes a few minutes, because this fetches its repository.

   ```bash
   uv sync --locked --extra yam
   ```

4. Find out which arm is which. Fold both arms, step back and connect one. Its gripper opens and closes once. The arm
   then floats, so you can also move it by hand. Ctrl+C lets it go.

   ```bash
   uv run --extra yam python -m i2rt.robots.motor_chain_robot --channel can_left --gripper linear_4310
   ```

5. Describe your station: the distance between the bases, the height of the table, and the cameras. Set the lower end of
   `z` about 5 mm below the table top, so that the fingertips can reach it.

   ```bash
   cp lightmanip/robots/yam/station.toml station.toml
   ```

## Go live in steps

Run these in `tmux`, so a lost connection to the computer does not end the program and drop the arms.

**Look.** This connects everything and holds the arms where they are. Check the three pictures, and compare the printed
TCP positions with a ruler. X points forward from each base, Y to the left and Z up. A position is that of the TCP, the
front end of the closed fingertips, 146.8 mm ahead of the flange. With other fingers than those of the LINEAR_4310, move
the sites `tcp_left` and `tcp_right` in [station.xml](../lightmanip/robots/yam/model/station.xml) to the new fingertips.
An open gripper reads 0. If yours does not, something was in its way: empty it and connect again.

```bash
uv run --extra yam lightmanip real check
```

**Watch the model without following it.** The arms go to the start pose and stay there. Every chunk is printed and
checked. Requests count toward your usage. Outside of mainland China, set the API's
[address](../README.md#which-address) first.

```bash
IFS= read -rsp "Light Origins API key: " LIGHT_API_KEY && export LIGHT_API_KEY
uv run --extra yam lightmanip real run "Put the cup on the plate." --dry-run --max-steps 5
```

**Run at half speed**, which is the default, with a hand on the power switch. Then at full speed.

```bash
uv run --extra yam lightmanip real run "Put the cup on the plate."
uv run --extra yam lightmanip real run "Put the cup on the plate." --time-scale 1
```

Press Enter when the task is done, or Ctrl+C to stop. The arms hold their pose until you let them fold.

## What stops the arms

A chunk is checked as a whole before its first row moves an arm. The program refuses it, holds the arms and ends the
session if a target is not finite, leaves the workspace, jumps by more than 3 cm or 10° in a joint from one row to the
next, is out of reach, or brings the arms closer than `clearance`. While they move, both arms stop when a joint is 2°
beyond its limit, or stays 10° behind its command for half a second. An API error, such as HTTP 429, and a stalled camera
also end the run with the arms held.

It does **not** know about the table, the objects, the cameras or people, and it does not measure force. The workspace
only limits the TCP. The arms' distance is that of their links and wrist cameras, without anything they carry.

## How it fits together

| File | What it does |
| --- | --- |
| [real/station.py](../lightmanip/real/station.py) | What all real robots have in common |
| [real/arms.py](../lightmanip/real/arms.py) | The methods that the client calls, and the checks of every chunk |
| [real/controller.py](../lightmanip/real/controller.py) | Sends all arms a smooth path 200 times a second, stops them and lets them go |
| [real/cameras.py](../lightmanip/real/cameras.py) | UVC cameras, and the frame that belongs to a moment |
| [robots/yam/driver.py](../lightmanip/robots/yam/driver.py) | One YAM arm through the i2rt SDK, with the SDK's gains |

Only the last one is about YAM. The robot's model, the inverse kinematics and the path between the model's targets are the
same as in the [simulation](simulation.md). `uv run --extra yam --group dev pytest tests/test_real.py` tests everything
on the SDK's simulated motors, without a key, robot or camera.
