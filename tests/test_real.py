"""No API key, robot or camera is needed. The SDK's own robot class and threads run on its simulated motors."""

import io
import time
import tomllib
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("i2rt", reason="needs --extra yam")

import cv2
from i2rt.robots.motor_chain_robot import MotorChainRobot
from i2rt.robots.sim_motor_chain import SimMotorChain
from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

from lightmanip import client, robots
from lightmanip.real import arms, cameras, controller, run, station
from lightmanip.robots.yam import driver

CONFIG = tomllib.loads(Path(driver.__file__).with_name("station.toml").read_text())
START, REST = np.radians(CONFIG["start"]), np.radians(CONFIG["rest"])
VIEWS = ["top", "left", "right"]
INTERVAL = 1 / 30


def body():
    return arms.Body(robots.load("yam"), CONFIG["bases"])


class Motors(SimMotorChain):
    """The SDK's simulated motors, in step with the clock. Like real ones, they close their loop 2000 times a second."""

    def __init__(self, start):
        self.path = combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310)
        motors = [(i + 1, "DM4340" if i < 3 else "DM4310") for i in range(7)]
        opened = mujoco.MjModel.from_xml_path(self.path).jnt_range[6:8, 1]
        super().__init__(self.path, motors, control_dt=5e-4, initial_qpos=[*start, *opened], mechanism_held_dofs=[6, 7])
        self.now = time.monotonic()

    def set_commands(self, *command, **more):
        self.now = max(self.now, time.monotonic() - 0.02)
        while self.now < time.monotonic():
            super().set_commands(*command, **more)
            self.now += self._control_dt
        return self.read_states()


class Station(arms.Arms):
    """A station whose arms are on simulated motors."""

    def __init__(self, start, dry_run, **changes):
        self.motors = {}

        def get_yam_robot(channel, zero_gravity_mode):
            motors = self.motors[channel.removeprefix("can_")] = Motors(start)
            return MotorChainRobot(
                motor_chain=motors,
                xml_path=motors.path,
                gravity_comp_factor=np.ones(7),
                joint_limits=mujoco.MjModel.from_xml_path(motors.path).jnt_range[:6],
                kp=np.array([80, 80, 80, 10, 10, 10, 1000.0]),
                kd=np.array([5, 5, 5, 1.5, 1.5, 1.5, 30]),
                zero_gravity_mode=zero_gravity_mode,
                gripper_index=6,
                gripper_limits=motors.model.jnt_range[6].copy(),
            )

        driver.get_yam_robot = get_yam_robot
        super().__init__({**CONFIG, **changes}, dry_run)


class Eye(cameras.Camera):
    """A camera that always has a fresh frame."""

    rate, crop = 30, 1

    def __init__(self, name, **settings):
        self.name = name

    @property
    def newest(self):
        return np.full((720, 1280, 3), 80, np.uint8), time.monotonic()

    def close(self):
        pass


@pytest.fixture
def connect(monkeypatch, tmp_path):
    """Gives a function that sets up a station on simulated motors."""
    opened = []
    monkeypatch.setattr(driver, "get_yam_robot", None)
    monkeypatch.setattr(driver, "LOCKS", tmp_path)
    monkeypatch.setattr(station, "Camera", Eye)
    monkeypatch.setattr(controller, "GLIDE_SPEED", 1.5)
    monkeypatch.setattr(controller, "RELEASE_TIME", 1)
    monkeypatch.setattr(controller, "SINK_TIME", 0)

    def connect(start=START, dry_run=False, **changes):
        opened.append(Station(start, dry_run, **changes))
        return opened[-1]

    yield connect
    for real in opened:
        if any(motors.running for motors in real.motors.values()):
            real.close()


def chunk(state, count=16, **moves):
    """Rows that carry on from a state and move one value of it, such as left_z=0.05, evenly to its end."""
    rows = np.tile(state, (count, 1))
    for name, distance in moves.items():
        side, axis = name.split("_")
        rows[:, 10 * ("left", "right").index(side) + "xyz".index(axis)] += distance * np.arange(1, count + 1) / count
    return rows.tolist()


def play(real, rows):
    due = time.monotonic()
    for i, row in enumerate(rows):
        real.move_to(row, rows[i + 1 :], INTERVAL)
        due += INTERVAL
        time.sleep(max(0, due - time.monotonic()))


def off(real, joints):
    """How far the arms are from some joint angles, in degrees."""
    return np.degrees(np.abs(real.controller.measure()[:, :6] - joints).max())


# The model


def test_the_model_is_the_one_that_the_sdk_drives():
    """The SDK holds the weight and knows the joint limits of its own model of the arm."""
    ours, theirs = (
        body(),
        mujoco.MjModel.from_xml_path(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310)),
    )
    data, rng = mujoco.MjData(theirs), np.random.default_rng(0)
    joints = [theirs.joint(f"joint{j}").id for j in range(1, 7)]
    assert np.allclose(ours.limits, theirs.jnt_range[joints])
    for _ in range(20):
        pose = rng.uniform(ours.limits[..., 0], ours.limits[..., 1])
        data.qpos[theirs.jnt_qposadr[joints]] = pose[0]
        mujoco.mj_kinematics(theirs, data)
        site = data.site("grasp_site")
        (position, axes), _ = ours.hands(pose)
        down, right = -axes[:, 2], -axes[:, 1]
        assert np.abs(position - site.xpos).max() < 1e-4
        assert np.abs(np.stack([right, down, axes[:, 0]], 1) - site.xmat.reshape(3, 3)).max() < 1e-4


def test_start_pose_points_down_and_forward():
    for position, axes in body().hands([START, START]):
        assert position[0] > 0.2 and abs(position[1]) < 0.01 and position[2] > 0.1
        assert axes[0, 0] > 0.1 and axes[2, 0] < -0.5  # X, out of the fingertips
        assert axes[1, 1] > 0.99  # Y, along the jaw and to the left


def test_solve_finds_poses_and_says_how_far_off_it_is():
    both, rng = body(), np.random.default_rng(1)
    for number in range(20):
        side = number % 2
        joints = np.tile(START, (2, 1))
        joints[side] += rng.uniform(-0.3, 0.3, 6)
        position, axes = both.hands(joints)[side]
        found, miss, turn = both.solve(side, START, np.concatenate([position, axes[:, 0], axes[:, 1]]))
        assert miss < 5e-4 and turn < 2e-3
        assert np.abs(found - joints[side]).max() < 0.01
    found, miss, _ = both.solve(0, START, np.concatenate([[1.5, 0, 0.2], axes[:, 0], axes[:, 1]]))
    assert miss > 0.5
    assert np.all(found > both.limits[0, :, 0]) and np.all(found < both.limits[0, :, 1])


def test_a_joint_at_its_limit_does_not_hold_the_others_back():
    both, joints, steps = body(), START, []
    for turn in np.linspace(0, 2 * np.pi, 91):  # a circle that J4 cannot follow all the way
        place = [0.38 + 0.06 * np.sin(turn), 0.06 * np.cos(turn), 0.12 + 0.03 * np.sin(2 * turn)]
        found, miss, _ = both.solve(0, joints, np.array([*place, 0, 0, -1, 0, 1, 0]))
        assert miss < 0.01
        steps.append(np.abs(found - joints).max())
        joints = found
    assert max(steps[1:]) < np.radians(4)


def test_distance_between_the_arms():
    both = body()
    apart = both.distance([START, START])
    turned = np.radians([70, 0, 0, 0, 0, 0])
    assert apart == arms.NEAR
    assert both.distance([START - turned, START + turned]) < 0.05 < apart


# The arms


def test_follows_rows_grips_folds_and_lets_go(connect):
    real = connect(start=REST)
    real.start()
    before = real.measure()
    assert before[9] < 0.02 and before[19] < 0.02  # open
    rows = chunk(before, left_z=-0.06, right_y=0.05)
    for row in rows:
        row[9] = 1.0
    play(real, rows)
    time.sleep(1)
    after = real.measure()
    assert np.abs(np.subtract(after, rows[-1])[[0, 1, 2, 10, 11, 12]]).max() < 0.003
    assert after[9] > 0.97 and after[19] < 0.02
    real.park()
    assert off(real, REST) < 1.5
    real.close()
    assert not any(motors.running for motors in real.motors.values())
    for one in real.arms:  # stiffness and weight support are gone, only the damping is left
        assert not one.robot._commands.kp.any() and not one.robot.gravity_comp_factor.any()
        assert one.robot._commands.kd[:6].all()


def test_keeps_up_with_a_moving_target(connect):
    real = connect()
    real.start()
    state, lags = real.measure(), []
    for turn in (1, -1):  # 0.15 m a second, up and down
        play_from = time.monotonic()
        rows = chunk(state, left_z=turn * 0.08, right_z=turn * 0.08)
        for i, row in enumerate(rows):
            real.move_to(row, rows[i + 1 :], INTERVAL)
            time.sleep(max(0, play_from + (i + 1) * INTERVAL - time.monotonic()))
            lags.append(off(real, real.controller.command()[:, :6]))
        state = rows[-1]
    assert np.sqrt(np.mean(np.square(lags))) < 2 and max(lags) < 5


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda rows: rows[3].__setitem__(0, float("nan")), "finite"),
        (lambda rows: rows[3].__setitem__(2, rows[2][2] - 0.1), "row 4 of the left arm is 0.1"),
        (lambda rows: rows[3].__setitem__(12, 2.0), "leaves the workspace"),
        (lambda rows: rows[3].__setitem__(4, 1.0), "axes"),
    ],
)
def test_refuses_a_whole_chunk_before_it_moves(connect, change, message):
    real = connect()
    real.start()
    before = real.controller.command()
    rows = chunk(real.measure(), left_x=0.05)
    change(rows)
    with pytest.raises(RuntimeError, match=message):
        real.move_to(rows[0], rows[1:], INTERVAL)
    time.sleep(0.2)
    assert np.array_equal(real.controller.command(), before)


def test_refuses_what_is_out_of_reach_or_too_close(connect):
    real = connect(workspace={"x": [-2, 2], "y": [-2, 2], "z": [-2, 2]})
    real.start()
    state = real.measure()
    with pytest.raises(RuntimeError, match="out of reach|turns a joint too far"):
        real.plan(chunk(state, 40, left_x=0.6))
    with pytest.raises(RuntimeError, match="too close to each other"):
        real.plan(chunk(state, 16, left_y=-0.3, right_y=0.3))


def test_a_blocked_arm_stops_both_and_can_still_fold(connect):
    real = connect()
    right = real.motors["right"]
    real.start()
    grip = real.controller.command()
    grip[1, 6] = 0
    right.model.jnt_range[6:8, 0] = 0.02  # it closes on something 4 cm wide
    real.controller.follow(np.array([grip]), INTERVAL)
    time.sleep(1)
    assert real.controller.measure()[1, 6] > 0.3 and right.get_true_state()["torque"][6] < -5
    right.apply_body_force("gripper", [0, 100, 0])  # someone leans on the right arm
    deadline = time.monotonic() + 3
    while not real.controller.fault and time.monotonic() < deadline:
        time.sleep(0.05)
    with pytest.raises(RuntimeError, match="of the right arm is stuck"):
        real.measure()
    with pytest.raises(RuntimeError, match="stuck"):
        real.move_to([0.0] * 20, [], INTERVAL)
    time.sleep(0.3)
    assert right.get_true_state()["torque"][6] < -5  # it still holds the thing
    right.apply_body_force("gripper", [0, 0, 0])
    real.park()
    assert off(real, REST) < 1.5


def test_stops_before_the_sdk_would_cut_the_motors(connect):
    real = connect()
    real.start()
    limit = real.model.limits[0, 5, 1]
    real.motors["left"].model.jnt_range[5, 1] += 0.2  # the motor can go further than it may
    goal = real.controller.command()
    goal[0, 5] = limit + np.radians(5)
    with pytest.raises(RuntimeError, match="J6 of the left arm is outside its limits"):
        real.controller.glide(goal)
    time.sleep(0.3)
    assert real.motors["left"].running
    assert real.controller.measure()[0, 5] < limit + np.radians(3)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")  # it is the SDK's
def test_when_one_arm_loses_its_motors_the_other_holds_still(connect):
    real = connect()
    real.start()
    rows = chunk(real.measure(), left_z=0.08, right_z=0.08)
    with pytest.raises(RuntimeError, match="The left arm has lost its motors"):
        for i, row in enumerate(rows):
            if i == 6:
                real.motors["left"].running = False
            real.move_to(row, rows[i + 1 :], INTERVAL)
            time.sleep(INTERVAL)
    time.sleep(0.3)
    first = real.motors["right"].get_true_state()["pos"]
    assert not real.arms[1].robot._commands.vel.any()  # which the SDK repeats
    time.sleep(0.3)
    assert np.abs(real.motors["right"].get_true_state()["pos"] - first).max() < 0.01


def test_does_not_start_from_an_unknown_pose(connect):
    real = connect(start=START + np.radians([90, 0, 0, 0, 0, 0]))
    with pytest.raises(RuntimeError, match="too far from the rest pose"):
        real.start()


def test_only_one_program_can_use_an_arm(connect):
    real = connect()
    with pytest.raises(RuntimeError, match="Another program is using can_left"):
        driver.claim("can_left")
    real.close()
    driver.claim("can_left").close()


def test_dry_run_checks_and_prints_but_does_not_move(connect, capsys):
    real = connect(dry_run=True)
    before = real.controller.command()
    play(real, chunk(real.measure(), 4, left_z=0.04))
    play(real, chunk(real.measure(), 4, left_z=3))
    assert np.array_equal(real.controller.command(), before)
    printed = capsys.readouterr().out
    assert "+4.0 cm, gripper" in printed and "Target refused" in printed


# With the client


class Service:
    """Answers like the API does, without a network. Each chunk raises both hands by 2 cm."""

    config = {
        "views": VIEWS,
        "arm_order": ["left", "right"],
        "fps": 30,
        "block_hz": 15,
        "chunk_size": 16,
        "image_lead": 4,
    }

    def __init__(self, robot):
        self.robot, self.seen, self.closed = robot, [], False

    def step(self, instruction, images, state):
        self.seen.append((images, state))
        rows = []
        for i in range(1, 17):
            axes = np.reshape(state, (2, 10))[:, 3:9].reshape(2, 2, 3)
            hands = []
            for x, y in axes:
                up = np.stack([x, y, np.cross(x, y)]) @ [0, 0, 0.02 * i / 16]
                hands += [*up, 1, 0, 0, 0, 1, 0, 0]
            rows.append(hands)
        return {
            "step": len(self.seen) - 1,
            "stop": len(self.seen) > 3,
            "moving": [True, True],
            "relative_actions": rows,
        }

    def close(self):
        self.closed = True


def test_runs_under_the_client(connect):
    real = connect()
    real.start()
    real.finished = lambda instruction: False
    before, service = real.measure(), Service(real)
    client.run(real, ["Raise both hands."], 10, service)
    time.sleep(0.3)
    after = real.measure()
    assert after[2] - before[2] == pytest.approx(0.06, abs=0.004)
    assert after[12] - before[12] == pytest.approx(0.06, abs=0.004)
    assert np.abs(np.subtract(after, before)[[0, 1, 10, 11]]).max() < 0.004
    assert service.closed and len(service.seen) == 4
    for images, state in service.seen:
        assert [cv2.imdecode(np.frombuffer(image, np.uint8), 1).shape for image in images] == [(480, 640, 3)] * 3
        assert len(state) == 20


def test_enter_ends_the_task(connect, monkeypatch):
    real = connect()
    for typed, done in ((io.StringIO("\n"), True), (io.StringIO(""), False)):
        monkeypatch.setattr(station.sys, "stdin", typed)
        monkeypatch.setattr(station.select, "select", lambda *_, typed=typed: ([typed], [], []))
        assert real.finished("anything") is done


def test_command_line_check(connect, monkeypatch, tmp_path, capsys):
    class Kind:
        BEFORE = ""

        def __new__(cls, config, dry_run):
            return connect(start=REST)

    monkeypatch.setattr(run, "kind", lambda config: Kind)
    monkeypatch.setattr("builtins.input", lambda text: "")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        run.main(["check"])
    assert "Copy station.toml" in capsys.readouterr().err
    (tmp_path / "station.toml").write_text("")
    with pytest.raises(SystemExit) as end:
        run.main(["check"])
    assert end.value.code == 0
    assert "left arm: TCP at" in capsys.readouterr().out
    assert all((tmp_path / f"check-{view}.jpg").exists() for view in VIEWS)


# The cameras


class Capture:
    """Stands in for cv2.VideoCapture. Frames carry their number and arrive 20 ms after they were taken."""

    refused = None
    stalled = False

    def __init__(self, index, backend):
        self.values, self.number, self.taken = {}, 0, 0

    def set(self, key, value):
        self.values[key] = 0 if key == self.refused else value

    def get(self, key):
        return 1000 * self.taken if key == cv2.CAP_PROP_POS_MSEC else self.values[key]

    def read(self):
        time.sleep(1 / 30)
        if self.stalled:
            return False, None
        self.number, self.taken = self.number + 1, time.monotonic() - 0.02
        return True, np.full((480, 640, 3), self.number, np.uint8)

    def release(self):
        pass


@pytest.fixture
def capture(monkeypatch):
    class Fresh(Capture):
        pass

    monkeypatch.setattr(cameras.cv2, "VideoCapture", Fresh)
    monkeypatch.setattr(cameras.cv2, "CAP_V4L2", 200, raising=False)
    monkeypatch.setattr(cameras.os.path, "realpath", lambda path: "/dev/video3" if "missing" not in path else path)
    return Fresh


def test_camera_gives_the_frame_of_the_moment(capture):
    camera = cameras.Camera("top", "/dev/v4l/by-path/top", [640, 480], exposure=28, gain=47, focus=332)
    for _ in range(5):
        now = time.monotonic()
        camera.at(now)
        assert abs(camera.newest[1] - now) < 0.6 / 30
        time.sleep(0.013)
    capture.stalled = True
    time.sleep(0.05)
    with pytest.raises(RuntimeError, match="stalled"):
        camera.at(time.monotonic())
    camera.close()


def test_camera_must_exist_and_take_its_settings(capture):
    with pytest.raises(RuntimeError, match="No camera at"):
        cameras.Camera("top", "/dev/v4l/by-path/missing", [640, 480])
    capture.refused = cv2.CAP_PROP_EXPOSURE
    with pytest.raises(RuntimeError, match="does not take setting"):
        cameras.Camera("top", "/dev/v4l/by-path/top", [640, 480], exposure=28)


def test_pictures_are_cropped_at_the_center():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 160:1120] = 200  # the middle 960 of 1280 columns
    picture = cv2.imdecode(np.frombuffer(cameras.encode(frame), np.uint8), 1)
    assert picture.shape == (480, 640, 3) and picture.min() > 190
