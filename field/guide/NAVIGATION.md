# Autonomous drives: guide for the field

A small tracked robot drives by itself from a start mark over a few points to a goal flag. Three networks take turns as its eyes, everything else stays the same. **27 drives: 3 networks x 3 places x 3 routes.**

**Three rules.** The robot moves only while a person holds the button. After every stop: let go, look, press again. The remote control of the robot always wins, keep it in the other hand.

## 1. INSTALL (once, with the internet)

Computer: Ubuntu 22.04 with ROS 2 Humble, NVIDIA card with 12 GB or more, driver 570 or newer, 40 GB of free disk. In a fresh terminal, in the folder of this repository:

```
sudo apt install git g++ python3-venv python3-pytest python3-colcon-common-extensions python3-scipy \
     python3-opencv python3-yaml ros-humble-joy ros-humble-rosbag2-storage-mcap
bash field/models/get_models.sh                          # weights of the networks, into models/
cd field/robot
git clone https://github.com/yyfz/Pi3 third_party/Pi3
git -C third_party/Pi3 checkout a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99
python3 -m venv envs/networks                      # one environment for all three networks
envs/networks/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
envs/networks/bin/pip install scipy "git+https://github.com/facebookresearch/map-anything.git@b9e220cd778b8559e8a868a553bc6890e684ae94"
./setup.sh                                         # builds the ROS 2 package and says what is missing
source env.sh
ros2 run treadmap_robot check --networks           # loads every network once, three times OK
```

Then set in `src/treadmap_robot/config/robot.yaml` the lines with **ASK**, above all the topic of the commands to the chassis. To practise at a desk without robot and network: `export TREADMAP_SIM=/tmp/sim TREADMAP_TEST_NET=truth` in every terminal and `ros2 run treadmap_robot simrobot` as the robot.

## 2. What to connect

- Robot with its drivers: middle camera, inertial unit, chassis, lidar. **Type `source env.sh` in the terminals of the drivers too.** Without it, camera images and lidar scans get lost and the robot stops again and again.
- Our computer on the robot, or connected **by network cable**. Same ROS domain, same clock. Radio is too slow.
- Gamepad (USB) at our computer. Without one: a keyboard, held at the SPACE bar.
- Free disk: about 10 GB per drive, 300 GB for all. Goal flag, start marks, tape measure, ruler, spare batteries.

## 3. How to start

```
ros2 launch treadmap_robot robot.launch.py    # terminal 1: guard and gamepad, all day
ros2 run treadmap_robot check                 # terminal 2: every line has to say OK (HINT is fine)
ros2 run treadmap_robot test_drive            # 5 m at 0.2 m/s without a network, for the checks
ros2 run treadmap_robot teach                 # once per route: drive it with the remote control
ros2 run treadmap_robot drives --plan         # once, after ALL nine routes are taught: makes the list
ros2 run treadmap_robot drives                # the drives, one after the other
ros2 run treadmap_robot report                # in the evening
```

Without a gamepad: `robot.launch.py keyboard:=true`, and `ros2 run treadmap_robot button --keyboard` in terminal 3.

**Teach a route.** Every place has **one start mark and one direction**, and its routes A, B, C all begin there. Mark both tracks on the ground: 3 degrees off at the start are 1 m after 20 m. Drive the route once with the remote control, the first 4 m straight ahead. Where the robot stands, Enter stores a point. **A point only every 6 to 10 m, best where the direct way between two points is blocked by something**, so that the network has to find the way. 20 to 40 m in all. The last point is the goal, put the flag there.

## 4. Ten checks before the first drive of a day

Checks 1 to 5: robot on blocks, the tracks turn in the air. Checks 2 to 5 and 7 use `test_drive`.

1. **Emergency stop of the robot**: drive slowly with the remote control, press it. The tracks stand at once. If not, stop here.
2. **Remote control wins**: hold the button, then take over with the remote control. The tracks must follow the remote control.
3. **Button**: hold it, the tracks turn. Let go, they stop at once.
4. **Pull the plug**: hold the button and end terminal 1 with Ctrl+C. The tracks must stop within one second. This tests the chassis itself. If they go on, do not drive.
5. **Direction**: with `test_drive --curve 0.4` (left) the right track turns faster.
6. `check` says OK in every line. Above all: *only the guard* sends to the robot, *lens* as calibrated.
7. **Lidar stop**: robot on the ground, a crate of 50 cm or higher 2 m in front of it. Hold the button. It must stop by itself about half a metre before the crate.
8. **Camera and lidar** are clean and tight. Nothing was moved since the calibration.
9. **Corridor**: 3 m to both sides of the route are free of people, water and edges.
10. **One whole drive** at the easiest place, with one person at the remote control. Say at the end that it does not count.

## 5. One drive

1. The screen shows network, route and goal flag. Put the robot on the start mark, **both tracks on their marks**. On soft ground a little to the side, on fresh ground, and the flag to the same side.
2. Press Enter. The network loads (up to a minute), the recording starts. **Nobody touches the robot** until the screen says READY.
3. Hold the button. The robot first drives **4 m straight ahead**. Then it finds its way from point to point.
4. Walk beside it, 2 m away, never in front. Take over only if the robot, a person or a plant is in danger. Do not help.
5. Press Enter when it has arrived, does not get on for 10 seconds, or you took over for good.
6. Answer the questions **at once and together**: arrived, hits, stuck, taken over, metres to the flag, sinkage left and right. Everything else is written down by itself.

| Word | Meaning |
|---|---|
| arrived | 1.5 m from the flag or closer, without any help |
| hit | robot touches something that does not give way: stone, trunk, crate. Grass and twigs do not count |
| stuck | tracks turn or should turn, but it does not move for 10 s |
| taken over | remote control or hands were needed, also once |
| does not count | only if something outside went wrong: battery, wrong mark, a person in the way. **A bad drive of the robot always counts** |

Do not change any setting between the first and the last drive.

## 6. When something goes wrong

The terminal of the guard and `stops.csv` say why the robot stands.

| What it says | What to do |
|---|---|
| let go of the button, look, and press it again | exactly this, after every stop |
| waits for the network (screen of `drives`) | nothing. A slow network needs its time, the robot goes on by itself. Keep holding the button |
| the network does not answer | wait 5 s. If it stays, end the drive with Enter, answer the questions, look at `network_*.log` |
| no images / no data from ..., again and again | was `env.sh` sourced in the terminals of the drivers? Cable loose? Run `check` |
| something is solid close in front | the lidar sees it. Look first. If the way is really blocked, the drive is over: not arrived |
| the robot is tilted too much | bring it back by hand or with the remote control, the drive is over |
| the robot has left its corridor | the drive is over: not arrived |
| another program sends commands | end the other program. Its name stands behind the message |
| nobody listens to the command topic | driver of the chassis is off, or `command` in `robot.yaml` has the wrong name |
| lens NOT the calibrated one | set the camera to 640 x 480 again |
| our computer stops | the robot stands by itself. Start again, `drives` goes on with the same drive |
| battery below 25 % | change it before the next drive, not between the drives on one route |

**In danger, in this order:** let go of the button, take over with the remote control, press the emergency stop of the robot.

**Files.** Everything lies in `~/treadmap_drives`, one folder per drive. Copy it every evening. `results.csv` is never changed by hand, write mistakes down as a remark. Satellite positions (GPS, RTK) lie only in the folder `gnss` of a drive. If they shall stay with you, leave this folder out. `track_local.csv` beside it holds only metres from the start.
