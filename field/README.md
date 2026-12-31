# Field handbook

[中文](README.zh.md)

One tracked robot (AgileX Bunker Mini, ROS 2 Humble) compares three networks: **the same robot and the same planner, only the "eyes" change. Which one brings the robot to the goal by itself?**

![The experiment at a glance](figures/experiment.png)

**27 drives in all: 3 networks x 3 places x 3 routes, half a day.**

| Looking for | Here |
|---|---|
| install, start, one drive step by step, the ten checks, what to do when something goes wrong | [guide/NAVIGATION.md](guide/NAVIGATION.md) |
| **how the networks are connected, and how to make them faster on an AGX Orin** | [robot/NETWORKS.md](robot/NETWORKS.md) |
| the planner | [robot/src/treadmap_robot/treadmap_robot/planner.py](robot/src/treadmap_robot/treadmap_robot/planner.py) |
| the whole program | [robot/](robot) |

> **State (31 December):** 89 automatic tests pass, the chain runs on a simulated robot, and TreadMap has passed the check on an RTX 4090 and an RTX PRO 6000. **It has not been on a real robot yet, nor on an Orin.** The first time, put the robot on blocks so that the tracks hang free, do the ten checks of the guide, and do not drive if the emergency stop fails.

## 1. Places and routes

Any outdoor ground is right as it is, nothing has to be built.

| Place | Ground |
|---|---|
| 1 | firm, with trees, stones or bushes |
| 2 | soft: thick leaves, loose soil, sand or snow |
| 3 | uneven: slopes, banks, ruts |

**Every place has one start, and three different routes (A, B, C) begin there, straight or winding, 20 to 40 m long.** Every network drives every route once. The robot always starts at the same mark and in the same direction.

**No tape measure is needed for the routes:** drive the robot along once with the remote control and press Enter a few times on the way. The program keeps these points, and later the robot looks for them one after the other (the command is `ros2 run treadmap_robot teach`).

- One point every 6 to 10 m. **Best with a tree, a stone or a bank between two points**, so that the robot has to find the way itself. Only then can the networks be compared.
- On a route that can be driven straight ahead, all three networks arrive.
- Leave room beside soft ground. There the start moves a little to the side every time, so that every drive takes fresh ground.
- Ground on which the tracks slip shows differences best. `python3 field/tools/slip_test.py` tells in one minute.

## 2. What the rosbag has to hold

The navigation program records all topics of every drive by itself. **You only make sure before the start that every line says OK:**

| Data | Topic | At least per second | Used as |
|---|---|---|---|
| middle camera | `/cameras/center/image_raw` | 20 | input |
| lens | `/cameras/center/camera_info` | 1 | input |
| inertial unit | `/imu/data_raw` | 150 | input |
| track speed | `/chassis/velocity` | 20 | input |
| lidar | `/lidar/points` | 8 | truth only, no network sees it |
| GPS and RTK | the `.../fix` topics of the receiver | 5, better 10 | truth only, no network sees it |

**Real time is one of the things to compare, so it is recorded as well.** The program publishes these three topics by itself, only make sure that they are in the rosbag:

| Data | Topic | What it shows |
|---|---|---|
| result of every image | `/eye/ways` | time of the image and seconds of the network, so **the delay from the image to the decision** and the images per second |
| load of the computer | `/computer/load`, twice a second | load, memory, power and temperature of the card |
| computer | `/computer/info`, once | kind of computer, power mode, system |

- **The same computer, power mode and speed for all three networks.** No change before the 27 drives are done.
- No RViz, screen recorder or anything else on the card during the drives.
- Start a drive only when the network is loaded. The time for loading does not count.

Everything else:

- **One folder per drive.** Do not rename or cut it.
- **Nobody touches the robot until the screen says READY** (at least 10 s). At the end it stands still for 5 s.
- **GPS and RTK go into a folder of their own, `gnss`**, apart from images and lidar points. The program also writes `track_local.csv`, which holds only metres from the start and no latitude or longitude.
- **Only `track_local.csv` is handed over. The raw positions stay with those who recorded them.** There are rules in China for images and lidar points with coordinates. Please ask first whether they may be recorded and how they are kept.
- Wait for a **fixed RTK solution** before the first drive. Measure the place of the antenna from the middle of the robot (ahead, to the left, up, in cm) and write it down. Under trees RTK gets worse, that is normal, the lidar stays the main truth.
- All sensors use one clock.
- Size: about 5 GB per minute, about 12 GB per drive. Bring **500 GB** for the 27 drives.
- If a camera or the lidar was taken off or touched, [calibrate again](../docs/field_recording/README.md#2-calibration-once-on-firm-and-level-ground) first.

## 3. Videos from outside

**One person follows with a phone, in all 27 drives.**

![The person with the phone](figures/camera_plan.png)

| | |
|---|---|
| Place | **3 to 5 m behind the robot and to the side**, walking along, **never in front of it** |
| Picture | landscape, the robot and the ground ahead in the picture all the time |
| One route | the same side for all three networks, so that the videos can be shown side by side |
| Settings | 1080p at 60 or 4K at 30 images per second, stabiliser on, no filters |
| Begin | film a sheet with the number of the drive for 2 s, **start while the robot still stands** |
| End | go on for 5 s after it has stopped |
| Name | the number of the drive, for example `017.mp4` |

**Photographs:** one or two of every place from a higher point, and a few of the ruts on soft ground with a ruler beside them.

The ways of the three networks are drawn from the lidar, so nobody has to film the whole route. No faces of passers-by and no number plates.

## 4. The drives

**Plan:** 3 networks x 3 places x 3 routes = 27 drives, in the random order that the program shows. 20 to 40 m each, at most 0.5 m/s, about 3 minutes with setting up.

**Three people:** one holds the button of the gamepad and the remote control, one watches the computer and answers the questions, one follows with the phone and measures the ruts.

**Six things are written down for every drive:** arrived or not, hits, stuck or not, how often a person took over, depth of the ruts, remark. The program asks for them and fills in the table.

**Three rules:**
1. The first thing every day is the emergency stop. If it does not work, there is no drive on that day.
2. The robot moves only while the button is held. Let go and it stops.
3. Walk 2 m beside the robot, never in front of it.

## 5. Networks

TreadMap is in the [release v1.1](https://github.com/SenseLabRobo4111/TreadMap/releases/tag/v1.1) of this repository, the other two come from the pages of their authors. One line gets all of them and checks every file:

```bash
bash field/models/get_models.sh              # all three, about 11 GB
HF_ENDPOINT=https://hf-mirror.com bash field/models/get_models.sh      # if huggingface.co cannot be reached
```

| Network | Size | Source | Licence |
|---|---|---|---|
| **TreadMap 1.1 (with the traversability head)** | 0.7 GB | [release v1.1](https://github.com/SenseLabRobo4111/TreadMap/releases/tag/v1.1) | CC BY-NC 4.0 |
| Pi3X | 5.4 GB | [yyfz233/Pi3X](https://huggingface.co/yyfz233/Pi3X) | CC BY-NC 4.0 |
| MapAnything | 4.9 GB | [facebook/map-anything](https://huggingface.co/facebook/map-anything) | CC BY-NC 4.0 |

The computer is the AGX Orin of the robot, or one with an NVIDIA card with 12 GB or more. How to install and speed up the Orin: [robot/NETWORKS.md](robot/NETWORKS.md).

## 6. What to hand over

```
date_place/
  results.csv                       written by the program, do not edit
  one folder per drive              with the rosbag and the logs, as it is
  video/                            the videos of the phone
  photo/                            places and ruts
```

Copy the whole folder every evening. Delete nothing on the robot before the copy is checked.

## 7. Before you leave

- [ ] The emergency stop was tried and works
- [ ] Remote control, robot, computer and phones are charged, spare batteries are packed
- [ ] Enough space on the disk
- [ ] Camera and lidar are clean and tight
- [ ] Ruler, sheet for the numbers and pen, start mark and goal flag are packed
- [ ] Filming is allowed at this place, and all partners have agreed
