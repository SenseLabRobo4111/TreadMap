# Field recording guide

[中文](README.zh.md)

This guide says how to record off-road drives with your own vehicle, so that TreadMap can run on them afterwards. **No algorithm runs on the vehicle.** It only records. At the end you have two things: the **recordings** and the **calibration file**.

> Before the first real drive, make a **test recording of 2 minutes**. Check it with `tools/check_recording.py`, and turn it into a drive file with [`scripts/prepare/rosbag.py`](../../scripts/prepare/README.md#own-recordings). Start the real drives only when both work.

## 1. Sensors

![Positions of the sensors](figures/sensors.png)

| Sensor | What is needed | Used as |
|---|---|---|
| Front camera | at least 1280 × 720, 10 images per second or more, global shutter if possible. Exposure up to 5 ms. **Fixed focus, no automatic focus, no zoom** | input |
| Wheel encoders | speed of the left and of the right side, 20 per second or more. Raw speeds, not only a fused position | input |
| Inertial unit | 100 per second or more, fixed rigidly to the body | input |
| Lidar | 10 scans per second or more, sees the ground 2 to 12 m ahead. 32 lines or more, or a non-repeating pattern | truth only |

- Camera 0.3 to 1.2 m above the ground, facing forward, tilted down by 0 to 20 degrees. The ground from 2 m ahead must be visible.
- All data on **one clock**, best with a hardware trigger or PTP. Otherwise connect all sensors to one computer and keep the time stamps of the sensors.
- **Do not record satellite positions or coordinates.** The method does not need them.

## 2. Calibration (once, on firm and level ground)

1. **Lens**: at least 30 images of a checkerboard, corners of the image included, reprojection error below 0.3 pixels.
2. **Camera to lidar**: the same board in 10 or more positions. Draw the points into the image: edges at 5 m must agree within 3 pixels.
3. **Tape measure**: height of the camera centre above the ground (within 5 mm), distance from the camera to the front axle, track width, wheelbase, wheel radius under load, tyre pressure.
4. **20 m straight**: drive along a tape measure on concrete and record it. It gives the size of the wheels and the mounting angle.

Write the results into [`forms/calibration.yaml`](forms/calibration.yaml). If a sensor moves afterwards, calibrate again.

## 3. Drives

| Name | Ground | Length | Times | Why |
|---|---|---|---|---|
| A | firm dirt or gravel | 200 m | 2 | reference |
| B | tall grass, 30 cm or more | 200 m | 2 | the grass is seen, the ground below carries |
| C | loose sand, mud or freshly ploughed soil | 200 m | 2 | the wheels slip and sink |
| D | slope of 10 to 20% | 100 m | 2 | the body tilts |
| E | at night with headlights, A or B again | 200 m | 1 | poor images |

- Every drive has left and right turns.
- On soft ground, every run takes **fresh ground**, not the old ruts.
- If there is less space, shorten the drives, but not below 100 m.
- On flat, empty ground, put about ten crates or poles beside the way. The true motion comes from the lidar, and it needs things that stand on the ground.

## 4. One recording

![Route](figures/route.png)

**Record everything** that the vehicle publishes, except satellite positions:

```bash
ros2 bag record -a -x "(.*)(gps|gnss|rtk|fix)(.*)" -o A1        # ROS 2
rosbag record -a -x "(.*)(gps|gnss|rtk|fix)(.*)" -O A1.bag      # ROS 1
```

This also keeps the motor currents, the commands, the battery, `/tf` and `/tf_static`, which are useful later.

1. Start recording. The vehicle **stands still for 10 s**.
2. Drive 2 m, **stop hard once**, wait 2 s. This shows whether the clocks agree.
3. Drive forward at 0.5 to 1.5 m/s. No reversing, no long stops.
4. Nobody within 15 m in front of the vehicle.
5. Stand still for 5 s at the end, then stop recording.
6. Fill in [`forms/drives.csv`](forms/drives.csv) at once: name, time, ground, weather, anything unusual.

## 5. Check on the spot

```bash
pip install rosbags numpy opencv-python-headless
python tools/check_recording.py <recording>
```

The program checks that all four sensors are there, their rates, gaps, the clocks, the 10 s of standing still, and whether the images are too dark or blurred. Every line says `OK` or `CHECK`. It writes `report.txt` and `preview.jpg`. If the wheels report their turn rates (`JointState`), give their radius with `--radius 0.17`. **Run it after every drive** and repeat a bad drive at once.

![Good and bad images](figures/images.jpg)

*The photograph is from [FoMo](https://fomo.norlab.ulaval.ca/) ([Boxan et al. 2026](https://doi.org/10.1177/02783649261491481), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We changed it for the three bad examples.*

## 6. Where to keep the files

Keep everything of one day in one folder:

```
date_place/
  calibration.yaml
  drives.csv
  calib/           images of the board and the 20 m drive
  A1/ A2/ B1/ ...  one folder per run: recording, report.txt, preview.jpg
```

ROS 1 `.bag` and ROS 2 `.db3` or `.mcap` are both fine. JPEG images need a quality of 90 or more. Give the 20 m drive in `calibration.yaml` by its place from there, for example `calib/straight.bag`. The next step is [Run it on your own recording](../../README.md#run-it-on-your-own-recording).

## 7. Before you go

- [ ] Recording is allowed at this place, and nothing nearby must not be filmed
- [ ] Your institution has agreed to the recording
- [ ] The emergency stop works, and one person only watches the safety
- [ ] No sensor has moved since the calibration
- [ ] Enough disk space, full batteries
- [ ] Packed: tape measure, checkerboard, torch, spare batteries
- [ ] The test recording has passed

## 8. Optional: measure a few ruts

**Not required.** The sinking of the wheels follows from the recording: the lidar measures the surface first, and when the vehicle gets there, its pose shows how low the wheels are. If there is time, five places on soft ground with a ruler are a welcome second check.

![Measuring the sinking](figures/sinking.png)

After the vehicle has passed, lay a straight board across the rut with its ends on undisturbed ground. Measure from the lower edge of the board to the bottom of the rut, once left and once right, and take a photograph with the ruler in the rut. Note at about which metre it was and fill in [`forms/sinking.csv`](forms/sinking.csv).

---

Keep other people and number plates out of the picture. If you publish a recording, blur the faces and number plates that are left.
