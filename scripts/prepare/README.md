# Making drives

TreadMap runs on drive files. [docs/DATA.md](../../docs/DATA.md) explains them. The scripts in this folder make such files, one script for each public data set of the test and one for own recordings. `shared.py` holds what they have in common.

```bash
pip install ".[prepare]"        # in the folder of the repository. Adds rosbags, pyyaml and kiss-icp
```

The scripts need no graphics card. A long recording takes some minutes besides the time for reading it.

## Own recordings

```bash
python scripts/prepare/rosbag.py A1/ A2/ B1/ --calibration calibration.yaml --output drives/
```

A recording is a ROS 1 `.bag` file, a ROS 2 folder, or a single `.db3` or `.mcap` file. The [field recording guide](../../docs/field_recording/README.md) says how to record and holds the form `calibration.yaml`. The topics are found by their types. If there are several of one kind, name the right one in the form.

| Sensor | Messages |
|---|---|
| Camera | `Image`, `CompressedImage` |
| Inertial unit | `Imu` |
| Wheels | `Odometry`, `TwistStamped`, `Twist`, `JointState` (rad/s, with `left` and `right` in the names of the wheels) |
| Lidar | `PointCloud2`, `CustomMsg` of the Livox driver |

The recording of the 20 m straight is used first. While the vehicle stands, the lidar sees the ground, which gives the upward axis of the vehicle. The way that it then drives gives the forward axis. The tape measure gives the size of the wheels. Without a straight, all this has to come from the start of each drive, and the size of the wheels stays unknown.

These axes need the lidar in the recording of the straight. The other recordings may come without one, their drives then get no truth. If there is no lidar at all, measure the pose of the camera and write the file as in [docs/DATA.md](../../docs/DATA.md#make-a-file-from-an-own-recording).

**Look at the printed lines.**

| Line | Should be |
|---|---|
| `camera 0.660 m over the ground by the lidar, 0.655 m by the tape measure` | the same within 2 cm. If not, `camera_from_lidar` or the tape measure is wrong. |
| `inertial unit turned by 0.9 degrees` | below 3 degrees. If not, look at `body_from_imu`. |
| `way: 20.8 m by the wheels, 20.0 m by the lidar, 20.0 m by the tape measure` | lidar and tape the same within 10 cm |
| `the vehicle drives +1.5 degrees left of the view and -0.1 above the ground` | the second number below 0.3 degrees. The first one is the yaw of the camera. |
| `own distance / true distance 1.040` | on firm ground the wheels by the tape measure (here 20.8 / 20.0). More is slip. |
| `own turn off by 0.1 degrees over 10 images` | below 0.5 degrees |
| `CHECK: ...` | should not appear |

Then draw the places where the wheels stand later into an image, as in step 6 of [docs/DATA.md](../../docs/DATA.md).

**Flat, empty places.** The true motion comes from the lidar, and the gyroscope only holds the heading between two scans. On a flat field it needs things that stand on the ground within 40 m, for example trees, walls or parked vehicles. Where there is nothing, put about ten crates or poles beside the way. The lidar should have 16 beams or more. With 8 beams, ten poles were not enough in a drawn test.

A drawn recording with a known truth was used to test the script: hills of 9 cm, thin trees, a lidar with 32 beams, an inertial unit with an offset and a wrong angle of 0.9 degrees, and wheels that slip on 7 m. The pose of the camera came out within 0.02 degrees. The true path was off by less than 1 cm over 10 m on average and by 3 cm at most, and the lidar ground in the images by 0.4 cm of height on average. With 16 beams the path was as good. With 8 beams, between 70 trees, it was off by about 4 cm.

## Public data sets

| Script | Data set | Authors | Where | Licence |
|---|---|---|---|---|
| `fomo.py` | FoMo | [Boxan et al. 2026](https://doi.org/10.1177/02783649261491481) | [site](https://fomo.norlab.ulaval.ca/), open archive `s3://fomo-dataset` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `rellis.py` | RELLIS-3D | [Jiang et al. 2021](https://doi.org/10.1109/ICRA48506.2021.9561251) | [data](https://github.com/unmannedlab/RELLIS-3D), [devkit](https://github.com/unmannedlab/rellis3d-devkit) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| `go.py` | GO, the Great Outdoors | [Jiang et al. 2026](https://doi.org/10.1109/IV66570.2026.11623979) | [site](https://unmannedlab.github.io/the-great-outdoors-dataset/), [devkit](https://github.com/unmannedlab/go-devkit) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| `botanicgarden.py` | BotanicGarden | [Liu et al. 2024](https://doi.org/10.1109/LRA.2024.3359548) | [data](https://scidata.sjtu.edu.cn/records/kfjy8-ex881), [site](https://github.com/robot-pesg/BotanicGarden) | [for academic purposes](https://github.com/robot-pesg/BotanicGarden) |
| `tail.py` | TAIL | [Yao et al. 2024](https://doi.org/10.1109/LRA.2024.3407411) | [site](https://tailrobot.github.io/) | [GPLv3](https://www.gnu.org/licenses/gpl-3.0.html), commercial use [on request](https://tailrobot.github.io/) |

The licence of a data set also covers the drives that are made from it. Name the authors when you use them.

```bash
DRIVE=data/2025-08-20/blue_2025-08-20-11-25        # 24 GB
aws s3 sync --no-sign-request --region us-west-2 s3://fomo-dataset/$DRIVE $DRIVE --exclude "*" \
    --include "zedx_left/*" --include "leishen/*" --include "calib/*" --include "*.csv" --include "gt.txt"
python scripts/prepare/fomo.py $DRIVE --output drives/

python scripts/prepare/rellis.py Rellis-3D/ --recordings bags/ --calibration calib_20261224c.yaml \
    --sequences 00001 00003 00004 --output drives/

python scripts/prepare/go.py bags/ --devkit go-devkit/ --drives go_a go_b --output drives/

python scripts/prepare/botanicgarden.py 1018_00_VLIO.bag gt_1018_00_qnew.bag --calibration calib_params/ \
    --output drives/

python scripts/prepare/tail.py 7-wheel-wk.bag GT_pose.txt --calibration calibration/ --name tail_c --output drives/
```

The head of each script lists the files that it reads and the drives of the paper. Keep the names of the drives, because the numbers of the vehicles are found by them.

| Data set | True motion | Own motion |
|---|---|---|
| FoMo | scan matching | wheels or tracks, inertial unit |
| RELLIS-3D | released poses of the lidar | wheels, inertial unit of the vehicle |
| GO | scan matching | wheels, inertial unit |
| BotanicGarden | released poses of the lidar | wheels, inertial unit |
| TAIL | released poses of the inertial unit | wheels, inertial unit |

### Pose of the lidar

The lidar can only judge a reconstruction if its pose on the vehicle is right. An error of 0.3 degrees or 3 cm is as large as the errors of good methods. Two images about 2 m apart give the distance of the ground without the lidar, because the driven length between them is known. With the published poses, the lidar ground was up to 9 % too near or too far. The scripts therefore move the lidar points by the numbers below and turn the axes of the camera. Only for RELLIS-3D, these axes stay as published. The 0.05° are measured, but not applied. No test drive was used to solve its own numbers. The one exception is the heading of the released poses of TAIL, which is off by some degrees. It was measured with the images of each drive. This turns the path sideways, the heights hardly change.

| Data set | Solved on | Lidar height | Lidar pitch | Camera pitch | Ground off before | after |
|---|---|---|---|---|---|---|
| FoMo | training drives | 7.5 cm, then 0.5 cm | 0.23°, then 0.04° | 0.35° | 9.0 % | 0.7 % |
| RELLIS-3D | sequences 00000 and 00002 | 6.0 cm | 0.29° | 0.05° | 2.6 % | 0.5 % |
| GO, winter | gravel lot | 0.4 cm | 0.41° | 0.44° | 3.1 % | 0.4 % |
| GO, spring | gravel lot | 2.5 cm | 0.25° | 0.13° | 1.1 % | 1.8 % |
| BotanicGarden | the other nine drives | 1.2 cm | 0.08° | 0.05° | 0.7 % | 0.4 % |
| TAIL, first beach | validation drive | 1.7 cm | 0.76° | 0.25° | 4.8 % | 0.4 % |
| TAIL, second beach | the other drive | 3.7 cm | 0.40° | 0.08° | 2.2 % | 0.9 % |

### The same as in the paper?

One drive of every data set was made again from the raw files with these scripts. All images are the same to the last byte. The table shows by how much the errors of TreadMap change if the same depth maps are judged on the new drive and not on the one of the paper, in cm, over all key images. The errors themselves are between 2 and 6 cm.

| Drive | Images | Ground that is seen | Ground that carries |
|---|---|---|---|
| `blue_2025-08-20-11-25` | 1502 | 0.000 | -0.009 |
| `rellis_00004` | 899 | 0.000 | 0.000 |
| `go_s_e` | 883 | 0.000 | 0.000 |
| `scout_1018_00_gray` | 964 | 0.000 | +0.001 |
| `tail_c` | 707 | 0.000 | 0.000 |

The small differences come from the scan matching and from points that fall just into the next pixel.
