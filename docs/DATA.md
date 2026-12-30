# The drive file

One recording is one file, `<name>.npz`, a set of numpy arrays. TreadMap runs on such files, and the evaluation reads the truth from them. This page explains every field, how a file is used, what the [result file](#the-result-file) holds, and how to make a drive from an own recording.

```python
from treadmap.drive import Drive
from treadmap.motion import key_images, prepare

drive = prepare(Drive.load("drives/example.npz"))      # from the release, see the README
print(len(drive), "images,", len(key_images(drive)), "key images,", round(drive.distance[-1]), "m")
image = drive.image(100)          # 320 x 512 x 3, red, green, blue
depth = drive.true_depth(100)     # 320 x 512, metres from the lidar, 0 where it has no point
```

## Axes and units

| | x | y | z |
|---|---|---|---|
| **Vehicle** | forward | left | up |
| **Camera** | right in the image | down in the image | forward, along the optical axis |
| **Fixed axes** | level, any heading | level, left of x | up, against gravity |

- Lengths are in metres, times in seconds and angles in degrees. Pixels count from the upper left corner, and the middle of the first pixel lies at (0.5, 0.5).
- The origin of the vehicle axes can be any point that is fixed to the body, for example `base_link`. It should lie in the middle between the left and the right wheels.
- An attitude is a 3 x 3 matrix `R` that turns vehicle axes into fixed axes, `v_fixed = R @ v_vehicle`. When the nose points up, `R[2, 0]` is positive. After a turn to the left, `R[1, 0]` has grown.
- The path of the vehicle and the true path have fixed axes of their own. They do not need the same start or the same heading.
- `n` is the number of images. All arrays with `n` rows belong to the moments of the images.

## Fields that the method needs

| Field | Shape, type | Unit | Meaning |
|---|---|---|---|
| `J` | bytes, `uint8` | | All images as JPEG, one after the other. Each has 512 x 320 pixels, no lens distortion, and a quality of 90 or more. Grey images are fine. |
| `Jo` | `n + 1`, `int64` | bytes | Image `i` is `J[Jo[i]:Jo[i + 1]]`. |
| `K` | 3 x 3 | pixels | Lens matrix of these images: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`. |
| `Tc` | 4 x 4 | m | Pose of the camera on the vehicle, `x_vehicle = Tc @ x_camera`. |
| `t` | `n` | s | Time of every image. |
| `Rv` | `n` x 3 x 3 | | Attitude from the inertial unit, vehicle axes to fixed axes. |
| `pv` | `n` x 3 | m | Own path: place of the vehicle origin from the wheels and `Rv`. |
| `top` | one number | m | Height of the vehicle origin above the ground on which the wheels stand. Negative if the origin lies below the ground. |
| `track` | one number | m | From the middle of the vehicle to the middle of a wheel or a track. This is **half** of the track width. |

`Rv` and `pv` have to come from the past only, as on a vehicle. No satellites, no lidar and no smoothing over later data.

- `Rv`: turn rates of the gyroscope, added up. Take the offset of the gyroscope from the last time the vehicle stood still. Pull the attitude slowly towards gravity, so that roll and pitch do not run away.
- `pv`: speed of the wheels along the x axis of the vehicle, added up with the attitude, `p += v * dt * Rv[:, 0]`. Leave the distance as the wheels count it. Slip stays in it, and the size of the wheels is corrected later with `wheel_scale`.

There should be at least one image per 0.5 m driven. The drives of the paper have five or ten images per second. The method takes one image every 0.5 m, and the direction of travel is measured with images about 1 m apart.

## Numbers of the vehicle

| Field | Default | Meaning |
|---|---|---|
| `mounting_angle` | see below | Degrees. On a flat road, the vehicle moves along a line that points up by this angle in the vehicle axes of the file. It is 0 if x and y of these axes lie in the plane of a flat road. |
| `wheel_scale` | 1 | Distance counted by the wheels divided by the true distance, on firm ground. |
| `legs` | false | True for a walking robot. `pv` then comes from its legs, which also measure motion sideways and up. |

A file of an own recording should always state `mounting_angle`, also when it is 0. The prepared drives of the paper do not have this field. For them, the numbers come from the table in [`treadmap/data_sets.py`](../treadmap/data_sets.py), which is searched by the beginning of the name (`blue_`, `go_`, `tail_` and so on). For FoMo and TAIL, the table also replaces `top`, because the height was measured again. The table is never used for a file that states `mounting_angle`.

## Truth, for training and evaluation only

A recording without lidar has none of these fields. The method never reads them.

| Field | Shape, type | Unit | Meaning |
|---|---|---|---|
| `Rb` | `n` x 3 x 3 | | True attitude, vehicle axes to fixed axes. |
| `pg` | `n` x 3 | m | True path of the vehicle origin. |
| `Si` | points, `uint32` | | Pixels in which the lidar has a point, `row * 512 + column`, image after image. |
| `Sd` | points, `float16` | m | Depth in these pixels, along the optical axis (not along the ray). |
| `So` | `n + 1`, `int64` | | Points of image `i`: `Si[So[i]:So[i + 1]]` and `Sd[So[i]:So[i + 1]]`. |
| `bad` | `n`, `bool` | | Images where the true path is known to be wrong. Optional. |
| `pn` | `n` x 3 | m | Positions of the satellites. Optional, used only to find places where `pg` is wrong. Leave it out if the place has to stay private. |

`prepare()` looks for more places where the true path cannot be trusted: its turn differs from the inertial unit by more than 4 degrees over ten images, or its length differs from the wheels and from the satellites by more than 15 %. The carrying ground is not judged beyond such a place.

The prepared drives hold some more fields that are not read: `Qt` and `Qv` (poses of the camera on `pg` and `pv`, they follow from the fields above), `speed` (m/s from the wheels), `still` (the recording begins with the vehicle standing), `rig` and `mount` (corrections of the pose between lidar and camera that are already contained in `Tc`, `Si` and `Sd`), and `seen_under` (a check of the walking robot).

## What happens to a drive before it is used

`Drive.load()` gives the drive as it is stored. `motion.prepare()` makes it ready in five steps:

1. The vehicle axes are turned by `mounting_angle`, and the driven distance is divided by `wheel_scale`. On a flat road, x now points along the way.
2. Images about 1 m apart are matched. Together with the driven distance and the attitude, the matches give the **direction of travel** at every image, in degrees up and left of the x axis. On soft ground this is not straight ahead: the vehicle rides nose up or slides to the side.
3. The same matches check the gyroscope. When the attitude turns away by more than 0.2 degrees per metre for 8 m, the drift is taken out from there on, and the direction of travel is solved again. Otherwise nothing is changed. On the test drives of the paper, this happens on four drives, for 2 to 15 % of their images. At night the check hardly helps, because few points can be matched. With an offset of 0.5 degrees per metre, it brings the error of the turn over 3 m from 1.8 down to 0.3 to 0.7 degrees by day, but it leaves the 1.8 degrees on the night drive of the test.
4. The own path is laid along the direction of travel, `p += d * R @ e(up, left)`.
5. If there is a true path, doubtful places are marked.

Steps 2 and 3 take up to a minute for a long drive. If the gyroscope works, the direction can be kept and given back later. The images are then not matched again, and the check is left out:

```python
import numpy as np

np.save("example_direction.npy", drive.direction)                  # n x 2, degrees up and left
drive = prepare(Drive.load("drives/example.npz"), np.load("example_direction.npy"))
```

For the paper, the directions were solved before the camera poses got their last correction. Solved again from the prepared files, they differ by about 0.05 degrees on average. This changes the height errors of the test drive `tail_c` by 0.1 to 0.2 cm. The old directions are in the file `directions.zip` of the release. `scripts/run.py --directions directions/` takes them, and `prepare(drive, direction, check_gyroscope=True)` does the same in Python with the check, as in the paper.

## The result file

`scripts/run.py` writes one file per drive, `<name>.npz`, with `m` key images. There is one key image after every 0.5 m driven.

| Field | Shape, type | Meaning |
|---|---|---|
| `keys` | `m`, `int64` | Numbers of the key images in the drive. |
| `D` | `m` x 320 x 512, `float16` | Depth of the ground that is seen, in metres along the optical axis. |
| `lc` | `m`, `float32` | Natural logarithm of the depth of the ground that carries over `D`, one number for the whole image. The ground that carries is `D[i] * np.exp(lc[i])`. |
| `eS`, `eC` | `m`, `float32` | Natural logarithms of the expected relative errors of the ground that is seen and of the ground that carries. |
| `size` | `m`, `float32` | Natural logarithm of the metres per unit of the trunk. |
| `share` | `m`, `float32` | Share of the weights that were trained off road, 0.35 on unknown ground to 1 on known ground. |
| `log_odds` | `m x ways x places`, `float32` | Only with `--vehicle`. Log odds that the vehicle cannot stand at a place on a way in front of it, from the traversability head. By default, the ways are 13 arcs with curvatures from -0.072 to 0.072 per metre. |
| `footprint_seen` | `m x ways x places`, `float32` | Only with `--vehicle`. Share of the footprint of the vehicle that lies in the newest depth map. |
| `front` | `places`, `float64` | Only with `--vehicle`. Distance from the camera to the front of the vehicle at every place, metres along the way. |

`scripts/evaluate.py` needs only `keys` and `D`, so every other method can be judged in the same way. Without `lc`, its ground is used as both grounds.

## Make a file from an own recording

The [field recording guide](field_recording/README.md) says what to record and how to calibrate. ROS 1 and ROS 2 recordings are converted by a script:

```bash
python scripts/prepare/rosbag.py A1/ A2/ B1/ --calibration calibration.yaml --output drives/
```

For anything else, write the fields yourself, as below. Step 6 is worth doing in both cases.

**1. Images.** Take out the distortion and bring every image to 512 x 320 pixels. Change the lens matrix in the same way.

```python
import cv2
import numpy as np


def small_image(image, lens, distortion):
    """Image of 512 x 320 pixels without distortion, and its lens matrix."""
    height, width = image.shape[:2]
    scale = max(512 / width, 320 / height)
    size = round(width * scale), round(height * scale)
    left, above = (size[0] - 512) // 2, round(0.8 * (size[1] - 320))    # cuts away more sky than ground
    image = cv2.undistort(image, lens, distortion)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)[above:above + 320, left:left + 512]
    K = np.diag([size[0] / width, size[1] / height, 1]) @ lens
    K[:2, 2] -= [left, above]
    return image, K
```

**2. Pose of the camera.** A camera 0.4 m in front of the origin and 0.6 m above it, which looks straight ahead and level, has

```python
Tc = np.array([[0.0, 0, 1, 0.4], [-1, 0, 0, 0], [0, -1, 0, 0.6], [0, 0, 0, 1]])
```

The columns of its upper left part are the x, y and z axis of the camera in vehicle axes. An error of 0.3 degrees in the pitch moves the ground 6 m ahead by 3 cm.

**3. Height, track, wheels, mounting angle.** Measure them once on firm and level ground.

- `top` and `track` with a tape measure, at the usual tyre pressure and load.
- `wheel_scale` on a straight line along a tape measure: distance counted by the wheels divided by the distance on the tape.
- `mounting_angle` is 0 if the vehicle axes are defined on a level floor: z points against gravity while the vehicle stands there, and `Rv` and `Tc` belong to these axes. If the axes come from a drawing, drive on a firm, level road and let the images measure the angle:

```python
from treadmap.direction import match_drive, single_directions

road = Drive.load("drives/road.npz")          # written with mounting_angle = 0
up, left = np.median(single_directions(road, match_drive(road)), 0)
```

`up` is the mounting angle. `left` should be close to 0 on a straight drive. If it is not, the camera looks a little to the side and `Tc` has to be turned. On four drives of the paper, this way agrees with the lidar path within 0.1 degrees. With the wide lens of FoMo (105 degrees) it was up to 1 degree off, so prefer the level floor.

**4. Lidar depth**, if there is a lidar. Find the true path by scan matching. Lay the scans of about one second before and after the image together with it, take out the points on the vehicle itself, and draw the rest into the image. Remove points behind nearer ones, for example everything that is more than 10 % deeper than the nearest point within three pixels. Then add for every image:

```python
pixels = np.flatnonzero(depth)                # depth: 320 x 512, metres, 0 where there is no point
Si.append(pixels.astype(np.uint32))
Sd.append(depth.ravel()[pixels].astype(np.float16))
So.append(So[-1] + len(pixels))               # So begins with 0
```

**5. Write the file.** Use `np.savez`, not `np.savez_compressed`. The images and the lidar depth then stay on the disk and are read when they are needed.

```python
jpeg = [cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel() for image in images]    # blue, green, red
np.savez(
    "drives/my_drive.npz",
    J=np.concatenate(jpeg), Jo=np.r_[0, np.cumsum([len(x) for x in jpeg])],
    K=K, Tc=Tc, t=t, Rv=Rv, pv=pv,
    top=0.35, track=0.29, mounting_angle=0.0, wheel_scale=1.02,
)
```

**6. Check it.** Draw the places where the wheels stand later into an image:

```python
from treadmap.contact import contact_places

drive = prepare(Drive.load("drives/my_drive.npz"))
keys = key_images(drive)
image = drive.image(keys[20])
for _, x, y, _ in contact_places(drive, keys)[20]:
    cv2.circle(image, (round((x + 1) * 256), round((y + 1) * 160)), 2, (255, 60, 0), -1)
cv2.imwrite("check.png", image[..., ::-1])
```

The dots have to follow the two tracks that the wheels leave in later images. If they float above the ground or sink into it, `top` or the pitch in `Tc` is wrong. If they all lie to one side, look at the yaw in `Tc`. If they bend away more and more, the attitude turns the wrong way or too much.

## The prepared drives of the paper

| Data set | Names | Vehicle | Camera above the ground | Horizontal view |
|---|---|---|---|---|
| FoMo | `<route>_<date and time>`, routes `blue`, `green`, `magenta`, `orange`, `red`, `yellow` | Warthog on wheels or tracks | 0.9 to 1.0 m | 105 degrees |
| RELLIS-3D | `rellis_00000` to `rellis_00004` | Warthog | 1.0 m | 38 degrees |
| GO | `go_a` to `go_h` and `go_lot` (winter), `go_s_a` to `go_s_e` and `go_s_lot` (spring) | Warthog | 1.0 m | 71 degrees |
| BotanicGarden | `scout_<recording>_gray` | Scout | 1.1 m | 73 degrees |
| TAIL | `tail_a`, `tail_b`, `tail_c`, `tail_cal` | Scout Mini | 0.5 m | 53 degrees |
| CitrusFarm | `jackal_02`, `jackal_04`, `jackal_06` | Jackal | 0.3 m | 101 degrees |
| GrandTour | `walker_<mission>` | ANYmal | 0.7 m | 94 degrees |

The scripts in [`scripts/prepare/`](../scripts/prepare/README.md) make these files from the public data sets, one script for each data set of the test. For CitrusFarm and GrandTour there is no script yet. Keep the names, because the numbers of the vehicles are found by them. The licence of a data set also covers the files that are made from it.

### The depth of RELLIS-3D

RELLIS-3D offers finished depth maps (`pylon_camera_node_depth`). The prepared drives do not use them. These maps come from a stereo network, were pulled to the lidar afterwards, and are filled almost everywhere, also in the sky. An evaluation on them would compare one network with another. [`rellis.py`](../scripts/prepare/rellis.py) draws the points of the Ouster lidar from the recordings into the images instead, by the same rule as for GO and TAIL:

- All sweeps within 1.05 s of an image are used, of each the 60 degrees towards which the camera looks. Every point is placed at its own time on the released path of the lidar.
- The beams point 0.288 degrees lower than published, and the camera sits 6.0 cm lower on the lidar. Pairs of images give the distance of the ground without the lidar. With the published pose, the lidar puts the ground 2.5 to 3.1 % farther away than they do, with the two corrections 0.3 to 0.7 %. The corrections were solved on the sequences 00000 and 00002, which are not in the test.
- The nearest point of a pixel counts. It is left out if another point within three pixels is more than 10 % nearer.

About a third of the pixels has a depth then, between 32 and 40 % in the five sequences. Nothing is filled in.

| The script needs | Download from the [page of the data set](https://github.com/unmannedlab/RELLIS-3D) |
|---|---|
| `Rellis-3D/<sequence>/pylon_camera_node/` | `Rellis_3D_pylon_camera_node.zip`, 11 GB |
| `Rellis-3D/<sequence>/times*.txt` and `poses*.txt` | `Rellis_3D_lidar_poses_20261224b.zip` |
| `Rellis-3D/<sequence>/transforms.yaml` | `Rellis_3D_cam2lidar_20261224c.zip` |
| `calib_20261224c.yaml` | `Rellis_3D_multi_sensor_calibration_20261224c.zip` |
| `bags/<sequence>_20210224.zip` | "Full-stack Merged data" of the sequence, 14 to 28 GB |

The recordings can stay packed. They also hold the wheels and the inertial unit. A drive contains the images that are annotated in the data set, which are about every second one. The script knows their numbers, so neither the annotations nor the depth maps are needed.
