# TreadMap

**Contact-aided streaming 3D reconstruction for off-road navigation**

[Project page](https://senselabrobo4111.github.io/TreadMap/) | [Video](https://senselabrobo4111.github.io/TreadMap/#video) | [Drive files](docs/DATA.md) | [Field recording guide](docs/field_recording/README.md) | [Drive a robot with it](field/README.md) | [Training](train/README.md)

TreadMap reconstructs the ground in front of a vehicle in metres, image by image, from one camera, the wheels and an IMU. It checks the scale of every depth map against the driven path, against the points that the wheels have touched since, and against the plane on which they stand, and a scale memory notices when the wheels slip. For every image it returns two depth maps, one of the visible ground and one of the supporting ground on which the wheels stand, and predicts the scale error of each. A traversability head tells a planner how likely every way ahead is blocked for a vehicle of a given size.

![The viewpoint follows the camera through fresh snow between trees, and the driven path, the wheel contacts and the earlier camera poses stay behind it](docs/assets/clips/hero.webp)

*60 m through fresh snow, 7 times faster than the drive. The snow is the finished map of the network on the path from the lidar, the trees and the sky are the camera images. Made from a recording of the [FoMo](https://fomo.norlab.ulaval.ca/) data set ([Boxan et al.](https://doi.org/10.1177/02783649261491481), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).*

## Results

Mean height error of the ground 2 to 12 m ahead, over five public data sets (FoMo, RELLIS-3D, GO, BotanicGarden and TAIL) with 38 test drives and 17 km. Four of the data sets are not in the training. The baselines run with their released code and weights, and those that can use the camera intrinsics and the odometry get them. They give one ground only, and it is used for both. Flat ground is the plane on which the wheels stand, without any network.

| Method | Parameters (billions) | Visible ground (cm) | Supporting ground (cm) |
|---|---|---|---|
| Flat ground |  | 14.3 | 10.7 |
| *Single images with known intrinsics* | | | |
| UniDepthV2 | 0.35 | 175 | 194 |
| Depth Anything 3 | 0.33 | 26.6 | 23.6 |
| MoGe-3 | 1.25 | 54.9 | 50.1 |
| Depth Pro 2 | 0.33 | 26.3 | 24.6 |
| *Streaming networks* | | | |
| LongStream | 1.19 | 26.9 | 31.2 |
| LingBot-Map | 1.16 | 24.5 | 22.1 |
| SURE-Map | 1.21 | 29.5 | 27.3 |
| ABot-Recon | 1.00 | 10.3 | 10.9 |
| Stable3R | 0.95 | 64.3 | 64.5 |
| LingBot-Map 2.0 | 1.16 | 18.4 | 17.4 |
| *Several images and odometry* | | | |
| PTC-Depth | 0.34 | 13.2 | 11.4 |
| MapAnything | 1.23 | 8.2 | 7.4 |
| π⁴ | 0.50 | 9.4 | 8.7 |
| Pi3X | 1.36 | 6.5 | 5.7 |
| **TreadMap** | 0.90 | **3.6** | **4.4** |

The parameters are the weights in the released files, for TreadMap those that run for one image. 1.22 billion are stored, because some layers have two states. The 1.36 billion of Pi3X include 0.30 billion of a depth encoder that is not used here.

TreadMap is the mean of three trainings. The file [docs/assets/results.json](docs/assets/results.json) holds the single data sets and the tests with faulty wheels, gyroscopes and images. All methods ran on recordings, image by image in their order, and not on a vehicle.

## Driving to a goal in a simulator

Drives that reach a goal 30 m away, on 200 new courses with stones and trees or posts. A bank crosses the direct way, or the vehicle climbs a slope. The snow is soft, the tracks sink in and slip. All networks start from the same place with the same images, and their computing time counts. The baselines share one planner with fixed limits. The planner of TreadMap weighs the risk of a way against the detour.

| Method | Old snow | Fresh snow | Packed slope | Deep slope | Forest edge | Sand | All |
|---|---|---|---|---|---|---|---|
| Number of drives | 40 | 40 | 40 | 40 | 20 | 20 | 200 |
| No look-ahead | 5 | 3 | 9 | 2 | 6 | 7 | 32 |
| MapAnything | 22 | 15 | 18 | 16 | 14 | 15 | 100 |
| Pi3X | 25 | 18 | 23 | 17 | 13 | 16 | 112 |
| π⁴ | 24 | 19 | 24 | 20 | 16 | 18 | 121 |
| TreadMap without the head, planner of the baselines | 32 | 19 | 28 | 22 | 16 | 16 | 133 |
| **TreadMap** | **35** | **27** | **29** | **26** | **19** | **17** | **153** |
| True ground, planner of the baselines | 34 | 24 | 35 | 28 | 17 | 16 | 154 |

The lead over the best baseline is 16 points, with a 95 % interval of 10 to 23 from draws of whole courses. This is a simulation. The vehicle has not driven with TreadMap outdoors yet.

![Four networks start from the same place in simulated fresh snow. Three drives end at a tree or a stone, and the one with TreadMap reaches the flag](docs/assets/clips/race_fresh.webp)

*Four separate drives in one scene, TreadMap in blue, Pi3X in green, MapAnything in orange and π⁴ in violet. The course is chosen to show where the networks differ. The clip comes from a first test. The snow was corrected afterwards, and all drives on soft ground in the table were repeated with it.*

## Our own vehicle

Four drives of 274 m in total with a small tracked vehicle on leaves and dry grass, recorded on 28 December 2026. Its camera stands only 0.31 m above the ground. The network was not trained on this vehicle or this place. Mean height error, with the four best baselines for the visible ground:

| Method | Visible ground (cm) | Supporting ground (cm) |
|---|---|---|
| LingBot-Map 2.0 | 5.6 | 5.8 |
| ABot-Recon | 3.9 | 6.2 |
| π⁴ | 3.7 | 7.2 |
| Pi3X | 3.5 | 6.3 |
| **TreadMap** | **3.1** | **5.1** |

![Four complete drives of a small tracked vehicle, close views of the reconstructed ground, and the errors of five methods](docs/assets/figures/own_vehicle.webp)

*The vehicles in the figure are drawn from the 3D model of the maker at their true places, in the long views about twice as large as they are. In the last chart, the data of the tracks are changed so that they turn twice as far as the vehicle moves on 3 m of every 12 m.*

## Installation

```bash
git clone https://github.com/SenseLabRobo4111/TreadMap.git
cd TreadMap
python3 -m venv .venv            # an environment of its own. Many systems refuse to install without one
source .venv/bin/activate        # once in every new terminal
pip install .
```

This needs Python 3.10 or newer and git. On Ubuntu and Debian, `python3 -m venv` also needs the package `python3-venv`. The last line installs PyTorch and the code of Pi3X, from which our backbone is made. The released weights of Pi3X (5.4 GB) are loaded from Hugging Face at the first start. A folder that holds them can be given instead with `--pi3x`.

A graphics card with 10 GB of memory is enough. The processor works as well and takes 4 to 9 s per image. When Pi3X is loaded, it prints that a compiled version of RoPE2D is missing. This is harmless.

## Weights and an example

Three files are in the [release v1.0](https://github.com/SenseLabRobo4111/TreadMap/releases/tag/v1.0) of this repository. Its notes say how to check them.

| File | Size | Content |
|---|---|---|
| `treadmap.safetensors` | 669 MB | the weights of TreadMap. The [release v1.1](https://github.com/SenseLabRobo4111/TreadMap/releases/tag/v1.1) has them once more together with the [traversability head](#where-a-vehicle-can-drive) |
| `example.npz` | 54 MB | a drive of 64 m on a gravel road, cut out of a recording of FoMo |
| `directions.zip` | 0.6 MB | the directions of travel that the paper used for its test drives, see [Evaluation](#evaluation) |

Put the weights into the folder `TreadMap` and the example into a folder `drives` inside it.

## Run it on a prepared drive

A drive is one file with the images, the intrinsics, the driven path of the vehicle and, for the evaluation, the depth of a lidar. [docs/DATA.md](docs/DATA.md) explains it. The scripts in [scripts/prepare](scripts/prepare/README.md) make the drives of the paper from the public data sets.

```bash
python scripts/run.py drives/example.npz --weights treadmap.safetensors --output results/
python scripts/evaluate.py results/ --drives drives/
```

The second line prints the height errors of both grounds. For the example, they are 4.2 cm for the visible ground and 4.7 cm for the supporting ground. The same in Python, with a coloured height map of 20 m of the way at the end:

```python
from treadmap import Drive, TreadMap, heightmap, run_drive
from treadmap.motion import prepare

model = TreadMap.from_pretrained("treadmap.safetensors")
drive = prepare(Drive.load("drives/example.npz"))  # checks the gyroscope, finds the direction of travel
result = run_drive(model, drive)                   # one key image after every 0.5 m driven

result.depth_seen[50]      # 320 x 512, visible ground, metres along the optical axis
result.depth_carries(50)   # supporting ground
result.expected_error[50]  # expected relative error of both, 0.02 means 2 %

frame = heightmap.strip_along_way(drive, start=20, length=20)
heightmap.join_depth_maps(drive, result.keys, result.depth_seen, frame, 20, 40).save_ply("ground.ply")
```

`TreadMap.step` takes one image at a time with everything that the vehicle knows at this moment. Its state never grows. `draw_ground` in [treadmap/pipeline.py](treadmap/pipeline.py) shows how to feed it. The head of [treadmap/\_\_init\_\_.py](treadmap/__init__.py) explains the words that the code uses.

## Run it on your own recording

You need a front camera, the speed of the wheels and an IMU. The method does not use a lidar, it only serves as the ground truth. The [field recording guide](docs/field_recording/README.md) says what to record and how to calibrate. ROS 1 and ROS 2 recordings are turned into drives like this:

```bash
pip install ".[prepare]"
python scripts/prepare/rosbag.py A1/ A2/ --calibration calibration.yaml --output drives/
python scripts/run.py drives/ --weights treadmap.safetensors --output results/
```

The first script also finds the pose of the camera on the vehicle, and for this it needs a lidar in one of the recordings. Without any lidar, measure this pose and write the drive file as shown in [docs/DATA.md](docs/DATA.md#make-a-file-from-an-own-recording).

## Where a vehicle can drive

Since version 1.1, a small head of the network also says where a vehicle of a given size can drive. It looks at the ground, at the image and at what the backbone has computed anyway, and gives for every place on a way in front of the vehicle the log odds that the vehicle cannot stand there. It needs the weights of the [release v1.1](https://github.com/SenseLabRobo4111/TreadMap/releases/tag/v1.1), which are the same as those of v1.0 for everything else:

```bash
python scripts/run.py drives/example.npz --weights treadmap.safetensors --output results/ --vehicle warthog
```

`--vehicle` takes `warthog`, `scout`, `scout_mini` or seven numbers for another vehicle, see `python scripts/run.py --help`. [docs/DATA.md](docs/DATA.md) explains the result.

## On a robot

The folder [field](field/README.md) holds a program for ROS 2 with which a small tracked robot drives to a goal by itself. One planner compares the ways, and TreadMap, Pi3X or MapAnything gives it the ground. With TreadMap, it weighs the risk of a way against the detour, as in the simulator. A guard stops the robot when a person lets go of a button, when something stands close ahead or when a program fails. The folder also says how to install it on an AGX Orin and how to run a comparison in the field. The program runs on a simulated robot, but has not been on a real one yet.

## Evaluation

```bash
python scripts/evaluate.py results/ --drives drives/
```

This prints the height errors of both grounds for every drive and data set, with 95 % intervals, in the way of the paper. Drives without lidar are left out. The numbers differ a little from the paper, for three reasons:

- The released weights are the first of the three trainings, and the paper shows the mean of all three. The errors of a data set differ by up to 0.13 cm.
- `run.py` finds the direction of travel anew. For the paper, it was found before the poses of the cameras got their last correction. `run.py --directions directions/` takes the old directions, which are in `directions.zip`. On the drive `tail_c`, this changes the errors by 0.1 to 0.2 cm.
- The results of single images change a little with the graphics card and the version of PyTorch. The mean error of `tail_c` changes by less than 0.01 cm.

After `pip install ".[test]"`, `python -m pytest` runs the tests. Most of them need neither weights nor data. The head of each test file says which files the others look for.

## Training

The scripts that train the backbone, the path measurement and the scale memory are in [train](train/README.md).

The code uses shorter names than the paper. The trunk is the backbone, the path ruler is the path measurement, the size is the scale, and the ground that carries is the supporting ground.

## Licences

| What | Licence |
|---|---|
| Code | [BSD 3-Clause](LICENSE) |
| Weights and results | [CC BY-NC 4.0](LICENSE-WEIGHTS.md), because the weights start from Pi3X, whose weights have this licence |
| Code of Pi3, installed separately | [BSD 3-Clause](https://github.com/yyfz/Pi3/blob/main/LICENSE), some files under other licences. `pos_embed.py`, which the backbone needs, is under CC BY-NC-SA 4.0 |
| Drives, images and 3D views made from a data set | the licence of this data set, see [scripts/prepare](scripts/prepare/README.md#public-data-sets) |

## Citation

Please cite the paper as given in [CITATION.cff](CITATION.cff). GitHub shows it under "Cite this repository".
