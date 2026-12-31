# How the networks are connected, and how to make them faster on an AGX Orin

[中文](NETWORKS.zh.md)

## 1. The way of the data

```
images + lens   ┐
inertial unit   ├─→ eye node ─→ process of the network ─→ eye node ─→ /eye/ways ─→ planner ─→ guard ─→ chassis
track speed     ┘   prepares      computes the depth     cost of the ways         chooses     safety
```

| Part | File | What it does |
|---|---|---|
| eye node | `treadmap_robot/eye_node.py`, `eye.py` | takes the sensors, computes the own path, hands an image to the network every 0.25 m |
| **process of the network** | **`treadmap_robot/nets/server.py`** | **all three networks are here, one class each** |
| planner | `treadmap_robot/planner_node.py`, `planner.py` | compares the ways and chooses one |
| guard | `treadmap_robot/guard_node.py`, `guard.py` | the only program that may send commands to the chassis, stops when something is wrong |

- **Nobody has to start a network by hand.** `ros2 run treadmap_robot drives` loads the one that is next.
- Every network is a process of its own with its own Python, apart from ROS.
- Try the three networks alone first: `ros2 run treadmap_robot check --networks` should show OK three times.

## 2. What a network gets and gives

| | Content | Shape and unit |
|---|---|---|
| in | `image`, RGB | 320 x 512 x 3, 0 to 255 |
| in | `K`, the lens for this image size | 3 x 3, pixels |
| in | `camera`, its pose on the vehicle | 4 x 4, metres |
| in | `attitude`, `place`, where the vehicle is now | 3 x 3 and 3, metres |
| out | **`depth`, how far every pixel is ahead** | **320 x 512, metres** |
| out | `sinkage`, how deep the tracks will sink | metres, 0 if the network has none |

| Network | Class | Special |
|---|---|---|
| TreadMap | `TreadMapNet` | computes one new image at a time and remembers the earlier ones. One more output, `judge`: can the vehicle stand at a place |
| Pi3X | `Pi3XNet` | computes the last 12 images again every time |
| MapAnything | `MapAnythingNet` | computes the last 12 images again every time |

Pi3X and MapAnything have no output for "can the vehicle pass". For them the planner uses fixed rules: too steep, step too high, something too tall. TreadMap gives a probability for every place, and the planner weighs this risk against the detour, as in the paper (`cost: risk` in `networks.yaml`).

## 3. Where it is set

`src/treadmap_robot/config/networks.yaml`, one block per network:

```yaml
pi3x:
  python: ${ROBOT}/envs/networks/bin/python    # which Python
  code: ["${ROBOT}/third_party/Pi3"]           # where its code is
  weights: ${MODELS}/pi3x                      # where its weights are
  memory: 9.5                                  # most memory of the card in GB
```

Nothing has to be changed after the steps in section 1 of [guide/NAVIGATION.md](../guide/NAVIGATION.md).

## 4. Putting in a faster version of your own

Change only the class in `nets/server.py`, no other file. Names and results of these three functions must stay:

```python
def reset(self): ...              # a new drive begins, forget everything
def add(self, m): ...             # one new image, m holds what section 2 lists
def __call__(self): ...           # returns (depth, sinkage), depth is 320 x 512 in metres
```

**Always compare it with the original:** on the same images, the median difference of the depth must stay below 1 %. Otherwise it is not the network of the paper any more, and the result cannot be used. This does it for one network, on 13 images of a public drive:

```bash
ros2 run treadmap_robot check --networks pi3x      # or treadmap, or mapanything
```

- The reference was computed with full precision, so the 16-bit computing that is on already gives 0.3 to 0.6 %.
- TreadMap has a fourth function, `judge(m)`. It runs in a thread of its own while `add` computes the next image, so a faster version must allow that.

## 5. On an AGX Orin

> These steps follow the official pages. **They have not been tried on an Orin yet.** Please open an issue if something fails.

### 5.1 What is different when installing

JetPack 6 is needed (Ubuntu 22.04, Python 3.10, CUDA 12.6). In section 1 of the guide, replace the line for PyTorch by:

```bash
envs/networks/bin/pip install "numpy<2" nvidia-cudss-cu12==0.7.1.6
envs/networks/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
envs/networks/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"      # must say True
```

- If `libcudss.so.0` is missing: find its folder with `find envs -name "libcudss.so*"` and add it to `LD_LIBRARY_PATH`.
- Run the last line again after MapAnything is installed. If it says False now, PyTorch was replaced by a version without CUDA. Install the line for PyTorch once more.

- **Every terminal needs `source env.sh` first, also the ones that start the drivers of camera and lidar.** Otherwise half of the images and scans get lost: we measured 15 instead of 30 images and 5 instead of 10 scans per second.

### 5.2 About how fast

| Network | RTX 4090, per image (measured) | AGX Orin, per image (**estimated, not measured**) |
|---|---|---|
| **TreadMap** | 0.15 s | about 1 s |
| MapAnything | 0.41 s | 2 to 3.5 s |
| Pi3X | 0.49 s | 2.5 to 4 s |

The estimate comes from the hardware: the Orin has about an eighth of the 16-bit speed and a fifth of the memory bandwidth of a 4090. Run `check --networks` first, **the times that it shows are the ones that count.** It says TOO SLOW above 1.5 s per image, or above 4.8 s with the settings of section 5.4. MapAnything needs the internet at its very first start.

### 5.3 Making it faster, in this order

1. **Full power**, the easiest step:
   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```
   Use a power supply that is strong enough and the fan at full speed. Repeat this after every start of the computer.
2. **Close the desktop, RViz and screen recorders.** Only one network is loaded at a time, the program does this by itself.
3. **16-bit computing is on already.** Nothing to do.
4. **`torch.compile`:** compile the image encoder and the backbone at the end of `__init__` of the class. The size of the input never changes, so only the first start takes some minutes. The smallest change, try it first.
5. **TensorRT with FP16:** convert only the image encoder (DINOv2 ViT-L, input always 322 x 518) and leave the rest in PyTorch. The largest gain: in [this paper](https://arxiv.org/abs/2610.27199), a depth network that also uses ViT-L needs only 85 ms per image (518 x 770) on an AGX Orin after the conversion. Also the easiest to get wrong: the same paper found that exporting `scaled_dot_product_attention` as it is gives wrong results, and that writing it as `softmax(q s k^T) v` before the export repairs it. The comparison of section 4 is a must.

**Do not** lower the resolution, take fewer images or use INT8. This changes the accuracy, and it is not the network of the paper any more.

### 5.4 Settings for the Orin

**The same for all three networks**, and no change before the 27 drives are done. At the end of `config/robot.yaml`, take the `#` away from three lines:

```yaml
instead:
  eye: {longest_computing: 8.0, stream_waiting: 1}
  planner: {speed: 0.25}
```

In `config/sites.yaml`, set `seconds: 400`, because the drives take longer.

| Setting | Desktop card | Orin |
|---|---|---|
| `planner: speed` | 0.45 | **0.25** |
| `eye: longest_computing`, seconds for one image | 2.5 | **8.0** |
| `eye: stream_waiting`, images that may wait for TreadMap | 3 | **1** |
| `seconds` for one drive | as in the file | **400** |

When a network is slow, the robot drives slower from 1.0 m after the last finished image, waits at 1.5 m for a new result and goes on by itself. If that fails, the guard stops it at 2.5 m. It never drives blind. A slow network therefore drives in stops and starts. That is a part of the comparison and needs no remedy.

### 5.5 Still too slow

Take a laptop with an RTX card, on the robot or beside it with a network cable. Networks, planner and guard run on the laptop, the Orin only runs the sensors and the chassis. Nothing has to be made faster then.
