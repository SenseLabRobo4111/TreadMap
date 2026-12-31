# 网络怎么接入，AGX Orin 上怎么加速

[English](NETWORKS.md)

## 1. 数据怎么走

```
相机图像 + 镜头参数 ┐
惯导               ├─→ eye 节点 ─→ 网络进程 ─→ eye 节点 ─→ /eye/ways ─→ planner ─→ guard ─→ 底盘
履带速度           ┘   整理输入      只算深度      算每条路的代价                选路      急停保护
```

| 部分 | 文件 | 做什么 |
|---|---|---|
| eye 节点 | `treadmap_robot/eye_node.py`、`eye.py` | 收传感器，算车自己走的路，每走 0.25 米取一张图交给网络 |
| **网络进程** | **`treadmap_robot/nets/server.py`** | **三个网络都在这里，一个类对应一个网络** |
| planner | `treadmap_robot/planner_node.py`、`planner.py` | 比较各条路的代价，选一条 |
| guard | `treadmap_robot/guard_node.py`、`guard.py` | 唯一能给底盘发指令的程序，有问题就停车 |

- **平时不用自己启动网络。** 运行 `ros2 run treadmap_robot drives` 时，程序会自动加载这一次要用的那个。
- 每个网络是单独的进程，用自己的 Python 环境，和 ROS 互不影响。
- 先单独试三个网络能不能用：`ros2 run treadmap_robot check --networks`，应该看到三个 OK。

## 2. 每个网络收什么、给什么

| | 内容 | 形状和单位 |
|---|---|---|
| 收 | `image` 图像，RGB | 320 × 512 × 3，0 到 255 |
| 收 | `K` 镜头参数，已换算到这个图像大小 | 3 × 3，像素 |
| 收 | `camera` 相机在车上的位置和朝向 | 4 × 4，米 |
| 收 | `attitude`、`place` 车现在的朝向和位置 | 3 × 3 和 3，米 |
| 给 | **`depth` 每个像素前方多远** | **320 × 512，米** |
| 给 | `sinkage` 预计车会陷多深 | 米，没有就给 0 |

| 网络 | 类 | 特别的地方 |
|---|---|---|
| TreadMap | `TreadMapNet` | 一次只算一张新图，记得以前的图。多一个输出 `judge`：车能不能站在某个位置 |
| Pi3X | `Pi3XNet` | 每次重算最近 12 张图 |
| MapAnything | `MapAnythingNet` | 每次重算最近 12 张图 |

Pi3X 和 MapAnything 没有“能不能走”这个输出，planner 用固定规则判断：坡太陡、坎太高、东西太高就算走不通。TreadMap 对每个位置给出走不通的概率，planner 拿这个风险和绕路的代价比，和论文一样（`networks.yaml` 里的 `cost: risk`）。

## 3. 在哪里设置

`src/treadmap_robot/config/networks.yaml`，每个网络一段：

```yaml
pi3x:
  python: ${ROBOT}/envs/networks/bin/python    # 用哪个 Python
  code: ["${ROBOT}/third_party/Pi3"]           # 网络代码在哪里
  weights: ${MODELS}/pi3x                      # 模型文件在哪里
  memory: 9.5                                  # 最多用多少 GB 显存
```

照 [guide/NAVIGATION.zh.md](../guide/NAVIGATION.zh.md) 第 1 节装好，这里就不用改。

## 4. 想换成自己加速过的版本

只改 `nets/server.py` 里对应的那个类，其他文件都不用动。这三个函数的名字和返回值不能变：

```python
def reset(self): ...              # 新的一次开始，清空记忆
def add(self, m): ...             # 收一张新图，m 里是第 2 节的那些内容
def __call__(self): ...           # 返回 (depth, sinkage)，depth 是 320 x 512，单位米
```

**换完一定要和原版对一遍：** 同一段图像，两个版本的深度差（中位数）不能超过 1%。超过了就不是论文里的网络，结果不能用。下面这条命令会自动对比一个网络，用的是一段公开数据里的 13 张图：

```bash
ros2 run treadmap_robot check --networks pi3x      # 或 treadmap、mapanything
```

- 参考结果是用全精度算的，所以现在已经打开的 16 位计算本身就有 0.3% 到 0.6% 的差别。
- TreadMap 多一个函数 `judge(m)`。它在单独的线程里跑，和 `add` 同时进行，换成更快的版本时要允许这一点。

## 5. 在 AGX Orin 上跑

> 下面的安装和加速步骤是按官方资料整理的，**还没有在 Orin 上实测过。** 遇到问题请在 GitHub 上提 issue。

### 5.1 安装，和普通电脑不一样的地方

需要 JetPack 6（Ubuntu 22.04，Python 3.10，CUDA 12.6）。第 1 节里装 PyTorch 的那一行换成：

```bash
envs/networks/bin/pip install "numpy<2" nvidia-cudss-cu12==0.7.1.6
envs/networks/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
envs/networks/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"      # 必须显示 True
```

- 如果提示找不到 `libcudss.so.0`：先 `find envs -name "libcudss.so*"` 找到它在哪个文件夹，再把这个文件夹加进 `LD_LIBRARY_PATH`。
- 装完 MapAnything 以后再运行一次最后那一行。如果变成 False，说明 PyTorch 被换成了没有 CUDA 的版本，把 PyTorch 那一行重装一遍。

- **每个终端都要先 `source env.sh`，启动相机和雷达驱动的终端也要。** 不然图像和点云会丢一半：我们测到相机从每秒 30 帧掉到 15 帧，雷达从 10 帧掉到 5 帧。

### 5.2 大概多快

| 网络 | RTX 4090 每张图（实测） | AGX Orin 每张图（**估计，没实测**） |
|---|---|---|
| **TreadMap** | 0.15 秒 | 1 秒左右 |
| MapAnything | 0.41 秒 | 2 到 3.5 秒 |
| Pi3X | 0.49 秒 | 2.5 到 4 秒 |

估计的依据：Orin 的 16 位算力大约是 4090 的八分之一，内存带宽大约是五分之一。装好后先跑 `check --networks`，**以实际时间为准。** 每张图超过 1.5 秒会显示 TOO SLOW（用了第 5.4 节的设置后是 4.8 秒）。MapAnything 第一次启动时需要联网。

### 5.3 加速，按这个顺序来

1. **先开满性能**，这一步最省事：
   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```
   要用额定功率够的电源，风扇开到最大。开机后要重新执行。
2. **关掉桌面、RViz 和录屏**，一次只加载一个网络（程序本来就是这样）。
3. **16 位计算已经打开了**，不用改。
4. **`torch.compile`**：在类的 `__init__` 最后，把图像编码器和主干编译一下。输入大小固定，只在第一次慢几分钟。改动最小，先试这个。
5. **TensorRT（FP16）**：只转图像编码器（DINOv2 ViT-L，输入固定 322 × 518），其他部分留在 PyTorch。收益最大：[这篇论文](https://arxiv.org/abs/2610.27199)里，同样用 ViT-L 的深度网络转完后，在 AGX Orin 上一张图（518 × 770）只要 85 毫秒。也最容易出错：同一篇论文发现，直接导出 `scaled_dot_product_attention` 会得到错误的结果，要改写成 `softmax(q·s·kᵀ)·v` 再导出。转完必须做第 4 节的对比。

**不要做的：** 降低分辨率、减少图像张数、用 INT8。这会改变精度，就不是论文里的网络了。

### 5.4 Orin 上要改的设置

**三个网络必须用同一套**，27 次跑完之前不要再动。打开 `config/robot.yaml`，把文件最后三行前面的 `#` 去掉：

```yaml
instead:
  eye: {longest_computing: 8.0, stream_waiting: 1}
  planner: {speed: 0.25}
```

再把 `config/sites.yaml` 里的 `seconds` 改成 400，因为车开得慢，每次要更久。

| 设置 | 普通电脑 | Orin |
|---|---|---|
| `planner: speed` 车速 | 0.45 | **0.25** |
| `eye: longest_computing` 一张图算多久算超时（秒） | 2.5 | **8.0** |
| `eye: stream_waiting` 最多几张图排队等 TreadMap | 3 | **1** |
| `seconds` 一次最多跑多久 | 见文件 | **400** |

网络算得慢时，车离上一次结果超过 1 米就减速，到 1.5 米停下来等，新结果一到自己继续开。万一没停住，guard 会在 2.5 米处把车停下，不会盲开。所以慢的网络会走走停停，这也是要比较的内容，不用特意避免。

### 5.5 还是太慢

用一台带 RTX 显卡的笔记本，放在车上或用网线连着。网络、planner 和 guard 都在笔记本上跑，Orin 只负责传感器和底盘驱动。这种方式不用做任何加速。
