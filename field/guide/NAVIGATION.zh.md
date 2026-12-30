# 自主行驶：现场指南

小型履带机器人从起点标记出发，经过几个途中点，自己开到目标旗。三个网络轮流当它的"眼睛"，其他一切不变。**共 27 次：3 个网络 x 3 个场地 x 3 条路线。**

**三条规则：** 只有当人按住按钮时机器人才会动。每次停车之后：松开，看清楚，再按下。机器人自带的遥控器永远优先，请一直拿在另一只手里。

## 1. 安装 INSTALL（只做一次，需要联网）

电脑：Ubuntu 22.04 加 ROS 2 Humble，NVIDIA 显卡 12 GB 以上，驱动 570 以上，空闲磁盘 40 GB。打开一个新终端，进入本仓库的文件夹：

```
sudo apt install git g++ python3-venv python3-pytest python3-colcon-common-extensions python3-scipy \
     python3-opencv python3-yaml ros-humble-joy ros-humble-rosbag2-storage-mcap
bash field/models/get_models.sh                          # 下载网络权重到 models/
cd field/robot
git clone https://github.com/yyfz/Pi3 third_party/Pi3
git -C third_party/Pi3 checkout a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99
python3 -m venv envs/networks                      # 三个网络共用一个环境
envs/networks/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
envs/networks/bin/pip install scipy "git+https://github.com/facebookresearch/map-anything.git@b9e220cd778b8559e8a868a553bc6890e684ae94"
./setup.sh                                         # 编译 ROS 2 包，并提示还缺什么
source env.sh
ros2 run treadmap_robot check --networks           # 每个网络加载一次，应显示三个 OK
```

然后在 `src/treadmap_robot/config/robot.yaml` 里填好带 **ASK** 的行，最重要的是底盘接收指令的话题名。想在室内不接机器人和网络先练习：每个终端执行 `export TREADMAP_SIM=/tmp/sim TREADMAP_TEST_NET=truth`，并用 `ros2 run treadmap_robot simrobot` 代替机器人。

## 2. 需要连接什么

- 机器人，驱动全部启动：中间相机、惯导、底盘、激光雷达。**启动驱动的终端也要先执行 `source env.sh`。** 否则相机图像和雷达点云会丢失，机器人会不停地停车。
- 我们的电脑放在机器人上，或者**用网线**连接。相同的 ROS domain，相同的时钟。无线网络太慢。
- 游戏手柄（USB）接在我们的电脑上。没有手柄就用键盘，按住空格键。
- 磁盘：每次约 10 GB，全部约 300 GB。另备目标旗、起点标记、卷尺、直尺、备用电池。

## 3. 怎样启动

```
ros2 launch treadmap_robot robot.launch.py    # 终端 1：守护程序和手柄，全天运行
ros2 run treadmap_robot check                 # 终端 2：每一行都必须是 OK（HINT 没关系）
ros2 run treadmap_robot test_drive            # 不用网络，以 0.2 m/s 走 5 米，用于检查
ros2 run treadmap_robot teach                 # 每条路线一次：用遥控器开一遍
ros2 run treadmap_robot drives --plan         # 只做一次，九条路线全部示教之后：生成列表
ros2 run treadmap_robot drives                # 一次一次地行驶
ros2 run treadmap_robot report                # 晚上看结果
```

没有手柄时：`robot.launch.py keyboard:=true`，并在终端 3 运行 `ros2 run treadmap_robot button --keyboard`。

**示教路线。** 每个场地只有**一个起点标记、一个方向**，A、B、C 三条路线都从这里出发。请在地上标出两条履带的位置：起点偏 3 度，20 米后就差 1 米。用遥控器把路线开一遍，前 4 米直行。机器人停住时按回车就存下一个点。**每 6 到 10 米才设一个点，最好让两点之间的直线被东西挡住**，这样网络必须自己找路。全长 20 到 40 米。最后一个点就是终点，旗子插在那里。

## 4. 每天第一次行驶前的十项检查

第 1 到 5 项：把机器人架起来，让履带悬空。第 2 到 5 项和第 7 项使用 `test_drive`。

1. **机器人的急停**：用遥控器慢速行驶，按下急停，履带必须立刻停住。如果不停，今天到此为止。
2. **遥控器优先**：按住按钮，然后用遥控器接管，履带必须听遥控器的。
3. **按钮**：按住，履带转动；松开，立刻停止。
4. **突然断开**：按住按钮，在终端 1 按 Ctrl+C 结束程序。履带必须在一秒内停下。这一项检查的是底盘本身。如果还在转，绝对不要行驶。
5. **方向**：用 `test_drive --curve 0.4`（向左）时，右侧履带转得更快。
6. `check` 每一行都是 OK。最重要的两行：*only the guard*（只有守护程序向机器人发指令），*lens*（镜头参数与标定一致）。
7. **雷达停车**：机器人放在地上，正前方 2 米处放一个 50 厘米以上高的箱子，按住按钮。它必须自己在箱子前约半米处停下。
8. **相机和雷达**干净、固定牢靠，标定之后没有移动过。
9. **走廊**：路线两侧各 3 米以内没有人、没有水、没有坎。
10. **完整试跑一次**：在最容易的场地，一人手持遥控器。结束时选择不计入。

## 5. 一次行驶

1. 屏幕显示网络、路线和目标旗的位置。把机器人放在起点标记上，**两条履带都对准标记**。软地面请稍微往旁边挪，走新的地面，旗子也往同一侧挪同样的距离。
2. 按回车。网络开始加载（最多一分钟），录制开始。屏幕出现 READY 之前，**谁也不要碰机器人**。
3. 按住按钮。机器人先**直行 4 米**，然后一个点一个点地自己找路。
4. 人走在旁边，相距 2 米，绝不站在前面。只有当机器人、人或植物有危险时才接管。不要帮它。
5. 到达、10 秒没有前进、或者你已经彻底接管时，按回车。
6. **马上一起**回答问题：是否到达、碰撞次数、是否卡住、接管次数、离旗子多少米、左右履带下陷深度。其余的数据程序会自己记录。

| 词 | 含义 |
|---|---|
| arrived 到达 | 离旗子不超过 1.5 米，全程没有任何帮助 |
| hit 碰撞 | 碰到不会让开的东西：石头、树干、箱子。草和细枝不算 |
| stuck 卡住 | 履带在转或应该转，但 10 秒没有前进 |
| taken over 接管 | 用过遥控器或用手帮过，哪怕只有一次 |
| does not count 不计入 | 只有外部原因才可以：电池、标记放错、有人挡路。**机器人自己开得不好，一定要计入** |

从第一次到最后一次行驶，不要改任何设置。

## 6. 出问题时怎么办

守护程序的终端和 `stops.csv` 会写明停车原因。

| 显示的内容 | 怎么做 |
|---|---|
| let go of the button, look, and press it again | 照做：松开，看清楚，再按。每次停车后都这样 |
| waits for the network（`drives` 的屏幕） | 不用做任何事。网络慢，机器人会等它算完再自己继续。请一直按住按钮 |
| the network does not answer | 等 5 秒。如果不恢复，按回车结束这次行驶，回答问题，查看 `network_*.log` |
| 反复出现 no images / no data from ... | 启动驱动的终端里执行过 `source env.sh` 吗？线松了吗？运行 `check` |
| something is solid close in front | 雷达看到了障碍物。先看清楚。如果真的过不去，这次行驶结束：未到达 |
| the robot is tilted too much | 用手或遥控器把它扶回来，这次行驶结束 |
| the robot has left its corridor | 这次行驶结束：未到达 |
| another program sends commands | 关掉另一个程序，它的名字写在后面 |
| nobody listens to the command topic | 底盘驱动没开，或者 `robot.yaml` 里 `command` 的话题名不对 |
| lens NOT the calibrated one | 把相机重新设成 640 x 480 |
| 我们的电脑死机 | 机器人会自己停住。重新启动，`drives` 会从同一次行驶继续 |
| 电量低于 25 % | 在下一次行驶之前换电池，不要在同一条路线的几次之间换 |

**遇到危险，按这个顺序：** 松开按钮，用遥控器接管，按机器人的急停。

**文件。** 全部在 `~/treadmap_drives`，每次行驶一个文件夹，每天晚上拷贝。不要手动修改 `results.csv`，写错了就在备注里说明。卫星定位（GPS、RTK）只存在每次行驶的 `gnss` 文件夹里。如果定位数据要留在你们那里，拷贝时去掉这个文件夹即可。旁边的 `track_local.csv` 只有相对起点的米数。
