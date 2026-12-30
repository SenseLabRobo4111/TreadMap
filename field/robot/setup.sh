#!/bin/bash
# Once on the computer of the robot (Ubuntu 22.04 with ROS 2 Humble): builds the package and says what is missing. It installs nothing by itself.
cd "$(dirname "${BASH_SOURCE[0]}")" && source env.sh; bad=0
need() { if eval "$2" > /dev/null 2>&1; then echo "OK     $1"; else echo "CHECK  $1: $3"; bad=1; fi; }
need "ROS 2 Humble" '[ "$ROS_DISTRO" = humble ]' "install ROS 2 Humble"
need "colcon" 'command -v colcon' "sudo apt install python3-colcon-common-extensions"
need "gamepad" '[ -d /opt/ros/humble/share/joy ]' "sudo apt install ros-humble-joy"
need "recording as mcap" '[ -d /opt/ros/humble/share/rosbag2_storage_mcap ]' "sudo apt install ros-humble-rosbag2-storage-mcap"
need "Python packages" 'python3 -c "import numpy, scipy, cv2, yaml"' "sudo apt install python3-numpy python3-scipy python3-opencv python3-yaml"
need "compiler" 'command -v g++' "sudo apt install g++   (works without it, but slower)"
need "graphics card" '[ -e /etc/nv_tegra_release ] || nvidia-smi' "driver of the card (on a Jetson: JetPack)"
colcon build --base-paths src 2>&1 | grep -E "Finished|Failed|rror"; source env.sh
need "tests" '(cd src/treadmap_robot && python3 -m pytest -q -p no:cacheprovider test)' "cd src/treadmap_robot && python3 -m pytest test"
python3 - <<'P' || bad=1
import os; from treadmap_robot.nets.client import network_settings; from treadmap_robot.settings import config_file; f = config_file("networks.yaml"); bad = 0
for n in ("treadmap", "pi3x", "mapanything"):
    s = network_settings(f, n); m = [s[k] for k in ("python", "weights", "pi3x") if k in s and not os.path.exists(s[k])]+[c for c in s["code"] if not os.path.exists(c)]; bad += bool(m); print("OK    " if not m else "CHECK ", n, "is there" if not m else "not there: "+", ".join(m)+"   (see INSTALL in the guide)")
raise SystemExit(bool(bad))
P
[ $bad = 0 ] && echo "everything is there" || echo "look at the lines with CHECK"
