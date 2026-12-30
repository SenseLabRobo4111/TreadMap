# source env.sh          in EVERY terminal, also in the ones that start the drivers of the robot
# ROBOT: this folder. MODELS: the weights of the networks. TREADMAP_LOG: everything that is written during the drives.
export ROBOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODELS="${MODELS:-$(dirname "$ROBOT")/models}"
export TREADMAP_LOG="${TREADMAP_LOG:-$HOME/treadmap_drives}"
source /opt/ros/humble/setup.bash
[ -f "$ROBOT/install/setup.bash" ] && source "$ROBOT/install/setup.bash"
# Raw images and lidar scans are larger than what ROS 2 passes on safely by itself. Without the next two lines half of
# them get lost when the computer is busy (measured), and the robot stops again and again.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$ROBOT/src/treadmap_robot/config/fastdds.xml"
