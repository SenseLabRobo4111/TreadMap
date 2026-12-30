"""TreadMap: streaming 3D reconstruction of off-road ground from one camera, the wheels and the inertial unit.

    from treadmap import TreadMap
    model = TreadMap.from_pretrained("treadmap.safetensors")

Words of the code and their usual names:

    size            metric scale, as the logarithm of the metres per unit of the trunk
    picture         map of the log depth that the trunk draws of an image, still without a scale
    ruler           a source of the scale: the driven path, the touched places or the standing plane
    seen, carries   the surface in the image, and the ground below it on which the wheels stand
    gap             log of the depth of the ground that carries over the depth of the ground that is seen
    share           mixing weight of two sets of weights of the trunk, 0 is Pi3X as released, 1 is trained off road
    look            descriptor of an image. Its distance to those of the training images sets the share
    window, link    the newest eight images, and the change of the scale from one window to the next
    key image       keyframe, one after every 0.5 m driven
    own, true       from the wheels and the inertial unit (odometry), and from the lidar (ground truth)
    head            traversability head: tells which ways a vehicle of a given size can drive
    way, place      a path in front of the vehicle, and one of the places on it where the vehicle would stand

The drive files have short names such as J, Tc and Rv. docs/DATA.md explains them, and drive.py gives them long names.
"""

from importlib import import_module

__version__ = "1.1.0"

# Loaded when they are used, so that reading and preparing drives needs neither torch nor Pi3X.
_PLACES = {
    "Config": "config",
    "Drive": "drive",
    "Ground": "stream",
    "TreadMap": "stream",
    "VehicleSize": "traversability",
    "Ways": "traversability",
    "run_drive": "pipeline",
}
__all__ = list(_PLACES)


def __getattr__(name: str):
    if name in _PLACES:
        return getattr(import_module(f"{__name__}.{_PLACES[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
