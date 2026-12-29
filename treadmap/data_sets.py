"""Numbers of the vehicles in the public data sets.

A few numbers of a vehicle are measured once, on firm ground. A drive file can state them itself (fields
`mounting_angle`, `wheel_scale`, `top`, `track` and `legs`, see docs/DATA.md). Files of own recordings should do so.
The prepared drives of the paper have no `mounting_angle`. For them, the table below gives what is missing. It is
found by the beginning of the name of the drive.

No angle and no wheel scale was measured on a test drive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Vehicle:
    """What has to be known about a vehicle besides the lens and the place of the camera.

    mounting_angle  degrees. On a flat road, the vehicle moves along a line that points up by this angle in the
                    vehicle axes of the file. In other words, these axes look down by this angle.
    wheel_scale     distance counted by the wheels divided by the true distance, on firm ground.
    origin_height   metres from the ground up to the origin of the vehicle axes. None: as stored in the file.
    half_track      metres from the middle of the vehicle to the middle of a wheel. None: as stored in the file.
    legs            True for a walking robot. Its legs measure the whole motion, also sideways and up.
    """

    mounting_angle: float = 0.0
    wheel_scale: float = 1.0
    origin_height: float | None = None
    half_track: float | None = None
    legs: bool = False


FOMO = r"(blue|green|magenta|orange|red|yellow)_"

VEHICLES: tuple[tuple[str, Vehicle], ...] = (
    # FoMo, Warthog. On tracks from January to March 2025, on wheels in the other months. Angle and scale come from
    # the roads of the training drives. The height was measured with the two eyes of the stereo camera on the road of
    # nine days, each within 1 cm. The calibration of the data set gives 1.114 m for both.
    (FOMO + r"2025-0[123]-", Vehicle(0.25, 1.003, origin_height=1.190, half_track=0.55)),
    (FOMO + r"20\d\d-\d\d-", Vehicle(0.55, 1.040, origin_height=1.097, half_track=0.55)),
    # RELLIS-3D, Warthog. The angle comes from the validation drives 00000 and 00002. The size of the wheels comes
    # from the same two drives and is already in the prepared files.
    (r"rellis_", Vehicle(1.38, 1.0, half_track=0.55)),
    # GO, Warthog. From one drive on a gravel lot in each year, first spring 2024, then winter 2025.
    (r"go_s_", Vehicle(0.47, 1.043)),
    (r"go_", Vehicle(-0.48, 1.107)),
    # BotanicGarden, AgileX Scout. Published values.
    (r"scout_", Vehicle(0.0, 1.0)),
    # TAIL, AgileX Scout Mini on wheels. From the validation drive, the height from the sand beside its wheels.
    (r"tail_", Vehicle(0.54, 1.047, origin_height=-0.109)),
    # CitrusFarm, Jackal. From the training drives.
    (r"jackal_", Vehicle(-0.62, 1.122)),
    # GrandTour, ANYmal, a walking robot.
    (r"walker_", Vehicle(0.0, 1.0, legs=True)),
)


def vehicle_of(name: str) -> Vehicle:
    """Numbers of the vehicle that made the drive `name`. A name that is not in the table gets neutral numbers."""
    for pattern, vehicle in VEHICLES:
        if re.match(pattern, name):
            return vehicle
    return Vehicle()
