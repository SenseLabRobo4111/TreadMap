"""Constants of the trunk, the rulers, the memory of the size and the local correction.

The released weights belong to these values. What the own motion of the vehicle needs stands where it is used: in
motion.py, direction.py, gyro.py and contact.py.

A "height" is the height of the camera above the ground under the wheels. Many limits are given in
heights, so that a low and a high vehicle look at the same part of their pictures.
"Sizes" are logarithms of metres per unit of the trunk, so a difference of 0.01 is one percent.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """See the head of this file."""

    # Images
    image_size: tuple[int, int] = (320, 512)  # rows and columns of the input image
    trunk_size: tuple[int, int] = (322, 518)  # rows and columns of the image inside the trunk
    patch: int = 14  # pixels of the trunk image along one side of a patch

    # Trunk
    first_layers: int = 21  # layers of the first part, every image passes them once
    all_layers: int = 36  # layers of both parts together
    pose_layers: tuple[int, ...] = (1, 9, 17, 25, 33)  # layers after which the relative poses enter
    memory_images: int = 11  # earlier images that the first part looks back at
    window: int = 8  # newest images that the second part joins
    unit_steps: float = 6.0  # unit of the trunk: this many times the middle step between two images
    unit_min: float = 0.3  # smallest unit of the trunk, in heights
    unit_first: float = 3.3  # unit of the trunk for the first image of a drive, in heights
    max_log_depth: float = 15.0  # upper limit of the log depth that the trunk returns
    max_depth: float = 500.0  # upper limit of the depth maps, in metres

    # Share of the weights trained off road
    share_min: float = 0.35  # share on unknown ground
    share_middle: float = 0.988  # nearness to the training images at which the share is half way up
    share_width: float = 0.0012  # width of the rise of the share over the nearness
    share_neighbours: int = 5  # training images that the nearness is averaged over
    share_keep: float = 0.9  # part of the old value in the running mean of the nearness
    share_step: float = 0.03  # the weights are mixed again when the share has moved further than this

    # Earlier images that the new one is compared with
    look_back: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13)  # how far back, in steps
    look_back_step: float = 0.5556  # length of one step, in heights
    look_back_slack: float = 0.3  # an image may be off by this part of the wanted distance
    kept_images: int = 26  # images whose features, path and picture are kept

    # Path ruler
    feature_size: tuple[int, int] = (160, 256)  # rows and columns of the feature maps
    feature_channels: int = 48  # channels of the feature maps
    rough_step: float = 0.04  # step between two of the 25 sizes in the first round
    fine_step: float = 0.012  # step between two of the 25 sizes in the later rounds
    size_steps: int = 12  # sizes on either side of the present one
    tilt_step: float = 0.2  # step between two of the 5 tilts, in degrees
    tilt_steps: int = 2  # tilts on either side of zero
    rounds: tuple[tuple[int, int], ...] = ((0, 1020), (1, 2550), (1, 2550))  # rough (0) or fine (1) sizes, places
    places_near: float = 1.2  # nearest places that are compared, in heights
    places_far: float = 14.0  # farthest places that are compared, in heights
    places_high: float = 2.5  # highest places above the ground that are compared, in heights
    places_min: int = 200  # fewer places than this give no reading
    peak_width: int = 3  # sizes on either side of the best one that the reading is averaged over

    # Standing plane
    plane_down: float = 0.02  # smallest slope of a ray towards the ground that still meets the plane
    plane_limit: float = 14.0  # farthest distance of the plane that is used at all, in heights
    plane_near: float = 5.5  # patches up to this distance give the reading of the plane, in heights
    ground_far: float = 12.0  # patches up to this distance count as ground, in heights
    ground_min: int = 30  # with fewer patches of ground, all patches count
    horizon: float = 20.0  # distance of the first guess where the plane is farther away, in heights
    reading_limit: float = 0.8  # largest reading of the plane
    reading_min: int = 4  # fewest patches for a reading of the plane

    # Touched places
    touched_images: int = 13  # images back in which a touched place may lie
    touched_min: int = 4  # with fewer touched places there is no reading

    # Memory of the size
    links: tuple[int, ...] = (1, 2, 3, 5, 7)  # images back whose pictures link two windows
    link_every: int = 4  # every n-th row and column of the pictures is compared
    path_trust: float = -2.5  # log expected error below which the path centres the local correction
    path_agree: float = 0.35  # largest difference to the memory for the same purpose

    # Local correction
    field_size: tuple[int, int] = (40, 64)  # rows and columns of the grid of fields
    field_step: float = 0.02  # step between two of the 17 sizes of a field
    field_steps: int = 8  # sizes on either side of the present one
    field_split: int = 6  # images from this many steps back on count as far
    field_limit: float = 0.25  # largest correction of the log depth

    @property
    def patches(self) -> tuple[int, int]:
        """Rows and columns of the patches of the trunk."""
        return self.trunk_size[0] // self.patch, self.trunk_size[1] // self.patch
