# Files of the project page

The page is static. To look at it on your own computer, run `python -m http.server` in the folder `docs` and open the address that it prints.

| File | Content | Made from | Licence |
|---|---|---|---|
| `clips/hero.mp4`, `clips/hero_poster.webp`, `clips/hero.webp` | 60 m through fresh snow, its still picture, and the same clip for the README | FoMo, blue route, 30 January 2025 | CC BY 4.0 |
| `clips/grow_gravel.mp4` | gravel road in summer | FoMo, blue route, 26 June 2025 | CC BY 4.0 |
| `clips/grow_night.mp4` | road at night. The ground is drawn about twice as bright as in the camera image | FoMo, blue route, 3 November 2025 | CC BY 4.0 |
| `clips/grow_grass.mp4` | muddy grass track with puddles | RELLIS-3D, sequence 00001 | CC BY-NC-SA 3.0 |
| `clips/grow_forest.mp4` | forest path in spring | GO | CC BY-NC-SA 3.0 |
| `clips/grow_park.mp4` | stone path in a park, grey images | BotanicGarden, sequence 1005_00 | for academic purposes |
| `clips/grow_beach.mp4` | sand beach | TAIL | GPLv3, commercial use on request |
| `clips/slip.mp4`, `clips/slip_narrow.mp4` | the ground of TreadMap, Pi3X and MapAnything with changed wheel data, side by side and one above the other for phones | GO, 24 January 2025 | CC BY-NC-SA 3.0 |
| `clips/two_grounds.mp4` | the ground that is seen and the ground that carries, drawn into the camera image | FoMo, blue route, 30 January 2025 | CC BY 4.0 |
| `clips/own.mp4`, `figures/own_route.webp` | the ground of our own drives. The vehicle is drawn from the 3D model of its maker (AgileX, BSD licence) at its true place, in the long view larger than it is | our own recordings, 28 December 2026 | CC BY-NC 4.0 |
| `clips/race_fresh.mp4`, `clips/race_fresh.webp`, `clips/race_slope.mp4`, `clips/race_forest.mp4`, `clips/race_sand.mp4`, `clips/planner.mp4` | four separate drives in the simulator, drawn in one scene. The second file is the same clip for the README. The last one follows the vehicle with TreadMap on four grounds and shows the decisions of the planner | our simulation, rendered with Blender. Models, textures and skies of [Poly Haven](https://polyhaven.com/) and [ambientCG](https://ambientcg.com/) (CC0), vehicle of [Clearpath Robotics](https://github.com/clearpathrobotics/clearpath_common) (BSD) | CC BY-NC 4.0 |
| `figures/decide.webp` | the ways of the planner with their risk on a photograph | GO, 23 January 2025 | CC BY-NC-SA 3.0 |
| `figures/own_vehicle.webp` | figure of the paper on our own vehicle | our own recordings, 28 December 2026 | CC BY-NC 4.0 |
| `figures/overview.webp` | overview of the method, a figure of the paper | FoMo, blue route, 30 January 2025 | CC BY 4.0 |
| `figures/see.webp`, `figures/check.webp`, `figures/remember.webp` | three parts of the overview without its formulas | FoMo, blue route, 30 January 2025 for the first and 10 March 2025 for the third. The second is a drawing | CC BY 4.0 |
| `results.json` | numbers of the main table and of the tests with four faults. The page shows a part of the main table | our results | CC BY-NC 4.0 |
| `preview.jpg` | picture for shared links, 570 m of fresh snow | FoMo, blue route, 30 January 2025 | CC BY 4.0 |
| `icon.svg` | icon of the page | | BSD 3-Clause |
| `logos/nuc.webp`, `logos/thu.webp`, `logos/uga.webp`, `logos/pku.webp`, `logos/bitzh.webp`, `logos/senselab.webp`, `logos/infinity.webp` | logos of the universities, the lab and the company of the authors | the universities, the lab and the company | trademarks of their owners, not under the licences of this repository |

The still picture of a small clip is `grow_<name>_poster.webp`. The still pictures of the last clips have the name of their clip and the ending `.webp`. They have the origin and the licence of their clip.

## Data sets behind the pictures

All pictures and clips were changed by us: the photographs were cut and coloured, and networks turned them into 3D views. The licence of the data set also covers them.

| Data set | Authors | Licence |
|---|---|---|
| [FoMo](https://fomo.norlab.ulaval.ca/) | [Boxan et al. 2026](https://doi.org/10.1177/02783649261491481) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D) | [Jiang et al. 2021](https://doi.org/10.1109/ICRA48506.2021.9561251) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| [GO, the Great Outdoors](https://unmannedlab.github.io/the-great-outdoors-dataset/) | [Jiang et al. 2026](https://doi.org/10.1109/IV66570.2026.11623979) | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| [BotanicGarden](https://github.com/robot-pesg/BotanicGarden) | [Liu et al. 2024](https://doi.org/10.1109/LRA.2024.3359548) | [for academic purposes](https://github.com/robot-pesg/BotanicGarden) |
| [TAIL](https://tailrobot.github.io/) | [Yao et al. 2024](https://doi.org/10.1109/LRA.2024.3407411) | [GPLv3](https://www.gnu.org/licenses/gpl-3.0.html), commercial use [on request](https://tailrobot.github.io/) |

## What the clips show

**The races.** Every clip shows one course of the test with the complete drives of four networks. They are four separate drives from the same stored start, drawn in one scene. The vehicle with TreadMap is solid, the others are half transparent until their drive ends. The ruts are only drawn, with one depth for every kind of ground. The courses are chosen to show where the networks differ, and the table on the page counts all 200 drives.

**The growing scenes.** They join the depth maps of the network on the recorded images, laid on the true path of the vehicle and coloured from the camera images. The true path comes from the lidar, by scan matching. A place appears when a depth map has seen it from nearby, within 8 m in the large clip and within 13 m in the small ones. Places that never come nearer than 8 m appear with their nearest look. A place appears with the height and colour of the finished map, to which later images have added. For a clear view, only points that other depth maps confirm are kept, trees are cut 4 to 7 m above the ground, and things between the viewer and the vehicle fade out. Light grey gaps are places without a usable measurement. The large clip starts with the ground of the first images, runs 9 times faster than the drive and ends with a view over the whole piece.

**The slip.** The wheel data of the recording were changed: on 3 m of every 12 m, the wheels turn twice as far as the vehicle moves. The orange pieces of the path mark them. The filter of TreadMap has met such slips in its training, and the rivals run as released. The thin dark net is the true ground from the lidar. The numbers are the mean height errors over the whole 43 m of road, not over the picture that is shown. Heights are true to scale. Small holes are closed in the same way for all.

**The two grounds.** Both nets reach from about 2 to 10 m ahead. The clip shows every recorded image, and the nets come from the newest image that the network has worked on, one after every 0.5 m. They are not smoothed over time. Their cross lines stand at full metres of the way. Only the brightness of the camera images is evened out, with a running mean over 9 images. The orange dots show where the vehicle stands later, from its true path. The clip runs about 3 times faster than the drive.
