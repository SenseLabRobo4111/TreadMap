# Licence of the weights and results

The weights of TreadMap (`treadmap.safetensors`) and the results that are published with them, such as depth maps and tables of errors, have the licence **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.

- Text of the licence: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>
- In short: you may copy, change and share them if you name the source, link to the licence, say what you have changed, and do not use them commercially. Only the full text is binding.

The code has another licence, BSD 3-Clause, see [LICENSE](LICENSE).

## Where the weights come from

The weights start from **Pi3X**, a network of the π³ family by Wang et al. ([code](https://github.com/yyfz/Pi3), [weights](https://huggingface.co/yyfz233/Pi3X)). Its weights have the licence CC BY-NC 4.0, so ours have it as well.

What we changed: layers 19 to 36 of the decoder, the blocks that take in the poses there, and the head for the depth were trained further with off-road recordings. `treadmap.safetensors` holds only the difference to the released weights. It is of no use without them, and they are not part of this repository. The file also holds networks of our own: the path ruler, the local correction, the filters of the memory and the traversability head. For the choice of the share it holds one vector of numbers for each of 3,000 training images, from which no image can be seen.

## Data of the training

| Data set | Authors | Licence |
|---|---|---|
| [FoMo](https://fomo.norlab.ulaval.ca/) | [Boxan et al. 2026](https://doi.org/10.1177/02783649261491481) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [CitrusFarm](https://ucr-robotics.github.io/Citrus-Farm-Dataset/) | [Teng et al. 2023](https://doi.org/10.1007/978-3-031-47969-4_44) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [GrandTour](https://grand-tour.leggedrobotics.com/) | [Tuna et al. 2026](https://doi.org/10.1177/02783649261480737) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

Drives, pictures and 3D views that were made from the recordings of a data set keep the licence of this data set. This also holds for the pictures on the project page, see [docs/assets](docs/assets/README.md).
