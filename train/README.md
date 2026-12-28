# Training

TreadMap runs with the released weights. They were also tested with a vehicle and in places that are not in the training. The scripts in this folder are for those who want to repeat the training or to change it. They use the networks of the package. Only the training data, the losses and the settings are here.

## Steps

| Step | Command | What learns | Updates | Time | Card | Validation |
|---|---|---|---|---|---|---|
| 1 | `trunk.py window` | Layers 19 to 36 and the heads of Pi3X. The network sees all twelve images of a clip at once. 60 % of the change is kept. | 3,000 | 1.3 to 2 h | 12.2 GB | 3.1 cm |
| 2 | `trunk.py four` | The second part of the trunk and the head for the depth, now as a stream with windows of four images. The local correction learns with them. | 1,500 | 35 to 60 min | 10.7 GB | 2.9 cm |
| 3 | `trunk.py eight` | The same with windows of eight images, as the method uses them. | 1,000 | 40 to 50 min | 11.3 GB | 2.9 cm |
| 4 | `path_ruler.py` | The path ruler, on the pictures of the finished trunk. | 1,500 | 20 min | 8.3 GB | 10 % |
| 5 | `memory.py record` | Nothing. It writes what the rulers say on two pieces of every drive. | | 1 h | 6.4 GB | |
| 6 | `memory.py fit` | The three filters of the memory, 42 weights each. | 3 x 700 | 10 min | none | 4.0 %, 8.6 % |
| 7 | `trunk.py looks` | Nothing. It writes the looks of the training images, which decide the share of the trained weights. | | 3 min | 3.9 GB | |

**Time and card.** One training takes about four hours on one RTX PRO 6000. The times of steps 1 to 4 come from the runs for the paper, when the card had other work at the same time. The memory was measured with these scripts in short runs, so a card with 16 GB should be enough.

**Validation.** Every script ends with its error on the validation drives. The table shows what it prints for the networks of the release: the height error of a picture after its best size (steps 1 to 3), the error of the size that the path ruler reads (step 4), and the errors of the sizes of both grounds, the one that is seen and the one that carries (step 6).

## Three trainings

The numbers in the paper are means over **three complete trainings** with the seeds 0, 1 and 2. Steps 1 to 4 and step 6 were made three times, each time with other clips and other random numbers. The recordings of step 5 were made once, with the networks of the first training. The released weights are the first training. Their errors differ from the tables by up to 0.1 cm.

```bash
python train/trunk.py window ... --seed 1        # the second training. All other scripts take --seed as well
```

## What is needed

**Drives.** 75 prepared drives with lidar depth, 39 km:

| Data set | Drives | Names | How to make them |
|---|---|---|---|
| FoMo, all routes but the blue one | 32 | `green_`, `magenta_`, `orange_`, `red_`, `yellow_` | [scripts/prepare/fomo.py](../scripts/prepare/README.md) |
| CitrusFarm | 3 | `jackal_` | no script yet, see [docs/DATA.md](../docs/DATA.md) |
| GrandTour | 40 | `walker_` | no script yet, see [docs/DATA.md](../docs/DATA.md) |

Eight more drives are for the validation: `green_2025-08-20`, `magenta_2025-01-30`, `yellow_2025-03-10` and `yellow_2025-11-03` from FoMo, `rellis_00000`, `rellis_00002`, `go_lot` and `tail_cal`. They are never trained on. The scripts find all drives by the beginnings of their names, so the files of the test may lie in the same folder. Other names can be given with `--training` and `--validation`.

Some routes of FoMo share paths with the blue route of the test. All places within 20 m of it are left out of the training. For this, the scripts read the satellite positions of the drives `blue_*`, and nothing else of them.

**Directions of travel.** They are found from the images once, which takes up to a minute for each drive, and are kept in the folder `directions/`.

**Larger images.** Many clips are cut out and enlarged, as if the camera had a narrower lens. The training for the paper had the images of FoMo and GrandTour a second time with 1024 x 640 pixels, so that they stay sharp up to a zoom of 4. Such a folder is given with `--large-images`. It has one file `<name>.npz` for each drive with the fields `J` and `Jo` of [docs/DATA.md](../docs/DATA.md). Without it, the zoom ends at 2.4.

**Disk and main memory.** 70 GB for the drives, 32 GB for the larger images, 4 GB for the weights of all steps. The scripts need about 12 GB of main memory.

**Weights to start from.** Pi3X, which is loaded from Hugging Face or from a folder given with `--pi3x`, and `treadmap.safetensors`. Steps 2 to 4 take the path ruler and the local correction from it.

## All commands

```bash
DRIVES="--drives drives/ --directions directions/ --large-images large_images/"

python train/trunk.py window $DRIVES --output weights/window.pt
python train/trunk.py four $DRIVES --start treadmap.safetensors weights/window.pt --output weights/four.pt
python train/trunk.py eight $DRIVES --start treadmap.safetensors weights/window.pt weights/four.pt --output weights/eight.pt
python train/path_ruler.py $DRIVES --start treadmap.safetensors weights/window.pt weights/eight.pt --output weights/ruler.pt
python train/memory.py record $DRIVES --start weights/window.pt weights/eight.pt weights/ruler.pt --output recordings/
python train/memory.py fit recordings/ --output weights/memory.pt
python train/trunk.py looks $DRIVES --output weights/looks.npz

python scripts/pack_weights.py --pi3x Pi3X/ --states weights/window.pt weights/eight.pt --path-ruler weights/ruler.pt \
    --memory weights/memory.pt --looks weights/looks.npz --out weights/treadmap.safetensors
```

`--start` takes several files. A weight that is in more than one of them comes from the last one. Every script writes only what it has trained. `--updates 20` makes a short trial. The new file `weights/treadmap.safetensors` is used like the released one.

## What a clip looks like

One update of the trunk uses one clip of twelve images, 0.3 to 0.83 camera heights apart. Half of the clips are mirrored. Three of four get another size of the world, between 0.6 and 1.7, and two of three a narrower lens. In one of five clips, the wheels count far too much or too little for a while. One of three clips is blurred and darker or brighter, and most of them get other colours, contrast or noise. The same seed always gives the same clips.

The lidar only teaches the shape of a picture. Its size must not train the trunk, because an error of the size would bend the picture. The rulers and the memory find the size later.

## How far this is the training of the paper

The settings are those of the paper. Three things are different:

- **Start of the two small networks.** For the paper, both had learned before on stored pictures, eight in every update: the path ruler with 3,000 to 6,000 updates and the local correction with 4,500. This part is not here. The commands above take both from `treadmap.safetensors` instead, where they have already finished their training. Without this file, steps 2 and 3 refuse to start, and step 4 begins with random numbers. The latter runs, but we have not trained it to the end.
- **Size for the local correction.** While the trunk learned, a few more small networks guessed the size at which the local correction looks at a picture. They are not part of the method. Here, the path ruler gives this size.
- **Drives of step 1.** Step 1 was made before the last correction of the poses of the lidars and cameras. For FoMo, this correction moved the lidar by 0.5 cm and turned the camera by 0.5 degrees. The scripts in `scripts/prepare` contain it.

The scripts were compared with the programs that trained the released weights:

- On single clips, with 32 bits on the processor, the losses that train the trunk and the path ruler agree in the first five digits. The gradients of the path ruler and of step 1 agree within 0.01 %, those of the trunk in steps 2 and 3 within 0.4 %. The local correction gets another gradient, because it looks at another size.
- The first 100 updates of steps 2 and 3 were repeated with the clips of the second training. The curves of the losses are the same within 3 %.
- With the recordings and the random numbers of the paper, step 6 gives the three released filters again. No weight differs by more than 0.00002.

**A complete training has not been repeated with these scripts.** All of them were run from the first to the last command with few updates, and the packed file was used on a drive.
