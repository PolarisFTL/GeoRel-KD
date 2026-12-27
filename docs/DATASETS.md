# Data preparation

Download [CAD-ADD and HazyDet](../README.md#dataset-downloads) from Baidu Netdisk (extraction code `tl12`). Use each dataset under its original terms.

After extraction, check for `data/cad_add/annotations/` or `data/hazydet/annotations/`. Pass the corresponding dataset root as `--data-root`.

## Original sources

| Dataset | Source and scope | COCO category IDs | Input |
|---|---|---|---|
| CAD-ADD | [Author download page](https://github.com/KIKYOUWY/TDRE#datasets), Transport and Real Transport subsets | 1 bus, 2 car, 3 truck | 512 × 512 |
| HazyDet | [Author downloads](https://github.com/GrokCV/HazyDet#hazydet), including the 200 real haze images | 0 car, 1 truck, 2 bus | 800 × 800 |
| MS-AWD | MS-AWD extends UAV-MATO with eight synthetic weather conditions. See [Shen et al., cited as ref. 47](https://doi.org/10.1109/TITS.2025.3642410). | 1 car, 2 truck | 512 × 512 |

To generate MS-AWD, obtain the original six-band images and annotations from the dataset authors.

## Prepare the roots

Skip this step when using the prepared archives. For the original sources, run the commands from the repository root. The first two commands create small annotation views with paths relative to the output directory. Keep each source and its view on the same drive and preserve their relative locations. The last command generates the actual 512-pixel PNG images. Use new output locations.

```bash
python scripts/prepare_detection_data.py --dataset cad_add --data-root sources/cad --output-dir data/cad_add
python scripts/prepare_detection_data.py --dataset hazydet --data-root sources/haze --output-dir data/hazydet
python scripts/synthesize_ms_awd.py --data-root sources/multispectral --output-dir data/ms_awd
```

Use the resulting output directory as `--data-root` for feature extraction, training and evaluation. To build just one band, add e.g. `--band Red_Edge` to the last command.

```text
data/
  cad_add/annotations/{train,val,clear,foggy,dusty,lowlight,real}.json
  hazydet/annotations/{train,val,synthetic,real200}.json
  ms_awd/<band>/
    images/<condition>/<scene>.png
    annotations/{train,val,Clear,Fog-Light,Fog-Medium,Fog-Heavy,Rain-Light,Rain-Medium,Rain-Heavy,FogRain-Medium,FogRain-Heavy}.json
```

Each JSON uses COCO `images`, `annotations` and `categories`. Use distinct integer image and annotation IDs within each split and pixel boxes `[x, y, width, height]` at stored resolution. Every image record needs `id`, `width`, `height` and `file_name`. Filenames are relative to the dataset root for CAD-ADD and HazyDet and to the **band directory** for MS-AWD. A class index in the network starts at zero. Convert external IDs by class name. For the specified class orders, CAD-ADD and MS-AWD subtract one for training and add it back at evaluation. HazyDet uses the IDs directly. Only clean training views enter the teacher bank.

## CAD-ADD

In `sources/cad`, retain `Transport Detection/{Clear,Foggy,Dusty,Lowlight}/{train,test}/*.jpg` and `Transport Detection/Labels/{train,test}/*.xml`. Keep the real images at `Real Transport Detection/images/*.jpg` and their XML files under `Real Transport Detection`. Each image and its XML must have the same normalized stem, e.g. `transport_train_000001`. Use the dataset authors' filename normalization tool for older archives if needed.

The 3,000 training scenes are partitioned by the [300 held-out source IDs](cad_val_ids.txt). Each training image stores the clear path as `file_name` and a `weather_views` mapping with keys `clear`, `foggy`, `dusty` and `lowlight`. Each view shares its source annotation. One weather is sampled per scene per epoch. The validation JSON points to the clear view with all four paired paths. The training and validation sets have 51,792 and 5,211 boxes per condition, respectively.

Read numeric XML corners without a one-pixel shift, clip to the tile boundaries [0, 512] and retain positive visible area. Compute width and height by subtraction. Each of four paired tests has 700 images and 14,511 boxes. Real has 2,477 images and 32,605 boxes. Mean4 and Mean5 give equal weight to each split.

## HazyDet

For each `s` in `train`, `val`, `test`, put `<s>_coco.json` and `hazy_images/` in `sources/haze/<s>/`. Place the paired clear training images in `sources/haze/train/images/`. Use `sources/haze/real_world/{test_real.json,test/}` for the real subset. An additional nested directory of the same split name is also accepted. Preserve original image sizes in the GT. Training records point `file_name` to the hazy view and `clear_file_name` to its clean counterpart.

Train and validation contain 8,000 / 1,000 images and 264,551 / 34,560 boxes. Synthetic test contains 2,000 images with 65,322 boxes. Real evaluation uses 200 images with 5,541 boxes. The raw real annotations include a zero-area car in `00685.jpg` and a car outside the frame in `00695.jpg`. The converter excludes boxes without positive visible area in the real split. Compute the mean over the two split APs.

## MS-AWD

Supply native 1600 × 1300 files with four-digit stems and the original `.JPG` extension under each named directory. The decoder uses the encoded pixel type. Each band needs its own normalized four-corner text annotations.

| Output band | Native directory | Label subdirectory |
|---|---|---|
| RGB | RGB | labels |
| Blue | Blue | BLUE_labels |
| Green | Green | labels |
| Red | Red | labels |
| Red_Edge | Red Edge | Red Edge_labels |
| Near_Infrared | Near Infrared | Near Infrared_labels |

The [protocol](../georel_kd/weather/protocol.yaml) selects the same 427 source IDs across bands. Each band has 299 clear training views, 64 clear validation views and 64 test scenes under each of nine conditions. Use an independent detector for each band. For vehicle detection the converter keeps source IDs 0 (car) and 2 (truck), excludes 1 (bicycle), and converts the band-specific polygons to horizontal bounding boxes via their normalized extrema. It rounds normalized center coordinates and side lengths to six decimals before conversion to 512-pixel COCO coordinates.

The [fixed parameters](../georel_kd/weather/parameters.yaml) implement these steps.

1. Work in relative digital numbers, with approximate sRGB linearization for RGB. Apply a spatial transmission field for fog, a veil and short droplet mask for rain, and fog followed by rain for the two combined conditions. The synthetic coefficients are uncalibrated.
2. Align only weather fields. For 251 of 320 test scene-to-band pairs the saved matrix maps RGB fields into the band geometry. A null entry selects independently sampled fields with the same weather parameters for the other 69 pairs.
3. Quantize back to native precision before exporting. The archived RGB detector inputs use a power of 2.2 and a shared image-wide range across all channels. This export can reduce visually apparent haze. The five 16-bit bands use fixed per-band bounds instead. Resize with area interpolation to 512 × 512. The loader converts single-channel images to three repeated channels.
4. Keep test weather fixed. Training uses online AWDD on clear scenes. Average AP across nine conditions per band and then across six bands.

## Evaluation

Evaluate COCO bounding boxes at one scale, with `maxDets=[1,10,100]`. Use the native detector postprocessor without test-time augmentation, external NMS or an extra confidence threshold. Compute AP within a split before averaging. The optional `--archive-format` mode follows historical prediction serialization conventions and may change rounding or which predictions are retained. Label that mode in reports.

