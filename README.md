### 📖 GeoRel-KD: Geometry-Aware Relational Distillation from Vision Foundation Models for Adverse-Weather Aerial Object Detection

![Submitted to IEEE TGRS](https://img.shields.io/badge/IEEE%20TGRS-Submitted-blue)&ensp; [![Datasets](https://img.shields.io/badge/%F0%9F%9A%97%20Datasets-Download-blue)](#dataset-downloads)&ensp; [![Models](https://img.shields.io/badge/%F0%9F%94%A5%20Models-Download-blue)](#student-checkpoints)&ensp; ![visitors](https://visitor-badge.laobi.icu/badge?page_id=PolarisFTL.GeoRel-KD)<br />
Zhaowen Chen<sup>1</sup>, [Tianle Fang](https://polarisftl.github.io/)<sup>2,∗</sup>, Jiaquan Shen<sup>3</sup>, Peng Ren<sup>4</sup>, and [Hong Zhang](https://orcid.org/0000-0002-4766-4221)<sup>1,∗</sup><br />
<sup>1</sup> Fujian Polytechnic Normal University &ensp; <sup>2</sup> Jilin University<br />
<sup>3</sup> Luoyang Normal University &ensp; <sup>4</sup> China University of Petroleum (East China)<br />
<sup>∗</sup> Corresponding authors

---

![GeoRel-KD framework showing weather augmentation, offline anchor construction, and relational distillation](figs/network.png)

_An overview of the proposed GeoRel-KD. (a) AWDD generates or selects adverse-weather views for the student detector. (b) A frozen DINOv3 ViT-S/16 extracts global and local features from clear object crops. GFA combines these features, and GSA retrieves four hard negatives of similar size from other classes. (c) CNE exchanges local features within each same-class pair. RADA then teaches the student how each object relates to its positive anchor and the four negatives. Teacher-Free Inference (TFI) uses only the D-FINE-S student._

#### 😶‍🌫️ Experiments

Can a detector still distinguish a bus from a truck when haze obscures the roof and the cab? We study this question on **CAD-ADD**, **HazyDet**, and **MS-AWD**. Tables II–IV of our manuscript report the following results.

**CAD-ADD** · AP<sub>50</sub> (%) under four synthetic conditions and real adverse weather

| Clear | Foggy | Dusty | Low-light | Real | Mean4 | Mean5 |
|:-----:|:-----:|:-----:|:---------:|:----:|:-----:|:-----:|
| 75.91 | 69.49 | 72.66 | 73.06 | 41.05 | **72.78** | **66.43** |

**HazyDet** · Detection performance (%) on synthetic and real haze

| Split | Images | AP<sub>50</sub> | AP<sub>50:95</sub> |
|:------|-------:|---------------:|------------------:|
| Synthetic | 2,000 | 72.90 | 54.41 |
| Real-world | 200 | 61.73 | **43.05** |

**MS-AWD** · AP<sub>50:95</sub> (%) averaged over nine weather conditions per band

| RGB | Blue | Green | Red | Red Edge | NIR | Mean |
|:---:|:----:|:-----:|:---:|:--------:|:---:|:----:|
| 62.36 | 53.43 | 54.78 | 51.72 | 48.44 | 43.92 | **52.44** |

> **A note on reproduction.** The archived CAD-ADD and MS-AWD runs used different negative construction and selected checkpoints using test scores. The HazyDet checkpoint received additional fine-tuning on real training images. The code here follows the manuscript protocol. We have not reproduced the above results from scratch with this release. Please read the [checkpoint notes](docs/CHECKPOINTS.md) before comparing results.

#### 📢 News

- Download the [CAD-ADD and HazyDet datasets](#dataset-downloads) and [eight student checkpoints](#student-checkpoints).
- We have submitted our paper to *IEEE Transactions on Geoscience and Remote Sensing*.

#### 🔧 Requirements and Installation

> - Python 3.12
> - PyTorch 2.5.1
> - Torchvision 0.20.1
> - NumPy 1.26.4
> - OpenCV 4.10.0.84 (headless)
> - timm 1.0.32

#### 👽 Installation

```bash
# Clone GeoRel-KD
git clone https://github.com/PolarisFTL/GeoRel-KD.git
cd GeoRel-KD

# Create the environment and install the dependencies
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU training, install matching CUDA builds of PyTorch and torchvision before installing [requirements.txt](requirements.txt). On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The commands below use Bash.

<a id="dataset-downloads"></a>

#### 🚗 Datasets

Download CAD-ADD and HazyDet from **Baidu Netdisk**. The extraction code (提取码) for all Baidu links is `tl12`.

| Dataset | Input | Train | Val | Test | Baidu Netdisk |
|:--------|:-----:|------:|----:|:-----|:--------------|
| [CAD-ADD](docs/DATASETS.md#cad-add) | 512 × 512 | 2,700 | 300 | 700 × 4 + 2,477 real | [CAD-ADD.zip](https://pan.baidu.com/s/1ydJsGTxtlhtuZj1u-vSgDA?pwd=tl12) |
| [HazyDet](docs/DATASETS.md#hazydet) | 800 × 800 | 8,000 | 1,000 | 2,000 synthetic + 200 real | [HazyDet.zip](https://pan.baidu.com/s/1pwLD6agnxA6KN22mRZ2bLg?pwd=tl12) |

We count CAD-ADD training scenes once across their four paired views.

Extract CAD-ADD to `data/cad_add/` and HazyDet to `data/hazydet/`. Both archives are ready to use without conversion. See the [dataset guide](docs/DATASETS.md) for the expected layout, original sources and class IDs.

<details>
<summary><b>Prepare the datasets from the original sources</b></summary>

Follow the [dataset guide](docs/DATASETS.md) to arrange the original files. Run the command for your dataset from the repository root.

```bash
# CAD-ADD
python scripts/prepare_detection_data.py --dataset cad_add \
  --data-root sources/cad --output-dir data/cad_add

# HazyDet
python scripts/prepare_detection_data.py --dataset hazydet \
  --data-root sources/haze --output-dir data/hazydet

# MS-AWD
python scripts/synthesize_ms_awd.py \
  --data-root sources/multispectral --output-dir data/ms_awd
```

</details>

<a id="student-checkpoints"></a>

#### 🔥 Student Checkpoints

Choose either mirror for each D-FINE-S checkpoint. Save the file at the path shown below so the evaluation commands can find it. The Baidu Netdisk extraction code (提取码) is `tl12`.

| Dataset / Band | Save as | Google Drive | Baidu Netdisk |
|:---------------|:--------|:------------:|:-------------:|
| CAD-ADD | `weights/cad_add/georel_kd_cad_add_512.pth` | [Download](https://drive.google.com/file/d/1rCwnFzk4Okc5iFYkkyMIiyqXe8PAm42l/view?usp=sharing) | [Download](https://pan.baidu.com/s/1bMWWjyChLTmna2MK7N_gAQ?pwd=tl12) |
| HazyDet | `weights/hazydet/georel_kd_hazydet_800.pth` | [Download](https://drive.google.com/file/d/10OVC2TmD3BgIdicNwRuH-2QxDk_lhaT9/view?usp=sharing) | [Download](https://pan.baidu.com/s/16oFVNZWlHvpnxWldSIZftQ?pwd=tl12) |
| MS-AWD · RGB | `weights/ms_awd/georel_kd_RGB.pth` | [Download](https://drive.google.com/file/d/1dVqnKQ_P6NAtd5XHL4k8hQaf8k6cW1li/view?usp=sharing) | [Download](https://pan.baidu.com/s/1ufNxMFes_czwv5Tz99hpTA?pwd=tl12) |
| MS-AWD · Blue | `weights/ms_awd/georel_kd_Blue.pth` | [Download](https://drive.google.com/file/d/1x3U0IGjqetKXv0JuIIf-fDVDusN-MwfI/view?usp=sharing) | [Download](https://pan.baidu.com/s/10BLflYysYXeNOIjL0FN2Wg?pwd=tl12) |
| MS-AWD · Green | `weights/ms_awd/georel_kd_Green.pth` | [Download](https://drive.google.com/file/d/1vqpDEJ9Htm7IUbEzRN5gmWcCcJ_LbcOW/view?usp=drive_link) | [Download](https://pan.baidu.com/s/1YBXYuLgPVB4wqQsw0eIqRw?pwd=tl12) |
| MS-AWD · Red | `weights/ms_awd/georel_kd_Red.pth` | [Download](https://drive.google.com/file/d/1B3uKXkcgOPODWRU_cLCH7kLgHHKgCkb3/view?usp=sharing) | [Download](https://pan.baidu.com/s/16t-Csj-akLRmg6EeGMcUAw?pwd=tl12) |
| MS-AWD · Red Edge | `weights/ms_awd/georel_kd_Red_Edge.pth` | [Download](https://drive.google.com/file/d/1LZphJ1SJgEbeQPAEx1F9ly-qlaytIXYJ/view?usp=sharing) | [Download](https://pan.baidu.com/s/1Me2Z-92408c-9Eg2CXkidA?pwd=tl12) |
| MS-AWD · NIR | `weights/ms_awd/georel_kd_Near_Infrared.pth` | [Download](https://drive.google.com/file/d/1hFlUGAIPsU9gfC-OqWTAaPvek4VZbgvr/view?usp=drive_link) | [Download](https://pan.baidu.com/s/1DWbmDftBojdtX7zHEu1sig?pwd=tl12) |

For MS-AWD, download one checkpoint for a single band or all six for `--band all`. See the [checkpoint notes](docs/CHECKPOINTS.md) for training history and evaluation settings.

#### 🎈 Training and Testing

🐻 **For training**, download [DINOv3 ViT-S/16 pretrained on LVD-1689M](https://github.com/facebookresearch/dinov3) and place the checkpoint in `weights/teacher/`. Build the feature bank once from clear training crops. **For testing**, you only need the dataset and the student checkpoint.

**Train GeoRel-KD on CAD-ADD**

```bash
# Build the offline feature bank
python scripts/build_feature_bank.py --dataset cad_add --data-root data/cad_add \
  --teacher-ckpt weights/teacher/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --output-dir outputs/banks/cad_add

# Train the student detector
python scripts/train_cad.py --data-root data/cad_add \
  --bank outputs/banks/cad_add/bank.npz --output-dir outputs/cad_add
```

<details>
<summary><b>Train GeoRel-KD on HazyDet</b></summary>

```bash
python scripts/build_feature_bank.py --dataset hazydet --data-root data/hazydet \
  --teacher-ckpt weights/teacher/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --output-dir outputs/banks/hazydet

python scripts/train_hazydet.py --data-root data/hazydet \
  --bank outputs/banks/hazydet/bank.npz --output-dir outputs/hazydet
```

</details>

<details>
<summary><b>Train GeoRel-KD on all six MS-AWD bands</b></summary>

Each band uses 50 epochs of detector training followed by 10 epochs of relational distillation. For a single band, keep only its name in the loop.

```bash
set -e
for band in RGB Blue Green Red Red_Edge Near_Infrared; do
  python scripts/build_feature_bank.py --dataset ms_awd --band "$band" \
    --data-root data/ms_awd \
    --teacher-ckpt weights/teacher/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
    --output-dir "outputs/banks/$band"

  python scripts/train_ms_awd.py --band "$band" --data-root data/ms_awd \
    --bank "outputs/banks/$band/bank.npz" --output-dir "outputs/ms_awd/$band"
done
```

To train in two stages, run `--stage detector` first. Then use `--stage distill` with `--weights outputs/ms_awd/<band>/detector_ema.pth` and the same band's feature bank.

</details>

- The examples start with fresh student weights. Use `--pretrained` for an 80-class D-FINE-S COCO checkpoint or `--weights` for a matching student.
- For two GPUs, replace `python` in the training command with `torchrun --standalone --nproc-per-node=2`. The [configs](configs/) specify the global batch size.
- The final EMA student is saved as `last_ema.pth`. Use `--save-every 1` to keep each epoch and `--split val` in the evaluation script to select a checkpoint on validation data.

**Test GeoRel-KD**

The commands below use the paths in the [student checkpoint table](#student-checkpoints). To evaluate your own CAD-ADD run, replace the first `--weights` path with `outputs/cad_add/last_ema.pth`.

```bash
# CAD-ADD, all five splits
python scripts/eval_cad.py --data-root data/cad_add \
  --weights weights/cad_add/georel_kd_cad_add_512.pth --output-dir outputs/eval/cad

# HazyDet, synthetic and real haze
python scripts/eval_hazydet.py --data-root data/hazydet \
  --weights weights/hazydet/georel_kd_hazydet_800.pth --output-dir outputs/eval/haze

# MS-AWD, all six bands and nine weather conditions
python scripts/eval_ms_awd.py --data-root data/ms_awd \
  --weights weights/ms_awd --band all --output-dir outputs/eval/ms
```

For `--band all`, place six files named `georel_kd_<band>.pth` in `weights/ms_awd/`. To test one locally trained band, use `--band Blue --weights outputs/ms_awd/Blue/last_ema.pth` instead.

Each evaluator saves COCO predictions and `metrics.json`. The default is single-scale FP32 evaluation with `maxDets=100`. See [export conventions](docs/CHECKPOINTS.md#export-conventions) for `--archive-format`.

#### 🔥 Model Performance

| Dataset | Evaluation | Params | FLOPs | AP<sub>50</sub> (%) | AP<sub>75</sub> (%) | AP<sub>50:95</sub> (%) |
|:--------|:-----------|-------:|------:|--------------------:|--------------------:|-----------------------:|
| [CAD-ADD](configs/cad_add_512.yaml) | 5 splits | 10.22M | 8.70G | 66.43 | 54.37 | **46.44** |
| [HazyDet](configs/hazydet_800.yaml) | 2 splits | 10.22M | 19.16G | 67.31 | 55.74 | **48.73** |
| [MS-AWD](configs/ms_awd_512_2cls.yaml) | 6 bands | 10.22M | 8.70G | — | — | **52.44** |

These are manuscript results. We average splits equally on CAD-ADD and HazyDet. On MS-AWD, we average nine weather conditions within each band, then average the six band scores. Params and FLOPs are for one D-FINE-S student. A dash means the manuscript does not report that aggregate.

#### 🔗 Citation

If you find GeoRel-KD useful in your research, please consider citing our work.

```bibtex
@misc{chen_georel_kd,
  title  = {{GeoRel-KD}: Geometry-Aware Relational Distillation from Vision Foundation Models for Adverse-Weather Aerial Object Detection},
  author = {Chen, Zhaowen and Fang, Tianle and Shen, Jiaquan and Ren, Peng and Zhang, Hong},
  note   = {Manuscript submitted to IEEE Transactions on Geoscience and Remote Sensing},
  url    = {https://github.com/PolarisFTL/GeoRel-KD}
}
```

#### 📨 Contact

If you have any questions, please feel free to contact [Tianle Fang](mailto:polarisftl123@gmail.com) or [Hong Zhang](mailto:zhangh@fpnu.edu.cn).

#### 🌻 Acknowledgement

We thank the authors of [D-FINE](https://github.com/Peterande/D-FINE), [DINOv3](https://github.com/facebookresearch/dinov3), [CAD-ADD](https://github.com/KIKYOUWY/TDRE), and [HazyDet](https://github.com/GrokCV/HazyDet) for sharing their code and datasets. We also thank [Shen et al.](https://doi.org/10.1109/TITS.2025.3642410) for the multispectral imagery used to construct MS-AWD.

#### 📄 License

GeoRel-KD code is released under the [Apache-2.0 License](LICENSE). See the original [D-FINE license](third_party/D-FINE/LICENSE) and [notices](third_party/D-FINE/NOTICE.md). The teacher weights are subject to the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Datasets and model weights have separate terms.
