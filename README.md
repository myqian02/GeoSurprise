# GeoSurprise

## Geometry-Aware Spatial Surprise Diffusion for Low-Altitude Remote Sensing Shadow Removal

Yuqian Meng<sup>1</sup>, Ding Yuan<sup>1</sup>, Yangyan Deng<sup>1</sup>, Yifan Yang<sup>1</sup>, Jiaxu Wan<sup>2*</sup>  
<sup>1</sup>Beihang University · <sup>2</sup>Tianmushan Laboratory · <sup>*</sup>Corresponding author

[Paper] (Coming Soon!)· 
[CCSR]  (Coming Soon!)

> **TL;DR.** GeoSurprise introduces (1) CCSR, a paired real-world dataset for low-altitude remote-sensing shadow removal; (2) GeoSurprise, a diffusion framework guided by geometry-aware spatial surprise; and (3) Lab-space hierarchical fusion for high-resolution restoration.

![GeoSurprise overview](images/fig1_overview.png)

## Why GeoSurprise?

Low-altitude remote sensing (LARS) shadow removal has three recurring bottlenecks:

| Challenge | GeoSurprise response |
| --- | --- |
| Few real aligned shadow/shadow-free aerial pairs | **CCSR**, a real urban LARS dataset with 11,372 patch pairs, 74 high-resolution test pairs, and 4.44 km² of coverage |
| Cast shadows resemble intrinsically dark roofs, roads, water, and vegetation | **SpS-CD**, which identifies luminance attenuation that is surprising relative to locally consistent depth and surface normals |
| Full-resolution inference exceeds the model input size; downsampling loses detail and tiling creates seams | **Lab-HF**, which recursively fuses global illumination and local restoration through a coarse-to-fine pyramid in Lab space |

## Contributions

- **CrabCity Shadow Removal Dataset (CCSR).** More than 1,000 source pairs from five urban scenes are refined into 10,215 training pairs, 1,157 patch-level test pairs (CCSR-P), and 74 native-resolution test pairs (CCSR-H). The largest test image is 4140×2719, and 98.7% of aligned pairs have mean alignment error no greater than 1 pixel.
- **Spatial Surprise Conditional Diffusion (SpS-CD).** GeoSurprise is a geometry-aware diffusion
framework that leverages SpS derived from anomalous illumination attenuation on locally geometry-consistent surfaces to provide explicit guidance for shadow removal.
- **Lab-Space Hierarchical Fusion (Lab-HF).** A whole-scene low-resolution prediction supplies global illumination, while a local pyramid progressively restores fine detail. Low-frequency lightness and chromaticity come from the global branch; high-frequency lightness comes from local predictions.
- **Strong results without an external mask.** GeoSurprise is best or tied-best across full-image and region-specific metrics on UAV-SC and CCSR in the paper evaluation.

## Method

![GeoSurprise framework](images/fig2_framework.png)

Given a shadow image \(I_s\), GeoSurprise follows four stages:

1. **Estimate geometry.** Monocular depth \(D\) and surface normals \(N\) describe local surface consistency.
2. **Measure spatial surprise.** For each pixel, geometrically incompatible neighbors are rejected. The remaining neighborhood defines a local log-luminance reference. The SpS response is high where luminance is abnormally attenuated despite consistent local geometry.
3. **Restore with geometric and semantic guidance.** The SpS provides explicit spatial guidance; frozen DINOv3 patch tokens provide semantic context through cross-attention. A ShadowDiffusion-based U-Net predicts diffusion noise and an auxiliary soft shadow mask.
4. **Fuse at full resolution.** Lab-HF restores a global reference and a coarse-to-fine local pyramid, then recursively recomposes them in Lab space.


### High-resolution restoration

![Lab-Space Hierarchical Fusion](images/fig3_labhf.png)

At pyramid level \(i\), Lab-HF combines the low-frequency lightness of the upsampled global reference with the high-frequency lightness of the local restoration. Global chromaticity is retained to avoid tile-to-tile color drift. The fused result becomes the reference for the next, finer level.

## CCSR dataset

| Split | Role | Pairs | Resolution |
| --- | --- | ---: | --- |
| CCSR train | Supervised training | 10,215 | 160×160 patches in the released training pipeline |
| CCSR-P | Patch-level evaluation | 1,157 | Patch-level |
| CCSR-H | Native-resolution evaluation | 74 | 2520×1560 to 4140×2719 |

CCSR spans five urban scenes and diverse land-cover types, including buildings, roads, vegetation, and water. Shadow images are captured under direct sunlight; shadow-free references are obtained under diffuse or weak direct illumination. Reference refinement uses dense alignment, reference-only radiometric correction, and content-discrepancy screening. Source pairs are split before cropping to prevent train/test leakage.

## Main results

PSNR/SSIM are higher-is-better; Lab-space RMSE is lower-is-better.

| Benchmark | Evaluation | PSNR ↑ | SSIM ↑ | RMSE ↓ |
| --- | --- | ---: | ---: | ---: |
| UAV-SC | Full image | **24.94** | **0.900** | **7.40** |
| CCSR-P | Patch level | **24.19** | **0.878** | **7.57** |
| CCSR-H | Native high resolution | **21.77** | **0.740** | **10.39** |

On UAV-SC, GeoSurprise improves over SR-Diffusion by 0.38 dB PSNR and 0.018 SSIM while reducing RMSE by 17.4%. On CCSR-P and CCSR-H, it exceeds OmniSR by 0.14 dB and 0.42 dB PSNR, respectively.

![Qualitative comparison on CCSR-P](images/fig4_ccsr_results.png)

## Environment

The project was verified on Linux with Python 3.11, PyTorch 2.8.0, and CUDA 12.6.

```bash
cd GeoSurprise
python -m pip install -r requirements.txt
```

DINOv3 is loaded from the [official PyTorch Hub repository](https://github.com/facebookresearch/dinov3)
and is cached by PyTorch after the first run, so no vendored DINOv3 source tree
is needed.
The first run requires network access and access to the official DINOv3
weights. To use a local checkout or checkpoint instead, update the `dino`
section in the selected configuration file.

## Data and checkpoints

CCSR image layout:

```text
CCSR/
├── train/
│   ├── train.txt
│   ├── shadow/
│   └── shadow-free/
├── test/
│   ├── test.txt
│   ├── shadow/
│   └── shadow-free/
└── test-large/
    ├── test-large.txt
    ├── shadow/
    └── shadow-free/
```

## Training

```bash
python train.py \
  -c config/train.json \
  -p train \
  -gpu 0
```

## Patch-level evaluation

```bash
python test.py \
  -c config/test.json \
  -p val \
  -gpu 0
```

## High-resolution inference

```bash
python large-test.py \
  -c config/large-test.json \
  -p val \
  -gpu 0 \
  --pyramid-levels 3
```

## Outputs

Every run creates a timestamped directory:

```text
experiments/<experiment_name>_<timestamp>/
├── checkpoint/
├── logs/
├── results/
│   └── metrics.csv
└── tb_logger/
```

## Citation

Publication metadata should be finalized before release. Until then, use:

```bibtex
@misc{meng2027geosurprise,
  title  = {GeoSurprise: Geometry-Aware Spatial Surprise Diffusion for
            Low-Altitude Remote Sensing Shadow Removal},
  author = {Meng, Yuqian and Yuan, Ding and Deng, Yangyan and Yang, Yifan
            and Wan, Jiaxu},
  year   = {2027}
}
```
