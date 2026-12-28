<p align="center">
  <img src="./figs/logo.png" alt="OpenFACADES" width="400">
</p>
<p align="center">
  <a href="https://doi.org/10.1016/j.isprsjprs.2025.10.014"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.isprsjprs.2025.10.014-blue" alt="Paper DOI"></a>
  <a href="https://seshing.github.io/OpenFACADES-demo/"><img src="https://img.shields.io/badge/Demo-OpenFACADES-orange" alt="OpenFACADES demo"></a>
  <a href="https://github.com/seshing/OpenFACADES/stargazers"><img src="https://img.shields.io/github/stars/seshing/OpenFACADES?style=social" alt="GitHub stars"></a>
</p>

<!-- <p align="center">
  Tutorial preview: <a href="https://colab.research.google.com/drive/1hFKdHCBz9KJTDwCwWsMXOHH5wwOHmnyv?usp=sharing">[Google Colab]</a>
  </p> -->

# OpenFACADES
An Open Framework for Architectural Caption and Attribute Data Enrichment via Street View Imagery

## Overview
OpenFACADES is an open-source framework designed to enrich building profiles with objective attributes and semantic descriptors by leveraging multimodal crowdsourced data and large vision-language models. It provides tools for integrating diverse datasets, automating building facade detection, and generating detailed annotations at scale.

<p align="center">
<img src="./figs/overview.jpg" alt="overview" width="900">
 </p>

## Tutorial preview
**1. Retrieving building image data**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1hFKdHCBz9KJTDwCwWsMXOHH5wwOHmnyv?usp=sharing)

**2. Building image labeling and captioning using VLM**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1M01pYey72DiLQlOW6hnkb-J2OUlASnNC?usp=sharing)

## What can our method do?

1. **Integrating multimodal crowdsourced data**: acquire building data and street view imagery from crowdsourced platforms for selected areas, and conduct isovist analysis to integrate them.

2. **Retrieving building image data**: perform object detection to identify target buildings in panoramic images and reproject them back to a holistic perspective view, with image filtering functions to select high-quality building images.
![detect](./figs/detect_example.png)

<p align="center"> 
  <img src="./figs/dashboard.gif" alt="vlm" width="700">
  <br>
  <em>retrieving building image</em>
</p>

3. **Flattening building facades**: remove the perspective distortion of each building image, so the facade looks as if it was photographed from the front, with straight walls, windows and floors.
<p align="center"> 
  <img src="./figs/flat_example.jpg" alt="flat facades" width="100%">
  <br>
  <em>building images and their flat facades (images: Mapillary, CC BY-SA 4.0)</em>
</p>

4. **Establishing dataset and multimodal models**: apply state-of-the-art multimodal large language models to annotate building images with multiple attributes, including building type, surface material, number of floors, and building age, and provide detailed descriptive captions.
<p align="center"> 
  <img src="./figs/labeling.gif" alt="vlm" width="700">
  <br>
  <em>(a) building attributes labeling</em>
</p>

<p align="center"> 
  <img src="./figs/captioning.gif" alt="vlm" width="700">
  <br>
  <em>(b) image captioning</em>
</p>


## Installation

To install OpenFACADES, follow these steps:

1. Clone the repository:
  ```bash
  git clone https://github.com/seshing/OpenFACADES.git
  ```

2. Install the package and required dependencies (Python 3.11 or 3.12):
  ```bash
  conda create -n openfacades python=3.12
  conda activate openfacades
  
  pip install -e OpenFACADES/.
  ```
*Note:* The package used `pytorch` and `torchvision`, you may need to install them separately. Please refer to the [official website](https://pytorch.org/get-started/locally/) for installation instructions.


## Quick start

### Working with Mapillary

To acquire individual building images (Steps 1 & 2 above) for an area, you can simply run:
  ```bash
  python OpenFACADES/run.py \
    --bbox=[left,bottom,right,top] \
    --api_key='YOUR_MAPILLARY_API_KEY'
  ```
*Note: please check Mapillary has panoramic images available for the selected area.* 

**Example bbox:**  <br />
```[8.552,47.372,8.554,47.376]```: an area in Zurich, Switzerland;<br />
```[-81.382,28.540,-81.376,28.543]```: an area in Orlando, the US;<br />
```[-70.660,-33.442,-70.655,-33.437]```: an area in Santiago, Chile;<br />
```[-73.578,45.497,-73.569,45.502]```: an area in Montreal, Canada;<br />
```[37.618,55.758,37.628,55.763]```: an area in Moscow, Russia;<br />
```[25.273,54.684,25.283,54.687]```: an area in Vilnius, Lithuania.

### Working with Google/Baidu Street View

```bash
python OpenFACADES/run_local.py --source gsv --images "/path/to/panoramas" \
  --metadata "/path/to/metadata.csv"
```

Test on the [GSV example](test/gsv):

```bash
python OpenFACADES/run_local.py --source gsv --images OpenFACADES/test/gsv/images \
  --metadata OpenFACADES/test/gsv/metadata.csv \
  --footprints OpenFACADES/test/gsv/footprint.geojson
```

Or test on the [Baidu example](test/baidu) (3 panoramas):

```bash
python OpenFACADES/run_local.py --source baidu --images OpenFACADES/test/baidu/images \
  --metadata OpenFACADES/test/baidu/metadata.csv \
  --footprints OpenFACADES/test/baidu/footprint.geojson
```

### Find views of one OSM building

Set your Mapillary API key, then search by building ID (add `--flat` for flat, front-on images):

```bash
export MAPILLARY_API_KEY='YOUR_MAPILLARY_API_KEY'
python OpenFACADES/run_building.py --building-id way/123543864 --flat
```

Or in Python:

```python
from run_building import run_building

if __name__ == "__main__":
    run_building("way/123543864", "YOUR_MAPILLARY_API_KEY", flat=True)
```

Returns up to 5 quality-filtered views, prioritising different sides, with a maximum
135° field of view. Numeric IDs default to OSM ways; `relation/123` is also supported.
The selected images are saved to `output/building_way_123543864/result/`. All other files of each run
are in `run_*/` next to it, with the selected images listed in `02_img/individual_building_select.csv`.
If a building has no result, the reason is printed, e.g. no panoramas within 30 m.

### Choose a detection model

Add `--model` to any of the commands above to change the model that detects the buildings:

| `--model` | Download | GPU memory | Note |
|---|---|---|---|
| `groundingdino` (default) | 0.7 GB | 2 GB | Fastest |
| `owlv2` | 1.8 GB | 2 GB | Separates neighbouring buildings better |
| `sam3` | 3.4 GB | 4 GB | Best at separating neighbouring buildings, needs access |

The models are downloaded the first time. For SAM 3, first request access on
[Hugging Face](https://huggingface.co/facebook/sam3), then run `hf auth login`.

### Flat facade images

Add `--flat` to any of the commands above to also save each detected building as a flat,
front-on image, with the same image name. For example:

```bash
python OpenFACADES/run_local.py --source gsv --images OpenFACADES/test/gsv/images \
  --metadata OpenFACADES/test/gsv/metadata.csv \
  --footprints OpenFACADES/test/gsv/footprint.geojson --flat
```

The wall direction and the camera tilt are found from the straight lines in the panorama, no extra
model is needed. Each image shows one wall, so other sides of the building remain slanted. Results are less
reliable for curved facades, or walls hidden by trees.

**Output paths:**  <br />
building footprint: ```output/01_data/footprint.geojson```;  <br />
detected building images: ```output/02_img/individual_building```;  <br />
flat, front-on facades (only with ```--flat```): ```output/02_img/flat_building```;  <br />
building image ids after filtering: ```output/02_img/individual_building_select.csv```.

## Model Training

To finetune InternVL models for building facade analysis and captioning, see our detailed training guide:

📖 [Fine-tuning Guide](train/README.md) — Instructions for training InternVL models on building data

🗂️ [OpenFACADES Training Dataset](https://huggingface.co/datasets/seshing/openfacades-dataset) — Training data on Hugging Face

## Use case
[1] Liang, X., Yap, W., Biljecki, F., 2026. Heterogeneous graph neural networks for building attribute prediction from hierarchical urban features and cross-view imagery. *ISPRS Journal of Photogrammetry and Remote Sensing* 234, 185–204. <br /> 
https://doi.org/10.1016/j.isprsjprs.2026.02.016

[2] Liang, X., Chang, J.H., Gao, S., Zhao, T. and Biljecki, F., 2024. Evaluating human perception of building exteriors using street view imagery. *Building and Environment*, 263, p.111875. <br />
https://doi.org/10.1016/j.buildenv.2024.111875

[3] Liang, X., Cheng, S., Biljecki, F. (2025, June). Decoding Characteristics of Building Facades Using Street ViewImagery and Vision-Language Model. In 19th International Conference on Computational Urban Planning & Urban Management, CUPUM 2025.  https://osf.io/abyqh/files/osfstorage/685400519a7097303ec89a95

[4] Lei, B., Liang, X. and Biljecki, F., 2024. Integrating human perception in 3D city models and urban digital twins. *ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, 10, pp.211-218. <br /> https://isprs-annals.copernicus.org/articles/X-4-W5-2024/211/2024/isprs-annals-X-4-W5-2024-211-2024.html


## Citation
Please cite the following paper if you use `OpenFACADES` in a scientific publication:

Liang, X., Xie, J., Zhao, T., Stouffs, R., and Biljecki, F. (2025). OpenFACADES: An open framework for architectural caption and attribute data enrichment via street view imagery. *ISPRS Journal of Photogrammetry and Remote Sensing*, **230**, 918–942. [https://doi.org/10.1016/j.isprsjprs.2025.10.014](https://doi.org/10.1016/j.isprsjprs.2025.10.014)

```bibtex
@article{liang2025openfacades,
        title = {OpenFACADES: An open framework for architectural caption and attribute data enrichment via street view imagery},
        author = {Liang, Xiucheng and Xie, Jinheng and Zhao, Tianhong and Stouffs, Rudi and Biljecki, Filip},
        year = 2025,
        journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
        volume = {230},
        pages = {918--942},
        issn = {0924-2716},
        doi = {10.1016/j.isprsjprs.2025.10.014}
        }
```

## Acknowledgement
We acknowledge the contributors of OpenStreetMap, Mapillary and other platforms for providing valuable open data resources and code that support street-level imagery research and applications. This project is also built with reference to the code of the following projects: [InternVL](https://github.com/OpenGVLab/InternVL), [ZenSVI](https://github.com/koito19960406/ZenSVI), [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [OWLv2](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit), [SAM 3](https://github.com/facebookresearch/sam3) and [Equirec2Perspec](https://github.com/fuenwang/Equirec2Perspec). Thanks for their awesome work!
