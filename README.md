# Text Recognition on Maps via MapReader

This repository contains the code from the Artemis & CLARIAH-VL+ projects to run the fine-tuned text spotting models with [MapReader](https://mapreader.readthedocs.io/). The spotter runs on PyTorch and is based on the original Detectron2 [MapTextPipeline](https://github.com/yyyyyxie/MapTextPipeline).

## Getting started

#### 1. Installation
See [Installation](installation.md) for how to install Docker or setup a local Python environment

#### 2. Running with Docker

Clone the repo

```bash
git clone https://github.com/kymillev/artemis-mapreader.git
cd artemis-mapreader
```
- To run on **GPU**: `docker compose up` (Needs an NVIDIA GPU)
- To run on **CPU**: `docker compose -f docker-compose.cpu.yml up`


#### 2. Download  model weights from [models](https://cloud.ilabt.imec.be/index.php/s/Jjsnq7FH3frZWA8) and store the `.pth` files in `weights/`
- **rumsey-finetune.pth** is the default [MapTextPipeline](https://github.com/yyyyyxie/MapTextPipeline) model

#### 3. Inference

- To run on raster maps, open the [reduced cadastre notebook](inference_reduced_cadastre.ipynb).
- For (georeferenced) IIIF maps, see the [IIIF notebook](inference_primitive_iiif.ipynb).

### License

The original code in this repository is licensed under the MIT License. See [LICENSE](LICENSE) for details.

This license does **not** extend to third-party software, libraries, model weights, or other assets used by this project. These components remain subject to their respective licenses and terms of use.

Users are responsible for complying with the applicable licenses and terms for third-party components they use or redistribute.

### Acknowledgements

This research was supported by Artemis (Research Foundation - Flanders, FWO Grant 000124N) and CLARIAH-VL+ (FWO Grant I001525N)
