# Artemis

This repository contains the code from the Artemis project to run the finetuned text spotting models with [MapReader](https://mapreader.readthedocs.io/). The spotter runs on PyTorch and is based on the original Detectron2 [MapTextPipeline](https://github.com/yyyyyxie/MapTextPipeline).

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
