# Installation

Install with Docker, or with [uv](https://docs.astral.sh/uv/).

## Running with Docker

Two options:

- To run on **GPU**: `docker compose up --build` (Needs an NVIDIA GPU)
- To run on **CPU**: `docker compose -f docker-compose.cpu.yml up --build`

### Installing Docker on Windows

1. Install WSL with Ubuntu. In an **Administrator** PowerShell window:

   ```powershell
   wsl --install
   ```

   That command installs WSL and the default Ubuntu distro. Restart if Windows asks you to, then open **Ubuntu** from the Start menu and create a Linux username and password.

   Install page: https://learn.microsoft.com/en-us/windows/wsl/install

2. For the GPU image, install a current [NVIDIA driver](https://www.nvidia.com/en-us/geforce/game-ready-drivers/) on Windows (Game Ready or Studio), you normally already have one of these installed already.

3. Install [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/). During setup, ensure the WSL 2 backend enabled. After it is running, open **Settings → Resources → WSL integration** and turn on integration for **Ubuntu** (Enable integration with my default WSL distro).
4. Open WSL terminal
open `cmd` to start a windows terminal. Then run `wsl` to start the wsl terminal.

5. From the WSL/Ubuntu terminal:

   ```bash
   cd ~
   sudo apt update && sudo apt install -y git
   git clone https://github.com/kymillev/artemis-mapreader.git
   cd artemis-mapreader
   docker compose up --build
   ```

   For the CPU image, use: 
   `
   docker compose -f docker-compose.cpu.yml up --build
   `

   Run these commands in the Ubuntu terminal. Docker Desktop provides the `docker` command there.

### Mac

Install [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/) and start it. A Mac likely has no NVIDIA GPU, so use the CPU image. In Terminal:

```bash
cd ~
git clone https://github.com/kymillev/artemis-mapreader.git
cd artemis-mapreader
docker compose -f docker-compose.cpu.yml up --build
```

### Linux

Install [Docker Engine](https://docs.docker.com/engine/install/). The GPU image also needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Then:

```bash
cd ~
git clone https://github.com/kymillev/artemis-mapreader.git
cd artemis-mapreader
docker compose up --build
```

CPU image, without the NVIDIA toolkit:

```bash
docker compose -f docker-compose.cpu.yml up --build
```

### Open the notebooks

The image build installs this repo and MapReader. Leave the terminal open.

JupyterLab is at http://localhost:8888. The login token is printed in the container logs (`token=` in the Jupyter URL). The repo is mounted at `/workspace`, which is the notebook working directory.

Copy the `.pth` weight files into `weights/` before running a notebook. Those files are not in git. The notebooks look for `weights/reduced_cadastre_finetuned.pth`, `weights/primitive_cadastre_finetuned.pth`, or `weights/rumsey-finetune.pth`. The download link is in the [README](README.md).

Sample sheets are already in `dataset/reduced_cadastre_sample/sheets/`.

Stop the container with Ctrl+C in that terminal. Start it again later from the repo directory with `docker compose up`, or `docker compose -f docker-compose.cpu.yml up` for the CPU image.

## Without Docker

Use Python 3.12 and uv. `uv pip install -e .` installs this repo, MapReader `1.8.3`, PyTorch `2.14.1`, and `torchvision` `0.29.1`. Install a GDAL wheel that matches the system library afterwards.

### Linux and Windows (WSL)

On Windows, use the Ubuntu terminal from the WSL steps above and skip Docker Desktop. The GPU wheel still needs a current NVIDIA driver on Windows.

```bash
sudo apt update
sudo apt install -y python3.12 g++ gdal-bin libgdal-dev libgl1 libglib2.0-0 libgomp1
curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~
git clone https://github.com/kymillev/artemis-mapreader.git
cd artemis-mapreader
uv venv --python 3.12 .venv
source .venv/bin/activate
```

GPU:

```bash
uv pip install -e . --torch-backend cu126
```

CPU:

```bash
uv pip install -e . --torch-backend cpu
```

Then, with the virtual environment still active:

```bash
uv pip install "gdal==$(gdal-config --version)"
jupyter lab
```

`--torch-backend` selects the CUDA 12.6 or CPU wheel. `gdal` is separate so its version matches the system `libgdal`.

### Mac

Install Python 3.12 and GDAL. With Homebrew:

```bash
brew install python@3.12 gdal uv
```

A Mac has no NVIDIA GPU, so use the CPU `uv pip install` line above. Create the virtual environment with `uv venv --python 3.12 .venv` inside the cloned repo, then install GDAL and run `jupyter lab`.

### Open the notebooks

`jupyter lab` prints a URL with a login token and serves http://localhost:8888. Start it from the repo directory so the notebook working directory contains `maptext_torch/`.

Copy the `.pth` files into `weights/` the same way as in Docker. Sample sheets are in `dataset/reduced_cadastre_sample/sheets/`.

Later sessions, from the repo directory:

```bash
source .venv/bin/activate
jupyter lab
```
