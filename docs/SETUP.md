# Setup Guide

**First install?** Work through the sections from [Prerequisites](#prerequisites)
to [Running the app](#running-the-app) in order, then open the
[User Guide](user/USER_GUIDE.md#step-by-step-your-first-search) to load a dataset
and train your first detector. [Docker](#docker) replaces the Python and Node
steps if you would rather not install them, and the [SLURM](#running-on-a-slurm-gpu-cluster)
section is for shared GPU clusters. You will need Python 3.11+, Git, and (for the
frontend build) Node.js 20.19+, 22.12+ or 24+.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Getting the code](#getting-the-code)
- [Setting up a virtual environment](#setting-up-a-virtual-environment)
- [Installing dependencies](#installing-dependencies)
  - [How auto-detection decides](#how-auto-detection-decides)
  - [Picking the CUDA tag](#picking-the-cuda-tag)
  - [What gets installed](#what-gets-installed)
  - [Packages installed without their dependency pins](#packages-installed-without-their-dependency-pins)
- [Building the frontend](#building-the-frontend)
- [Running the app](#running-the-app)
- [Docker](#docker)
  - [Prerequisites](#prerequisites-1)
  - [CPU (default)](#cpu-default)
  - [GPU](#gpu)
  - [LabBench (slim, image or audio)](#labbench-slim-image-or-audio)
  - [Single media type (audio-only, video-only)](#single-media-type-audio-only-video-only)
  - [All image embedders](#all-image-embedders)
  - [Data persistence](#data-persistence)
  - [Rebuilding](#rebuilding)
- [Running on a SLURM GPU cluster](#running-on-a-slurm-gpu-cluster)
- [Running the tests](#running-the-tests)
- [Environment variables](#environment-variables)
- [Next steps](#next-steps)

## Prerequisites

You need **Python 3.11+** installed. Check by running:

```bash
python3 --version
```

If you see something like `Python 3.11.4`, you're good. If the command isn't found, install Python from [python.org/downloads](https://www.python.org/downloads/) or with your system package manager.

<details><summary>Ubuntu / Debian</summary>

```bash
sudo apt update && sudo apt install python3 python3-pip python3-venv
```

</details>

<details><summary>RHEL / Fedora / Rocky / Alma</summary>

```bash
sudo dnf install python3 python3-pip
```

</details>

<details><summary>macOS (Homebrew)</summary>

```bash
brew install python
```

</details>

You also need **Git** to download the code:

```bash
git --version
```

If it's not installed:

<details><summary>Ubuntu / Debian</summary>

```bash
sudo apt install git
```

</details>

<details><summary>RHEL / Fedora / Rocky / Alma</summary>

```bash
sudo dnf install git
```

</details>

<details><summary>macOS (Homebrew)</summary>

```bash
brew install git
```

</details>

## Getting the code

```bash
git clone https://github.com/samggreenberg/VTSearch.git    # read-only, no account needed
cd VTSearch
```

If you will push changes, clone over SSH instead
(`git clone git@github.com:samggreenberg/VTSearch.git`), which needs an SSH key
registered with GitHub; GitHub's
[SSH guide](https://docs.github.com/en/authentication/connecting-to-github-with-ssh)
walks through generating and adding one.

## Setting up a virtual environment

A virtual environment keeps this project's dependencies separate from the rest of your system. This is optional but recommended.

```bash
python3 -m venv venv
```

Then activate it:

Linux / macOS:

```bash
source venv/bin/activate
```

Windows (Command Prompt):

```bat
venv\Scripts\activate.bat
```

Windows (PowerShell):

```powershell
venv\Scripts\Activate.ps1
```

When activated, you'll see `(venv)` at the start of your terminal prompt.

## Installing dependencies

Activate your virtual environment first (if you made one): the script installs
into whichever `pip` is on your `PATH`. Then run the one installer, which
handles both CPU and GPU machines. With no argument it **auto-detects** whether
this host has an NVIDIA GPU and installs the matching dependency set, so you
don't have to know — or tell it — what hardware you have:

```bash
bash scripts/install.sh              # auto-detect CPU vs GPU (recommended)
```

To override the auto-detection, pass an argument:

```bash
bash scripts/install.sh cpu          # force the CPU-only install
bash scripts/install.sh gpu          # force the GPU install (auto-detect the CUDA tag)
bash scripts/install.sh cu118        # force the GPU install with an explicit tag (CUDA 11.8, older drivers)
bash scripts/install.sh cu126        # ... CUDA 12.6 (Volta through Hopper; gets cuML)
bash scripts/install.sh cu128        # ... CUDA 12.8 (Blackwell; drops Volta)
bash scripts/install.sh cu129        # ... CUDA 12.9 (Turing through Blackwell; gets cuML)
```

Expect several minutes either way; pip goes quiet for tens of seconds at a time
while it resolves versions, which is normal.

### How auto-detection decides

Auto mode makes one of three calls:

- **`nvidia-smi` lists a GPU** → the GPU install, with the CUDA wheel tag
  picked from the GPU's compute capability (see below).
- **No NVIDIA device in the machine at all** (no NVIDIA PCI display
  controller) → the CPU install, with the smaller CPU-only torch wheel
  (~200 MB vs ~2 GB).
- **An NVIDIA card is present but `nvidia-smi` can't see it** — the usual state
  of a fresh cloud GPU instance whose driver isn't installed yet → the script
  explains the situation and **asks** whether to install the NVIDIA driver
  (needs `sudo`, may need a reboot), fall back to a CPU-only install, or stop.

That last case matters for **unattended installs** (a provisioning script, a
Dockerfile, CI, a shell with no terminal): with no one to answer the prompt,
the script stops with exit code 1 rather than run `sudo` or silently land on
CPU. Choose ahead of time: `VTSEARCH_AUTO_DRIVER=1` installs the driver,
`VTSEARCH_ASSUME_CPU=1` goes CPU-only, or pass `cpu` / `gpu` / `cuXYZ`
explicitly, which skips the check entirely. The installer's other switches
(DKMS conversion, a pinned driver `.run` file, verbose output) are listed under
[DEPLOYMENT.md § Install-time](DEPLOYMENT.md#install-time-scriptsinstallsh),
and install problems on GPU boxes are covered in
[TROUBLESHOOTING.md § GPU installs](TROUBLESHOOTING.md#gpu-installs-driver-cuda-and-cuml).

### Picking the CUDA tag

When a GPU is visible, `scripts/install/detect_cuda_tag.py` picks the torch wheel's
CUDA tag from the GPU's compute capability and the driver's CUDA version; pass
an explicit `cuXYZ` tag only to override it. If the tag can't be determined it
falls back to `cu126`, the widest wheel. You can preview the choice without
installing anything: `python scripts/install/detect_cuda_tag.py`.

Behind that detection: the CUDA tag picks a torch wheel that only ships kernels
for certain GPU architectures, so it has to match your hardware. There's a
**floor** — newer GPUs need newer tags: Ampere/Ada and Hopper (H100) on
`cu118`+, Blackwell on `cu128`+ — and a **ceiling**: the newest wheels
*drop* the oldest architectures, so "just use the latest tag" is wrong for old
hardware. For example, `cu128` dropped Volta (`sm_70`), so a **Tesla V100 needs
`cu126`** (or `cu118`), not `cu128` or `cu129`. `cu121` and `cu124` are
refused: their indexes stop at torch 2.5.1 and 2.6.0, below the `torch>=2.7`
floor in `pyproject.toml`. On torch 2.6, transformers 5.18 and later cannot
import a model class when no GPU is visible (#4838). Rule of thumb: pick the
newest tag your driver supports that still covers your GPU. `cu129` is what
the auto-detect picks for Turing through Blackwell on a driver at CUDA 12.9 or
later. It and `cu126`, where a Volta card or a driver below CUDA 12.9 steps
down to, are the **tags that get cuML** (GPU UMAP / k-means). On `cu118` and
`cu128` the installer skips cuML and the app runs UMAP / k-means on the CPU;
why, and the by-hand escape hatch, are in
[TROUBLESHOOTING.md § GPU install's cuML step](TROUBLESHOOTING.md#gpu-installs-cuml-step-skipped-on-cu118-and-cu128).
A mismatched wheel imports fine and then raises
`cudaErrorNoKernelImageForDevice` on the first GPU op; VTSearch detects this at
runtime and falls back to CPU (with a warning) rather than crashing, but you
only get GPU acceleration with a matching wheel.

### What gets installed

Both paths install every runtime and dev dependency from `pyproject.toml`
(through `requirements/base.txt` or `requirements/gpu.txt`, which forward to
`-e .[dev,agpl]`), editable-install the `vtsearch` package itself, and add a few
packages that need special handling: `toponymy` (names regions on the Browse
map), installed without its over-strict dependency pins (see
[below](#packages-installed-without-their-dependency-pins)). In a git checkout they also install the
`pre-commit` git hook. Neither path installs face models: Face turns on when a
deployment supplies its own (see
[DEPLOYMENT.md](DEPLOYMENT.md#face-models)).

The **GPU** path additionally:

- installs **cuML / RAPIDS** from NVIDIA's package index for GPU-accelerated
  UMAP and k-means, on the `cu129` and `cu126` tags only (see
  [Picking the CUDA tag](#picking-the-cuda-tag); on `cu118` and `cu128` the
  step skips itself with a message). This is a **multi-GB** download; it is
  best-effort (a failure leaves the CPU fallback in place) and
  `VTSEARCH_SKIP_CUML=1` skips it, e.g. on a host that can't reach
  `pypi.nvidia.com`.
- runs a **smoke test** at the end (a CUDA op through torch, then a cuML import)
  and warns if either fails.
- on a driver that isn't DKMS-managed, offers to convert it so the next kernel
  update doesn't break the GPU.

The installer does **not** touch Node.js or npm; the frontend is a separate
step, below.

**Skipping the AGPL dependencies.** Two dependencies are AGPL-3.0-or-later —
`ultralytics` (YOLO) and `PyMuPDF` — and a default install includes them. To
install without them, set `VTSEARCH_NO_AGPL=1` on the install command (or
install `requirements/base-no-agpl.txt` directly); the YOLO clipper,
PDF import, and the document converters then report themselves as unavailable
and everything else works unchanged. See
[DEPLOYMENT.md](DEPLOYMENT.md#installing-without-the-agpl-dependencies).

### Packages installed without their dependency pins

Two packages pin old versions of the libraries every embedder sits on, and a
plain `pip install` would honour those pins by downgrading the app's stack. The
pins are empirically unnecessary for the parts VTSearch uses, so both packages
go in with `--no-deps`, in a dedicated step of each install path.

**`toponymy`** (VTSBrowse signpost naming, `vtscore.projection.signpost_build`)
pins `transformers<5.0.0`. VTSearch runs it on transformers 5.x, validated end
to end. So:

- `toponymy==0.5.2` is installed `--no-deps` by `scripts/install.sh`
  (`vts_install_toponymy`), `.claude/hooks/ensure-test-deps.sh`, and every
  Dockerfile under `docker/`. It cannot live in a requirements file, because
  pip rejects `--no-deps` there. It cannot be declared in `pyproject.toml`
  either, because that would put its pins back in the resolver.
- Its real dependencies (`fast_hdbscan`, `vectorizers`, `apricot-select`,
  `tenacity`, `jinja2`, `httpx`) are declared in `pyproject.toml` on its
  behalf, along with `openai`, the client its `OpenAINamer` needs for the
  `llm` signpost labeler ([SETTINGS.md](SETTINGS.md), `browse_labeler`). The
  slim images install the package itself `--no-deps -e .`, so
  pyproject's declarations never reach them; their requirements files list the
  dependencies that nothing else already pulls in.
- `apricot-select` ships a legacy `setup.py` sdist and is installed in the same
  dedicated step, before the main requirements pass. Do **not** wrap it in
  `SETUPTOOLS_USE_DISTUTILS=stdlib`: pip's isolated build env gets the latest
  setuptools, setuptools >= 74 refuses to import with that value set, and
  Python >= 3.12 has no stdlib distutils for the shim to point at.
- Nothing in the resolver checks the bypass any more, so two tests do:
  `tests_lib/projection/test_toponymy_smoke.py` (marked `slow`) runs the real
  library end to end, and `tests_lib/meta/test_dockerfile_toponymy.py` checks
  that every install path uses `--no-deps` and pins the same version.

An environment that skipped the toponymy step still draws the Browse map but
names no region; see
[TROUBLESHOOTING.md](TROUBLESHOOTING.md#browse-maps-render-unlettered-vtsbrowse-signposts-are-disabled).

## Building the frontend

The Angular frontend must be built after checking out the code; the compiled files are not committed to Git. You'll need **Node.js 20.19+, 22.12+ or 24+** and **npm**: that is Angular 21's engine range (`^20.19 || ^22.12 || >=24`), which leaves out the odd-numbered 21 and 23 (the Angular CLI only warns on them). The shipped Dockerfiles use `node:20-slim`. The install commands below use Node 22 as the LTS default, but a Node 20.19+ install already on your machine works without upgrading.

Check if they're installed:

```bash
node --version
npm --version
```

If not installed:

<details><summary>Ubuntu / Debian</summary>

```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
```

</details>

<details><summary>RHEL / Fedora / Rocky / Alma</summary>

```bash
curl -fsSL https://rpm.nodesource.com/setup_22.x | sudo -E bash -
sudo dnf install -y nodejs
```

</details>

<details><summary>macOS (Homebrew)</summary>

```bash
brew install node
```

</details>

Then install dependencies and build:

```bash
cd frontend; npm install; npm run build:prod; cd ..
```

This compiles the Angular app into `static/`, which is what `python app.py` serves. You must run `npm install` before the first build; it installs the Angular CLI and other tools locally under `frontend/node_modules/`. Re-run `npm run build:prod` after pulling new code: the server does not rebuild the frontend itself, and an old bundle against a new server shows a version-mismatch warning.

For development with live reload (proxies API calls to Flask at localhost:5000):

```bash
cd frontend
npm start
```

## Running the app

For local use, start the Flask dev server:

```bash
python app.py
```

Startup takes a minute or so while it loads the ML libraries. When it is ready
it prints:

```
🌐 Open http://localhost:5000 in your browser
```

Open `http://localhost:5000` in your browser. The server binds to
`0.0.0.0:5000`, so it is also reachable from other devices on the network. To
use another port, pass `--port 8080` (or set `VTSEARCH_PORT`). The rest of the
server flags — login providers, admin restrictions, logging verbosity — are in
[CLI.md § Web server modes](CLI.md#web-server-modes). Press **Ctrl+C** to stop.

If the first model download or dataset import fails behind a proxy or on an
offline host, see [DEPLOYMENT.md § Network dependencies](DEPLOYMENT.md#network-dependencies).

`python app.py` uses Flask's built-in dev server, which is fine for development
but **not for production**. For production, run under gunicorn
(`VTSEARCH_SERVER_INIT=1 gunicorn -c gunicorn.conf.py app:app`); why the
variable is needed, the single-worker config and tuning are in
[DEPLOYMENT.md § Running under gunicorn](DEPLOYMENT.md#running-under-gunicorn).
The Docker images below already run that way.

## Docker

If you prefer containers over a local Python install, VTSearch ships with ready-made Docker support.

### Prerequisites

Install [Docker](https://docs.docker.com/get-docker/) (includes Docker Compose). For GPU images you also need the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

### CPU (default)

Using Docker Compose (recommended; run from the repo root):

```bash
docker compose -f docker/compose/docker-compose.yml up            # build & run (foreground)
docker compose -f docker/compose/docker-compose.yml up -d         # build & run (detached)
docker compose -f docker/compose/docker-compose.yml down          # stop & remove
```

Or with plain Docker (from the repo root):

```bash
docker build -f docker/Dockerfile -t vtsearch .
docker run -p 5000:5000 -v vtsearch-data:/app/data vtsearch
```

> **Note:** Every VTSearch Dockerfile (`Dockerfile`, `Dockerfile.gpu`,
> `Dockerfile.labbench`, `Dockerfile.solo`, `Dockerfile.image-embedders`,
> `Dockerfile.image-embedders.gpu`) includes a Node.js `frontend` build
> stage that runs `npm ci` and `npm run build:prod` inside the image, so
> you do **not** need to build the Angular app on the host first; any
> stale bundle already in the host's `static/` is overwritten with the
> freshly built one.
>
> Which image to pick, and what each one is for, is tabled in
> [DEPLOYMENT.md § Choosing an image](DEPLOYMENT.md#choosing-an-image).

### GPU

Using Docker Compose:

```bash
docker compose \
  -f docker/compose/docker-compose.yml \
  -f docker/compose/docker-compose.gpu.yml up
```

Or with plain Docker:

```bash
docker build -f docker/Dockerfile.gpu -t vtsearch:gpu .
docker run --gpus all -p 5000:5000 -v vtsearch-data:/app/data vtsearch:gpu
```

The GPU images ship torch's `cu129` build, so the host driver must accept
CUDA 12.9 and the GPU must be Turing or newer: a V100 (Volta) host needs a
local `bash scripts/install.sh cu126` instead. See
[DEPLOYMENT.md § Choosing an image](DEPLOYMENT.md#choosing-an-image) for the
accepted driver branches.

### LabBench (slim, image or audio)

`docker/Dockerfile.labbench` is the streamlined image for the LabBench
deployment: each media type searched with its default embedder, and nothing
else installed. The supported types are `image` (searched with SigLIP) and
`audio` (CLAP General). With no `MEDIA_TYPE` build arg the image carries both;
`--build-arg MEDIA_TYPE=image` or `=audio` builds an image of that one type,
locked to it. The build installs only its types' dependencies
(`requirements/labbench.txt` plus each `requirements/labbench-<type>.txt`) and
**bakes their embedders' weights into the image**, so the container is ready to
serve immediately on first run (no Hugging Face download).

```bash
docker compose -f docker/compose/docker-compose.labbench.yml up          # image (SigLIP)
docker compose -f docker/compose/docker-compose.labbench-audio.yml up    # audio (CLAP General)
```

Or with plain Docker:

```bash
docker build -f docker/Dockerfile.labbench -t vtsearch:labbench-all .                                   # image + audio
docker build -f docker/Dockerfile.labbench --build-arg MEDIA_TYPE=image -t vtsearch:labbench .
docker build -f docker/Dockerfile.labbench --build-arg MEDIA_TYPE=audio -t vtsearch:labbench-audio .
docker run -p 5000:5000 -v vtsearch-labbench-all-data:/app/data vtsearch:labbench-all
```

Any other `MEDIA_TYPE` fails the build with the list of supported ones;
[`docker/Dockerfile.solo`](#single-media-type-audio-only-video-only) builds the
full image for any media type. Whatever it is built for, a LabBench container
is streamlined the same way:

- **A one-type image is locked to its type** (`VTSEARCH_SOLO_MEDIA_TYPE`): the
  importer and new-detector flows hide their mediaType pickers, and converters
  are limited to ones that output the type. The lock is an environment
  variable, so it holds when the image is redeployed onto an existing volume.
  The all-types image has no lock: its pickers offer image and audio, and the
  media types it does not install (video, text, document) are hidden instead.
  Its embedders load from the baked weights on first use, not at startup.
- **Each type's embedder is locked to the baked one**: the type's other
  embedders are not installed, so the importer hides its embedder dropdown.
- **Datasets age off after 14 days** (`VTSEARCH_DATASET_MAX_AGE_DAYS=14`).
- **Plugins that cannot work are hidden**: the Downloaded Demo Media importer
  (it needs outbound network access) and anything the slim dependencies cannot
  run (for `image`, the Aud2Img spectrogram converter). Every converter it
  still offers has its dependencies installed: for `image`, that brings in
  PyMuPDF for Doc2Img (AGPL-3.0-or-later; see `NOTICE`) and ffmpeg for Vid2Img.

The embedder lock and the hidden plugins (the all-types image's hidden media
types among them) are seeded into the `/app/data` volume (by
`scripts/install/seed_labbench_settings.py`), and Docker only seeds a fresh volume, so
a volume an earlier LabBench image populated keeps that image's values. That is
why each LabBench variant needs its own volume: `docker-compose.labbench.yml`
mounts `vtsearch-labbench-data` and `docker-compose.labbench-audio.yml` mounts
`vtsearch-labbench-audio-data`, rather than the `vtsearch-data` the full-image
compose files share, and the all-types image above runs on
`vtsearch-labbench-all-data`.

The model cache lives in `/opt/vtsearch/models` (set via `VTSEARCH_MODELS_DIR`)
so the baked weights are not masked when `/app/data` is mounted as a volume.

### Single media type (audio-only, video-only)

`docker/Dockerfile.solo` is the full CPU image locked to one media type, the
way a LabBench image is. Pick the type with the `MEDIA_TYPE` build arg;
the build bakes that type's default embedder weights into the image (CLAP
General for `audio`, X-CLIP for `video`), so a fresh container serves on first
run without a Hugging Face download. The importer and new-detector flows hide
their mediaType pickers, and the type's other embedders stay installed and
selectable (their weights download on first use).

```bash
docker compose -f docker/compose/docker-compose.audio.yml up    # audio-only
docker compose -f docker/compose/docker-compose.video.yml up    # video-only
```

Or with plain Docker, for any media type:

```bash
docker build -f docker/Dockerfile.solo --build-arg MEDIA_TYPE=audio -t vtsearch:audio .
docker run -p 5000:5000 -v vtsearch-data:/app/data vtsearch:audio
```

`MEDIA_TYPE` is required, and the build fails with the list of valid ids for a
missing or unknown one. Unlike LabBench, this image keeps every dependency of
`docker/Dockerfile`, so it is no smaller; `--build-arg REQUIREMENTS=base-no-agpl.txt`
works here too. The lock is the `VTSEARCH_SOLO_MEDIA_TYPE` environment variable,
which also holds when the image is redeployed onto an existing volume. The
general image accepts it as well (`docker run -e VTSEARCH_SOLO_MEDIA_TYPE=audio … vtsearch`),
but that image has no weights baked, so it downloads them on first boot.

`document` and `face` are *half* media types, so a container for either names a
pipeline rather than an embedding space:

- **`document`**: document input, converted to page images by `document2image`.
  The build bakes the image default (SigLIP), which is what the pages embed with.
  The converter needs PyMuPDF, so do not combine it with `REQUIREMENTS=base-no-agpl.txt`.
- **`face`**: image input, with the faces cropped out and embedded by `image2face`.
  The build bakes nothing: the app downloads no face models, so mount the
  deployment's own ([DEPLOYMENT.md](DEPLOYMENT.md#face-models)), or Face stays off.

The lock does not force that pipeline in every import flow, or give the
new-detector flow the embedded type.

### All image embedders

`docker/Dockerfile.image-embedders` (CPU) and
`docker/Dockerfile.image-embedders.gpu` (CUDA) are image-only builds that install
every image embedder and bake in the weights of SigLIP (the default), SigLIP 2,
CLIP, DINOv2, DINOv3 and EUPE. The two SO400M embedders (SigLIP-L and
SigLIP2-L) are installed but not baked: they download into the `/app/data`
volume the first time someone picks one. DINOv3 is gated on Hugging Face,
so to bake it, run the cache script once on the host with your own token before
building; no token enters the build. Without it the build still succeeds and
DINOv3 simply stays unavailable. (EUPE's license forbids commercial use; see the
README's License section.)

```bash
HF_TOKEN=hf_xxx ./scripts/install/cache_gated_models.sh      # optional, one-time: populates ./model_cache/

docker build -f docker/Dockerfile.image-embedders -t vtsearch:image-embedders .
docker run -p 5000:5000 -v vtsearch-data:/app/data vtsearch:image-embedders

docker compose -f docker/compose/docker-compose.image-embedders.gpu.yml up   # GPU variant
```

### Data persistence

The `data/` directory inside the container (models, embeddings, settings, media files) is declared as a Docker volume. The commands above mount it as a named volume called `vtsearch-data` so everything persists across container restarts. To use a host directory instead:

```bash
docker run -p 5000:5000 -v /path/on/host:/app/data vtsearch
```

### Rebuilding

After pulling new code, rebuild the image:

```bash
docker compose -f docker/compose/docker-compose.yml build           # CPU
docker compose \
  -f docker/compose/docker-compose.yml \
  -f docker/compose/docker-compose.gpu.yml build                    # GPU
docker compose -f docker/compose/docker-compose.labbench.yml build  # LabBench (image, SigLIP)
docker compose -f docker/compose/docker-compose.labbench-audio.yml build  # LabBench (audio, CLAP General)
docker compose -f docker/compose/docker-compose.audio.yml build     # Audio-only
docker compose -f docker/compose/docker-compose.video.yml build     # Video-only
docker compose -f docker/compose/docker-compose.image-embedders.gpu.yml build  # All image embedders (GPU)
```

Add `--no-cache` to force a full rebuild (e.g. after dependency changes).

## Running on a SLURM GPU cluster

On a shared SLURM cluster (like the JHU HLTCOE "Grid"), run the app on a GPU
compute node and forward its port back to your local machine.
[`scripts/slurm/README.md`](../scripts/slurm/README.md) is the walkthrough:
the one-time setup on the cluster and on your local machine, the daily
workflow, and the launcher's tuning knobs.

## Running the tests

The Python test and lint tools (pytest, ruff, pyright, …) are already
installed if you ran `bash scripts/install.sh` above, and the frontend's
build and unit-test tools come from `npm install` in `frontend/`. Whatever is
missing, `./run-tests.sh` installs on first run.

The recommended way to run tests uses the helper script, which installs
dependencies automatically and supports grouped test subsets:

```bash
./run-tests.sh              # full fast CPU suite
./run-tests.sh core         # basic app functionality only
./run-tests.sh sorting api  # multiple groups
```

The group list, what each group covers, and which gates a group run skips
are in [TESTING.md § Test Groups](TESTING.md#test-groups). A bare
`./run-tests.sh` on a branch that changes only markdown narrows itself to the
`docs` gate automatically.

You can also run pytest directly: `python -m pytest tests/ tests_lib/` runs the
fast CPU tests (the `pyproject.toml` default deselects the `slow` and `gpu`
markers). How to add those back, and what each marker covers, is in
[TESTING.md § Test Markers](TESTING.md#test-markers).

## Environment variables

VTSearch reads several optional environment variables. The ones below are the
ones a first install is most likely to want; the installer's own switches
(`VTSEARCH_AUTO_DRIVER`, `VTSEARCH_SKIP_CUML`, …) are covered under
[Installing dependencies](#installing-dependencies).

| Variable | Default | Description |
|----------|---------|-------------|
| `VTSEARCH_DATA_DIR` | `<repo root>/data` | Where all runtime state lives (settings, datasets, detectors, model cache, demo downloads). Point it outside the checkout to keep state across re-clones. |
| `VTSEARCH_SECRET_KEY` | `vtsearch-dev-key-change-in-production` | Flask session secret key (set this in production) |
| `VTSEARCH_LOG_LEVEL` | `WARNING` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`); `INFO`/`DEBUG` also enable the per-request access log. `python app.py -v`/`-vv` is the CLI shortcut. |
| `VTSEARCH_MODELS_DIR` | `$VTSEARCH_DATA_DIR/models` | Directory for HuggingFace model cache |
| `VTSEARCH_PORT` | `5000` | Port for the `python app.py` dev server (also `--port`). Lets several instances share a host, e.g. co-located SLURM jobs. Gunicorn uses `VTSEARCH_BIND` instead. |

The full reference — gunicorn (`VTSEARCH_BIND`, `VTSEARCH_THREADS`, `VTSEARCH_TIMEOUT`), log files, threading and offline variables — is [DEPLOYMENT.md § Environment variables](DEPLOYMENT.md#environment-variables).

## Next steps

- **Use the app**: See [user/USER_GUIDE.md](user/USER_GUIDE.md) for a walkthrough
  of loading a dataset, labeling with Autopilot, and exporting results.
- **Run tests**: See [Running the tests](#running-the-tests) above.
- **Learn the codebase**: See [ARCHITECTURE.md](ARCHITECTURE.md#key-concepts)
  for the core vocabulary (media items, votes, media types, origins) and the
  package-level map, and
  [FRONTEND.md](FRONTEND.md) for the Angular SPA.
- **CLI workflows**: See [CLI.md](CLI.md) for running detectors and
  exporters from the command line.
- **Evaluate sorting quality**: `python -m vtscore.eval --plot-dir eval_output`
  runs the evaluation suite over the demo datasets; see [EVAL.md](EVAL.md).
- **Deploy**: See [DEPLOYMENT.md](DEPLOYMENT.md) for production, offline /
  air-gapped, and GPU deployments, [SETTINGS.md](SETTINGS.md) for the
  settings files, and [TROUBLESHOOTING.md](TROUBLESHOOTING.md) when something
  goes wrong.
- **Extend**: See [EXTENDING.md](EXTENDING.md) for adding new media
  types, importers, or exporters.
