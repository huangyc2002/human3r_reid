# Human3R ReID Demo

This repository is based on [Human3R](https://github.com/fanegg/Human3R) and keeps the original Human3R environment setup unchanged. The main entry point for this version is `run_demo.sh`.

Compared with the original demo, this version focuses on two practical improvements:

- SMPL ID correction: adds geometry/token-based SMPL identity tracking and stabilization to reduce ID switches across frames.
- Web visualization export: the viser visualization page can directly export and download the corresponding visualization result.

## Getting Started

### Installation

1. Clone this repository.
```bash
git clone https://github.com/huangyc2002/human3r_reid.git
cd human3r_reid
```

2. Create the environment.
```bash
conda create -n human3r python=3.11 cmake
conda activate human3r
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia  # use the correct version of cuda for your system
pip install -r requirements.txt
# issues with pytorch dataloader, see https://github.com/pytorch/pytorch/issues/99625
conda install 'llvm-openmp<16'
# for training logging
conda install -y gcc_linux-64 gxx_linux-64
pip install git+https://github.com/nerfstudio-project/gsplat.git
# for evaluation
pip install evo
pip install open3d
pip install gdown
```

3. Compile the cuda kernels for RoPE (as in CroCo v2).
```bash
cd src/croco/models/curope/
python setup.py build_ext --inplace
cd ../../../../
```

### Download
Run the following commands to download all models and checkpoints into the `src/` directory. The first command will prompt you to register and log in to access each version of SMPL.
```Bash
# SMPLX family models
bash scripts/fetch_smplx.sh

# Human3R checkpoints
hf download faneggg/human3r human3r_896L.pth --local-dir ./src
```

## Demo

Use `run_demo.sh` as the demo entry point:

```bash
bash run_demo.sh <video_path> [start_time] [end_time]
```

The script will:

- save the input or clipped source video to `output/<video_name>/original_clip.mp4`;
- run `demo.py` with `src/human3r_896L.pth`;
- enable saving, rendering, and rendered-video output;
- launch the viser web visualization.

`run_demo.sh` also uses `ffmpeg` and `ffprobe` to save clips and concatenate videos, so make sure they are available in your shell.

### Test Examples

Example 1: run the bundled example video.

```bash
bash run_demo.sh examples/GoodMornin1.mp4
```

Example 2: run only a clipped segment of the bundled example video.

```bash
bash run_demo.sh examples/GoodMornin1.mp4 00:00:00 00:00:15
```

The results will be written to `output/GoodMornin1/` or, if that directory already exists, to an auto-incremented directory such as `output/GoodMornin1_1/`.

### Two-Video Concatenation

`run_demo.sh` can also concatenate two videos and then run inference:

```bash
bash run_demo.sh <video1_path> <video2_path>
```

or concatenate selected time ranges:

```bash
bash run_demo.sh <video1_path> <video1_start> <video1_end> <video2_path> <video2_start> <video2_end>
```

## Visualization And Download

After the demo starts, open the viser page printed in the terminal. The page provides controls for switching visualization modes, inspecting the reconstructed humans and scene, and exporting the current visualization result.

Use the export/download button in the web UI to download the generated visualization video directly from the browser. The corresponding files are also saved under the demo output directory.

## Main Changes

### SMPL ID Correction

This version applies SMPL track stabilization in `demo.py` after Human3R inference. It uses SMPL geometry, shape consistency, token similarity, and temporal smoothing to keep person IDs more stable across frames.

### Web Result Download

The viser viewer in `viser_utils.py` supports exporting the visualization result and, when the installed viser version supports it, sending the generated file to the browser as a direct download.

## Notes

- The default model path in `run_demo.sh` is `src/human3r_896L.pth`.
- The default GPU setting is `CUDA_VISIBLE_DEVICES=0`.
- The default output root is `output/`.
- For details about the original Human3R model, training, and evaluation, refer to the upstream [Human3R project](https://github.com/fanegg/Human3R).

## Acknowledgements

This repository is built on top of Human3R and its dependencies, including CUT3R, TTT3R, Multi-HMR, PromptHMR, GVHMR, MonST3R, Easi3R, DUSt3R, Viser, and BEDLAM.

We thank the original authors for releasing their code.
