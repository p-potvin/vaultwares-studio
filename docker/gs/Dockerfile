# vw-studio-gs — current-generation reconstruction + training image.
# created: Tue, 17 Nov 2026
#
# Replaces the ghcr nerfstudio:latest base (CUDA 11.8, torch 2.1.2, gsplat
# 1.4.0, COLMAP 3.9.1, splatfacto without MCMC) used by vw-studio-da3 and
# vw-studio-worker. Built as its own Space so those stay available to roll
# back to.
#
#   COLMAP     4.2.1  official image (CUDA 12.9 runtime, Ubuntu 24.04)
#   Python     3.10   (uv-managed venv: the only ABI gsplat ships wheels for)
#   torch      2.4.1+cu124
#   gsplat     1.5.3  official prebuilt wheel (MCMC, bilateral grid, 3DGUT)
#   nerfstudio main   (splatfacto with strategy=mcmc and use_bilateral_grid)
#   DA3 + DA3-Streaming, as in vw-studio-da3
#
# NOTHING is compiled here. HF's Space builder stops at ~30 min ("Job timeout");
# compiling COLMAP from source died there at step 49/662 on 17 Nov. The
# official COLMAP image ships without Caspar (experimental, off upstream), so
# bundle adjustment stays on Ceres — irrelevant while SfM runs on CPU flavours.
#
# Built server-side on Hugging Face:
#   .venv\Scripts\python.exe tools\push_da3_space.py --space vw-studio-gs
# Jobs run it via image="hf.co/spaces/<user>/vw-studio-gs".

# The 29 Sep 2026 release build. Several CI images share that date; the next
# step asserts the binary really is 4.2.1 so a wrong tag fails in minutes.
FROM colmap/colmap:20260929.8468

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy

RUN colmap help 2>&1 | head -2 \
    && colmap help 2>&1 | grep -q "COLMAP 4.2.1" \
    && colmap global_mapper --help > /dev/null \
    && colmap feature_extractor --help 2>&1 | grep -q "FeatureExtraction.use_gpu" \
    && echo "[Dockerfile] COLMAP 4.2.1 OK"

# Runtime libraries for opencv/open3d wheels, ffmpeg for frame work, git for
# the git+ installs below.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git ffmpeg libgl1 libglib2.0-0t64 libgomp1 \
        build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

# ---- Python 3.10 venv --------------------------------------------------------
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv python install 3.10 \
    && uv venv --python 3.10 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:${PATH}
ENV PIP="uv pip install --no-cache"

RUN $PIP torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

# nerfstudio main pins gsplat==1.4.0; install it, then replace gsplat with the
# official 1.5.3 wheel for this torch. splatfacto on main imports MCMCStrategy
# from gsplat.strategy, which 1.5.3 provides. numpy<2: torch 2.4 is built
# against the 1.x ABI. fpsample: nerfstudio leaves it unpinned and 1.x is
# sdist-only; 0.3.3 is the last release with a cp310 manylinux wheel.
RUN $PIP "numpy<2" "fpsample==0.3.3" \
        "nerfstudio @ git+https://github.com/nerfstudio-project/nerfstudio.git@main"
RUN $PIP --reinstall --no-deps \
        "gsplat==1.5.3+pt24cu124" --find-links https://docs.gsplat.studio/whl/gsplat/

# nerfstudio's process_data still passes COLMAP 3.x option names, and COLMAP 4
# exits on unknown options. Rename the two it uses in place.
RUN f=$(python -c "import nerfstudio.process_data.colmap_utils as m; print(m.__file__)") \
    && sed -i 's/--SiftExtraction.use_gpu/--FeatureExtraction.use_gpu/; s/--SiftMatching.use_gpu/--FeatureMatching.use_gpu/' "$f" \
    && ! grep -q "SiftExtraction.use_gpu\|SiftMatching.use_gpu" "$f" \
    && echo "[Dockerfile] nerfstudio colmap_utils patched for COLMAP 4"

# nerfstudio's pil_to_numpy drives a private Pillow encoder
# (Image._getencoder(...).setimage(im.im)) whose signature changed in recent
# Pillow; on 18 Nov it raised "function takes exactly 2 arguments (1 given)"
# while caching the first image. np.array(im) is the public equivalent: same
# shape and dtype, writable. Appended so it rebinds the module attribute that
# base_dataset imports.
RUN f=$(python -c "import nerfstudio.data.utils.data_utils as m; print(m.__file__)") \
    && printf '\n\ndef pil_to_numpy(im):  # vw-studio-gs: public-API replacement\n    return np.array(im)\n' >> "$f" \
    && python -c "\
import numpy as np, tempfile, os; from PIL import Image; \
from nerfstudio.data.utils.data_utils import pil_to_numpy; \
p = os.path.join(tempfile.mkdtemp(), 'x.jpg'); \
Image.fromarray((np.arange(48*64*3) % 251).astype('uint8').reshape(48, 64, 3)).save(p); \
a = pil_to_numpy(Image.open(p)); \
assert a.shape == (48, 64, 3) and a.dtype == np.uint8 and a.flags.writeable, (a.shape, a.dtype); \
import PIL; print('[Dockerfile] pil_to_numpy patched, Pillow', PIL.__version__)"

# ---- DA3 + DA3-Streaming (same layout as docker/da3) -------------------------
RUN $PIP "hatchling>=1.25" "hatch-vcs>=0.4" \
    && $PIP --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" \
    && $PIP --no-deps einops omegaconf safetensors pillow_heif evo e3nn \
        "moviepy==1.0.3" proglog imageio_ffmpeg \
    && $PIP opt_einsum_fx scipy
RUN mkdir -p /opt/vw \
    && git clone --depth 1 --recurse-submodules --shallow-submodules \
        https://github.com/ByteDance-Seed/Depth-Anything-3.git /tmp/da3-src \
    && cp -r /tmp/da3-src/da3_streaming /opt/vw/da3_streaming \
    && rm -rf /tmp/da3-src \
    && test -d /opt/vw/da3_streaming/loop_utils/salad/models
RUN $PIP "numpy<2" faiss-cpu pandas prettytable numba pypose \
        matplotlib rich scikit-learn tqdm trimesh pyyaml addict pycolmap \
        "huggingface_hub>=0.26" "plyfile>=1.0.3"

# ---- Build-time proof --------------------------------------------------------
# Every paid failure so far was a version that moved silently. Assert the ones
# this image exists for, and that splatfacto actually exposes MCMC this time.
RUN python -c "\
import torch, numpy, gsplat, nerfstudio; \
from gsplat.strategy import MCMCStrategy; \
from gsplat import csrc; \
from nerfstudio.models.splatfacto import SplatfactoModelConfig as C; \
print('[Dockerfile] torch', torch.__version__, '| numpy', numpy.__version__, '| gsplat', gsplat.__version__); \
assert torch.__version__.startswith('2.4.1') and '+cu124' in torch.__version__, torch.__version__; \
assert numpy.__version__.startswith('1.'), numpy.__version__; \
assert gsplat.__version__.startswith('1.5.3'), gsplat.__version__; \
f = C.__dataclass_fields__; \
assert 'strategy' in f and 'use_bilateral_grid' in f, 'splatfacto lacks mcmc/bilagrid'; \
print('[Dockerfile] prebuilt gsplat CUDA extension + splatfacto mcmc/bilagrid present')"
RUN ns-train splatfacto --help | grep -q -- "--pipeline.model.strategy" \
    && echo "[Dockerfile] ns-train exposes --pipeline.model.strategy"
RUN cd /opt/vw/da3_streaming && python -c "\
import faiss, numba, pypose, sklearn, trimesh, yaml, addict, pycolmap; \
from loop_utils.loop_detector import LoopDetector; \
print('[Dockerfile] da3_streaming imports OK')"

# TF32 for Ampere+ (same as the other images).
RUN printf '%s\n' 'try:' '    import torch' "    torch.set_float32_matmul_precision('high')" \
        'except Exception:' '    pass' \
        > "$(python -c 'import site; print(site.getsitepackages()[0])')/sitecustomize.py"

# ---- Stage bootstrap + entrypoints ------------------------------------------
COPY vw_stage.py /opt/vw/vw_stage.py
COPY da3_entrypoint.py /opt/vw/da3_entrypoint.py
COPY recon_entrypoint.py /opt/vw/recon_entrypoint.py
COPY render_entrypoint.py /opt/vw/render_entrypoint.py
COPY gaussian_merge.py /opt/vw/gaussian_merge.py
COPY splat_io.py /opt/vw/splat_io.py
COPY streaming_convert.py /opt/vw/streaming_convert.py
COPY camera_calibration.py /opt/vw/camera_calibration.py

WORKDIR /workspace
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV TORCHDYNAMO_DISABLE=1
CMD ["python", "/opt/vw/vw_stage.py"]
