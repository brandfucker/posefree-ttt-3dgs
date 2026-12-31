# OpenEvolve Integration (`codelion/openevolve` v0.4.3)

`openevolve` is installed in editable mode from `third_party/openevolve` (gitignored) inside both:
- **NVIDIA 8×72GB Server**: `/data0/users/yc/projects/posefree-ttt-3dgs/.venv/bin/openevolve-run`
- **Local Windows**: `third_party/openevolve` (`openevolve-run`)

## Quickstart on NVIDIA Node

1. Activate environment & configure any OpenAI-compatible LLM endpoint:
   ```bash
   cd /data0/users/yc/projects/posefree-ttt-3dgs
   export PATH="/data0/users/yc/projects/posefree-ttt-3dgs/.venv/bin:$PATH"
   export OPENAI_API_BASE="https://your-openai-compatible-endpoint/v1"
   export OPENAI_API_KEY="your-api-key"
   ```
2. Mark the target algorithm block (e.g., gradient normalization, 3D spatial preconditioner, or joint pose-Gaussian update rule) inside `initial_program.py`:
   ```python
   # EVOLVE-BLOCK-START
   ...
   # EVOLVE-BLOCK-END
   ```
3. Provide an `evaluator.py` exposing `evaluate(program_path) -> dict` returning at minimum `combined_score` (e.g., held-out novel-view `psnr + 10*ssim - 10*lpips`, returning `0.0` if finite-difference or VRAM checks fail).
4. Launch multi-island evolution:
   ```bash
   openevolve-run path/to/initial_program.py path/to/evaluator.py \
     -c openevolve_v4/config_v4_3dgs.yaml \
     -o outputs/openevolve_v4 \
     --iterations 40
   ```
