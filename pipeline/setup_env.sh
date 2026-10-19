#!/bin/bash
# One-time setup. Creates a Python 3.9 env and applies the two fixes the repo needs.
set -e
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; fi
uv venv --python 3.9 .venv
# CPU torch; for GPU use: uv pip install torch==2.3.0 (default wheel is cu121)
uv pip install --python .venv/bin/python torch==2.3.0 numpy==1.26.4 einops tensorboardX rdkit==2024.3.1
uv pip install --python .venv/bin/python -e ".[chem]"

# FIX 1: fairseq/modules/__init__.py imports PointTransformer* which needs torch_geometric
# + 5 companion packages. TamGen never uses those classes. Removing the imports lets the
# whole repo install and run without that dependency group.
python3 - <<'PY'
p='fairseq/modules/__init__.py'; s=open(p).read()
s=s.replace("from .pointcloud.point_transformer_layer_multihead import PointTransformerLayer, PointTransformerLayerGlobal\n","")
s=s.replace("from .pointcloud.point_transformer_block import PointTransformerBlock, TransitionDown, TransitionUp\n","")
for n in ["'PointTransformerLayer',","'PointTransformerLayerGlobal',","'PointTransformerBlock',","'TransitionDown',","'TransitionUp',"]:
    s=s.replace("    "+n+"\n","")
open(p,'w').write(s)
open('fairseq/modules/pointcloud/__init__.py','w').write('from .distance_attention import *\n')
print("FIX 1 applied (dropped unused torch_geometric dependency)")
PY

# FIX 2: hasattr -> getattr so the model can be built without a GPT checkpoint
sed -i 's/        if hasattr(args, "pretrained_gpt_checkpoint"):/        if getattr(args, "pretrained_gpt_checkpoint", None):/' \
  fairseq/models/tgt2drug/transformer_3d.py
echo "FIX 2 applied (clear error instead of a confusing one when no checkpoint is given)"

.venv/bin/python -c "import fairseq,torch,rdkit; from fairseq.tasks import TASK_REGISTRY; \
print('OK  torch',torch.__version__,'| cuda',torch.cuda.is_available(),'| translation_coord',('translation_coord' in TASK_REGISTRY))"
