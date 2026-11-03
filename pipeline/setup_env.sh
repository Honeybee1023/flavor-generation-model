#!/bin/bash
# One-time setup. Creates a Python 3.9 env and applies the two fixes the repo needs.
set -e
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; fi
uv venv --python 3.9 .venv
# CPU torch; for GPU use: uv pip install torch==2.3.0 (default wheel is cu121)
uv pip install --python .venv/bin/python torch==2.3.0 numpy==1.26.4 einops tensorboardX rdkit==2024.3.1
uv pip install --python .venv/bin/python -e ".[chem]"
# scipy is needed by the pocket-extraction path (coordinate_utils.binding_site_utils).
# Molecule-only runs never import it, so it is missing from the [chem] extra; without
# it, anything that reads a protein structure dies on "No module named 'scipy'".
uv pip install --python .venv/bin/python scipy==1.13.1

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

# FIX 2: hasattr -> getattr in two places so the model builds without a checkpoint.
# Both pretrained_model_checkpoint (line ~205) and pretrained_gpt_checkpoint (line ~539)
# use hasattr, which is true even when the value is None/empty, causing a confusing
# "missing seek method" error.
python3 - <<'PY2'
p = 'fairseq/models/tgt2drug/transformer_3d.py'
s = open(p).read()
s = s.replace(
    'if hasattr(args, "pretrained_model_checkpoint"):',
    'if getattr(args, "pretrained_model_checkpoint", None):')
s = s.replace(
    'if hasattr(args, "pretrained_gpt_checkpoint"):',
    'if getattr(args, "pretrained_gpt_checkpoint", None):')
open(p, 'w').write(s)
print("FIX 2 applied (hasattr -> getattr for both checkpoint loaders)")
PY2

.venv/bin/python -c "import fairseq,torch,rdkit; from fairseq.tasks import TASK_REGISTRY; \
print('OK  torch',torch.__version__,'| cuda',torch.cuda.is_available(),'| translation_coord',('translation_coord' in TASK_REGISTRY))"
