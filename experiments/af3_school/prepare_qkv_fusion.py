"""Create an isolated xfold CPU variant with fused Q/K/V projection GEMM."""

from pathlib import Path
import shutil

base = Path.home() / "bishe"
source = base / "xfold-cpu-recycle11-noise"
target = base / "xfold-cpu-recycle11-noise-qkv"
if target.exists():
    raise SystemExit(f"Target exists: {target}")
shutil.copytree(source, target)
file = target / "xfold/nn/diffusion_transformer.py"
content = file.read_text()

before = (
    "        self.v_projection = nn.Linear(self.c_x, self.c_x, bias=False)\n\n"
    "        self.gating_query = nn.Linear(self.c_x, self.c_x, bias=False)\n"
)
after = (
    "        self.v_projection = nn.Linear(self.c_x, self.c_x, bias=False)\n"
    "        self._fused_qkv_weight = None\n"
    "        self._fused_qkv_bias = None\n\n"
    "        self.gating_query = nn.Linear(self.c_x, self.c_x, bias=False)\n"
)
if content.count(before) != 1:
    raise SystemExit("Could not find SelfAttention projection initialization")
content = content.replace(before, after, 1)

before = (
    "        q = self.q_projection(x)\n"
    "        k = self.k_projection(x)\n"
    "        v = self.v_projection(x)\n"
)
after = (
    "        if self._fused_qkv_weight is None:\n"
    "            self._fused_qkv_weight = torch.cat((\n"
    "                self.q_projection.weight,\n"
    "                self.k_projection.weight,\n"
    "                self.v_projection.weight,\n"
    "            ), dim=0).contiguous()\n"
    "            self._fused_qkv_bias = torch.cat((\n"
    "                self.q_projection.bias,\n"
    "                torch.zeros_like(self.q_projection.bias),\n"
    "                torch.zeros_like(self.q_projection.bias),\n"
    "            ), dim=0)\n"
    "        q, k, v = F.linear(\n"
    "            x, self._fused_qkv_weight, self._fused_qkv_bias\n"
    "        ).chunk(3, dim=-1)\n"
)
if content.count(before) != 1:
    raise SystemExit("Could not find SelfAttention Q/K/V forward calls")
file.write_text(content.replace(before, after, 1))
print(target)
