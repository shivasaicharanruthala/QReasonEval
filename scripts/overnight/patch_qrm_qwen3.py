"""Make a copy of the qrm AWQ code that also accepts Qwen3 (Qwen3 decoder layers have the same linear layout
as Qwen2 for AWQ's scaling groups: input_layernorm -> q/k/v, v -> o, post_attention_layernorm -> gate/up,
up -> down; the extra q_norm/k_norm sit after the projections and are not touched). The original clone is
left as is. Usage: python patch_qrm_qwen3.py /workspace/qrm /root/qrm3
"""
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for p in src.iterdir():          # code is copied, the large folders are linked
    if p.name in ("methods",):
        shutil.copytree(p, dst / p.name)
    else:
        (dst / p.name).symlink_to(p)

pq = dst / "methods/awq/pre_quant.py"
s = pq.read_text()
s = s.replace("from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM",
              "from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM\n"
              "from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM", 1)
n = s.count("isinstance(model, Qwen2ForCausalLM)")
s = s.replace("isinstance(model, Qwen2ForCausalLM)", "isinstance(model, (Qwen2ForCausalLM, Qwen3ForCausalLM))")
pq.write_text(s)

au = dst / "methods/awq/auto_scale.py"
t = au.read_text()
t = t.replace("from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm",
              "from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm\n"
              "from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm", 1)
m = t.count("isinstance(module, Qwen2DecoderLayer)") + t.count("Qwen2RMSNorm)")
t = t.replace("isinstance(module, Qwen2DecoderLayer)", "isinstance(module, (Qwen2DecoderLayer, Qwen3DecoderLayer))")
t = t.replace("Qwen2RMSNorm)", "Qwen2RMSNorm, Qwen3RMSNorm)")
au.write_text(t)
assert n >= 2 and m >= 2, (n, m)
print(f"patched: pre_quant {n} checks, auto_scale {m} checks -> {dst}")
