"""Export the official Clef-2 modules once for in-process LibTorch inference."""

import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class DecisionHead(nn.Module):
    def __init__(self, source):
        super().__init__()
        for name, module in source.named_children():
            self.add_module(name, module)
        for name, param in source.named_parameters(recurse=False):
            self.register_parameter(name, param)

    def forward(
        self,
        hidden: torch.Tensor,
        lexical_rows: torch.Tensor,
        questions: list[list[int]],
        options: list[list[int]],
    ) -> torch.Tensor:
        # Metadata stays on the host. The last two columns delimit option groups.
        h = self.hidden_norm(hidden)
        memory = self.memory_projection(h)[None]
        q = torch.stack([h[r[0] : r[1]].mean(0) for r in questions])
        context = torch.stack([h[r[0] : r[1]].mean(0) for r in options])
        lexical = torch.stack([lexical_rows[r[0] : r[1]].mean(0) for r in options])
        types = torch.tensor([r[2] for r in questions], device=h.device)
        owners = torch.tensor([r[2] for r in options], device=h.device)
        routed = (
            self.option_context_projection(context)
            + self.option_lexical_projection(lexical)
            + self.option_question_projection(q)[owners]
        )[None]
        for evidence in self.evidence_layers:
            routed = evidence(routed, memory)
        base = self.question_projection(q)
        summaries = torch.jit.annotate(list[torch.Tensor], [])
        for i, row in enumerate(questions):
            group = routed[0, row[3] : row[4]]
            weights = (group @ base[i] / math.sqrt(float(group.size(-1)))).softmax(0)
            summaries.append((weights[:, None] * group).sum(0))
        fields = (
            base
            + self.option_summary_norm(torch.stack(summaries))
            + self.global_projection(h[-1])
            + self.type_embedding(types)
        )[None]
        for decoder in self.layers:
            fields = decoder(fields, memory)
        f = self.field_norm(fields[0])[owners]
        o = self.option_norm(routed[0])
        anchors = F.normalize(q + h[-1], dim=-1)[owners]
        prior = (F.normalize(lexical, dim=-1) * anchors).sum(-1)
        features = torch.cat([f, o, f * o, (f - o).abs()], -1)
        residual = self.residual_scorer(features).squeeze(-1)
        cosine = F.cosine_similarity(f, o, dim=-1)
        joint = (
            self.joint_logit_scale.clamp(max=math.log(100.0)).exp() * cosine + residual
        )
        return (
            self.prior_logit_scale.clamp(max=math.log(100.0)).exp() * prior
            + self.residual_gate.sigmoid() * joint
        )


def reference(root):
    sys.path.insert(0, str(root.resolve()))
    import joint_schema_model as ref

    source = ref.JointSchemaHead(
        **json.loads((root / "joint_head_config.json").read_text())
    )
    source.load_state_dict(load_file(root / "joint_head.safetensors"))
    return ref, source.eval()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    _, head = reference(root)
    torch.jit.script(DecisionHead(head).eval()).save(str(root / "clef.pt"))
