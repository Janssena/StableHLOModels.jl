"""
Regenerate the committed fixtures in test/fixtures/ from real PyTorch (needs torch, torchax, jax,
safetensors). The Julia `import` tests read them with NO Python: each bundle carries PyTorch's own
outputs and gradients in ref.safetensors, so CI checks parity against PyTorch without running it.

    python test/python/make_fixtures.py
"""
import os
import sys

import numpy as np
import torch
from safetensors.numpy import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
import stablehlo_models_export as sme  # noqa: E402

FIX = os.path.join(HERE, "..", "fixtures")
C, N = 8, 5


class Block(torch.nn.Module):
    """x <- x + W2 gelu(W1 LayerNorm(x)); the structure of a transformer MLP sub-block."""

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(C)
        self.fc1 = torch.nn.Linear(C, 2 * C)
        self.fc2 = torch.nn.Linear(2 * C, C)
        # tanh in the module itself: the reference below must be the function that is exported, and the exporter
        # restores the module afterwards
        self.act = torch.nn.GELU(approximate="tanh")

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


def reference(model, x, ct, prefix=""):
    """PyTorch output and d<ct, y>/d(x, params), keyed for ref.safetensors."""
    x = x.clone().requires_grad_(True)
    model.zero_grad()
    y = model(x)
    (y * ct).sum().backward()
    ref = {"y": y.detach().numpy(), "ct": ct.numpy(), "x": x.detach().numpy(), "dx": x.grad.numpy()}
    for n, p in model.named_parameters():
        ref[f"d.{prefix}{n}"] = p.grad.numpy()
    return ref


def main():
    torch.manual_seed(0)
    x = torch.randn(N, C)
    ct = torch.randn(N, C)

    # a single exported module
    blk = Block()
    for p in blk.parameters():
        p.data.mul_(0.5)
    out = os.path.join(FIX, "torch_block.stablehlo")
    sme.export_torch(blk, (x,), out, input_names=["x"], output_names=["x"], force=True)
    ref = reference(blk, x, ct)
    save_file({k: np.ascontiguousarray(v) for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))

    # a stack of 3 distinct blocks, exported as one chunk of 1 (weights for all three alongside)
    torch.manual_seed(1)
    blocks = [Block() for _ in range(3)]
    stack = torch.nn.Sequential(*blocks)
    out = os.path.join(FIX, "torch_stack.stablehlo")
    sme.export_torch_stack(blocks, (x,), out, chunk_size=1, input_names=["x"], output_names=["x"], force=True)
    ref = reference(stack, x, ct)
    # Sequential names its children "0", "1", "2"; the bundle's weights read blocks.block_<i>.
    ref = {(k.replace(f"d.{i}.", f"d.blocks.block_{i + 1}.") if k.startswith("d.") else k): v
           for k, v in ref.items() for i in [int(k.split(".")[1]) if k.startswith("d.") else 0]}
    save_file({k: np.ascontiguousarray(v) for k, v in ref.items()}, os.path.join(out, "ref.safetensors"))
    print("wrote", FIX)


if __name__ == "__main__":
    main()
