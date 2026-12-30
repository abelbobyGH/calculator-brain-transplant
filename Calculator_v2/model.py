"""
DigitCalculator: a small ReLU MLP that maps one-hot digits to answer digits.

    x (63) -> Linear -> ReLU -> h1 -> Linear -> ReLU -> h2 -> Linear -> logits (42)

logits[:, :2]  = sign logits
logits[:, 2:]  = 4 x 10 digit logits (thousands .. units)

ReLU is used deliberately: a neuron is either silent (exactly 0) or firing,
which makes "which neurons fire" a well-defined question for probing.
All intermediate activations are returned by forward(..., return_acts=True).
"""
import torch
import torch.nn as nn

from dataset import INPUT_DIM, OUTPUT_DIM, N_OUT_DIGITS


class DigitCalculator(nn.Module):
    def __init__(self, hidden=(256, 256), input_dim=INPUT_DIM):
        super().__init__()
        self.hidden = tuple(hidden)
        self.input_dim = int(input_dim)          # 63 unsigned, 65 with sign inputs
        dims = [self.input_dim, *self.hidden]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.readout = nn.Linear(dims[-1], OUTPUT_DIM)

    def forward(self, x, return_acts=False):
        acts = {}
        h = x
        for i, layer in enumerate(self.layers, start=1):
            z = layer(h)
            h = torch.relu(z)
            if return_acts:
                acts[f"pre{i}"] = z   # pre-activation (can be negative)
                acts[f"h{i}"] = h     # post-ReLU (0 = silent, >0 = firing)
        logits = self.readout(h)
        return (logits, acts) if return_acts else logits

    @property
    def signed(self):
        return self.input_dim > INPUT_DIM

    @staticmethod
    def split_logits(logits):
        sign = logits[:, :2]
        digits = logits[:, 2:].reshape(-1, N_OUT_DIGITS, 10)
        return sign, digits

    @torch.no_grad()
    def predict(self, x):
        """Returns (N, 5) int tensor: [sign, d_thousands, d_hundreds, d_tens, d_units]."""
        sign, digits = self.split_logits(self(x))
        return torch.cat([sign.argmax(-1, keepdim=True), digits.argmax(-1)], dim=1)


def loss_fn(logits, y):
    sign, digits = DigitCalculator.split_logits(logits)
    loss = nn.functional.cross_entropy(sign, y[:, 0])
    loss = loss + nn.functional.cross_entropy(digits.reshape(-1, 10), y[:, 1:].reshape(-1)) * N_OUT_DIGITS
    return loss


def save_checkpoint(model, path, **meta):
    torch.save({"hidden": model.hidden, "input_dim": model.input_dim, "state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DigitCalculator(ck["hidden"], ck.get("input_dim", INPUT_DIM))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def add_inputs(model, new_input_dim, scale=0.05, seed=0):
    """
    Return a copy of `model` that accepts `new_input_dim` inputs. The extra input
    columns of the first layer get small RANDOM weights (not zeros). Because
    those inputs are 0 on every problem the old model could see (e.g. the sign
    inputs of non-negative operands), the copy gives exactly the same outputs
    on the old problem domain, yet every new weight is trainable and non-zero.
    """
    new = DigitCalculator(model.hidden, new_input_dim)
    new.load_state_dict({k: v for k, v in model.state_dict().items() if k != "layers.0.weight"}, strict=False)
    g = torch.Generator().manual_seed(seed)
    W_old = model.layers[0].weight
    extra = torch.randn(W_old.shape[0], new_input_dim - model.input_dim, generator=g) * scale * W_old.std()
    new.layers[0].weight.copy_(torch.cat([W_old, extra], dim=1))
    return new.eval()
