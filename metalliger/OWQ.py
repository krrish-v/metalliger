import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration


def unpack_uint8_fallback(qweight: torch.Tensor, bits: int, n_quant: int) -> torch.Tensor:
    out_features = qweight.shape[0]
    if bits == 4:
        low = qweight & 0x0F
        high = qweight >> 4
        return torch.stack((low, high), dim=-1).reshape(out_features, -1)[:, :n_quant]
    if bits == 3:
        b = qweight.view(out_features, -1, 3)
        b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
        q0 = b0 & 0x07
        q1 = (b0 >> 3) & 0x07
        q2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
        q3 = (b1 >> 1) & 0x07
        q4 = (b1 >> 4) & 0x07
        q5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
        q6 = (b2 >> 2) & 0x07
        q7 = (b2 >> 5) & 0x07
        return torch.stack((q0, q1, q2, q3, q4, q5, q6, q7), dim=-1).reshape(out_features, -1)[:, :n_quant]
    raise ValueError(f"Unsupported bits={bits}")


class OWQLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_quant: int,
        n_outlier: int,
        bits: int = 4,
        group_size: int = 128,
        has_bias: bool = False,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_quant = n_quant
        self.n_outlier = n_outlier
        self.bits = bits
        self.group_size = group_size
        self.n_groups = math.ceil(n_quant / group_size) if group_size > 0 else 1
        self._fast_padded = False

        packed_cols = math.ceil(n_quant / 2) if bits == 4 else math.ceil(n_quant / 8) * 3
        self.register_buffer("qweight", torch.empty((out_features, packed_cols), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, self.n_groups), dtype=dtype))
        self.register_buffer("min_vals", torch.empty((out_features, self.n_groups), dtype=dtype))
        self.register_buffer("w_outlier", torch.empty((out_features, n_outlier), dtype=dtype))
        self.register_buffer("quant_idx", torch.empty((n_quant,), dtype=torch.int64))
        self.register_buffer("outlier_idx", torch.empty((n_outlier,), dtype=torch.int64))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=dtype))
        else:
            self.bias = None

    @torch.no_grad()
    def prepare_fast_unpack(self, compute_dtype: torch.dtype = torch.float16) -> None:
        """Pre-pad qweight once so forward() avoids F.pad and torch.stack."""
        self.scales = self.scales.to(compute_dtype).contiguous()
        self.min_vals = self.min_vals.to(compute_dtype).contiguous()
        self.w_outlier = self.w_outlier.to(compute_dtype).contiguous()
        if self.bias is not None:
            self.bias = self.bias.to(compute_dtype).contiguous()

        if self.group_size > 0:
            padded_quant = self.n_groups * self.group_size
            if self.bits == 4 and self.group_size % 2 == 0:
                target_cols = padded_quant // 2
                pad_bytes = target_cols - self.qweight.shape[1]
                if pad_bytes > 0:
                    self.qweight = F.pad(self.qweight, (0, pad_bytes)).contiguous()
                self._fast_padded = True
            elif self.bits == 3 and self.group_size % 8 == 0:
                target_cols = (padded_quant // 8) * 3
                pad_bytes = target_cols - self.qweight.shape[1]
                if pad_bytes > 0:
                    self.qweight = F.pad(self.qweight, (0, pad_bytes)).contiguous()
                self._fast_padded = True

    def _dequantize(self) -> torch.Tensor:
        if self._fast_padded:
            w = torch.empty(
                (self.out_features, self.n_groups, self.group_size),
                dtype=self.scales.dtype,
                device=self.qweight.device,
            )
            if self.bits == 4:
                qw = self.qweight.view(self.out_features, self.n_groups, self.group_size // 2)
                w[..., 0::2] = qw & 0x0F
                w[..., 1::2] = qw >> 4
            else:  # 3-bit
                b = self.qweight.view(self.out_features, self.n_groups, self.group_size // 8, 3)
                b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
                w8 = w.view(self.out_features, self.n_groups, self.group_size // 8, 8)
                w8[..., 0] = b0 & 0x07
                w8[..., 1] = (b0 >> 3) & 0x07
                w8[..., 2] = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
                w8[..., 3] = (b1 >> 1) & 0x07
                w8[..., 4] = (b1 >> 4) & 0x07
                w8[..., 5] = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
                w8[..., 6] = (b2 >> 2) & 0x07
                w8[..., 7] = (b2 >> 5) & 0x07

            w.mul_(self.scales.unsqueeze(-1)).add_(self.min_vals.unsqueeze(-1))
            return w.view(self.out_features, -1)[:, :self.n_quant]

        # Generic fallback when group_size <= 0 or non-standard group alignment
        q = unpack_uint8_fallback(self.qweight, self.bits, self.n_quant).to(self.scales.dtype)
        if self.group_size > 0:
            pad = self.n_groups * self.group_size - self.n_quant
            if pad > 0:
                q = F.pad(q, (0, pad))
            q = q.view(self.out_features, self.n_groups, self.group_size)
            q.mul_(self.scales.unsqueeze(-1)).add_(self.min_vals.unsqueeze(-1))
            return q.view(self.out_features, -1)[:, :self.n_quant]
        return q.mul_(self.scales).add_(self.min_vals)

    @torch.no_grad()
    def to_linear(self, compute_dtype: torch.dtype = torch.float16) -> nn.Linear:
        """Dequantize once and merge quantized + FP16 outlier columns into nn.Linear."""
        w_q = self._dequantize().to(compute_dtype)
        w_full = torch.empty((self.out_features, self.in_features), dtype=compute_dtype, device=w_q.device)
        w_full.index_copy_(1, self.quant_idx, w_q)
        if self.n_outlier > 0:
            w_full.index_copy_(1, self.outlier_idx, self.w_outlier.to(compute_dtype))

        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=w_q.device,
            dtype=compute_dtype,
        )
        linear.weight.copy_(w_full)
        if self.bias is not None:
            linear.bias.copy_(self.bias.to(compute_dtype))
        return linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self._dequantize()
        bias = self.bias
        if w_q.dtype != x.dtype:
            w_q = w_q.to(x.dtype)
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)

        out = F.linear(x.index_select(-1, self.quant_idx), w_q, bias)
        if self.n_outlier > 0:
            w_o = self.w_outlier if self.w_outlier.dtype == x.dtype else self.w_outlier.to(x.dtype)
            out = out + F.linear(x.index_select(-1, self.outlier_idx), w_o, None)
        return out


def set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def load_model(
    model_dir: str,
    device: str,
    compute_dtype: torch.dtype = torch.float16,
    merge_weights: bool = True,
):
    with open(os.path.join(model_dir, "owq_config.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    storage_dtype = getattr(torch, meta["storage_dtype"])
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)

    # Allocate skeleton in compute_dtype directly to cut CPU RAM and init time
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(compute_dtype)
    try:
        model = Qwen3VLForConditionalGeneration(config)
    finally:
        torch.set_default_dtype(prev_dtype)

    owq_layers = {}
    for full_name, spec in meta["layers"].items():
        layer = OWQLinear(
            in_features=spec["in_features"],
            out_features=spec["out_features"],
            n_quant=spec["n_quant"],
            n_outlier=spec["n_outlier"],
            bits=spec["bits"],
            group_size=spec["group_size"],
            has_bias=spec["has_bias"],
            dtype=storage_dtype,
        )
        set_submodule(model, full_name, layer)
        owq_layers[full_name] = layer

    sd = load_file(os.path.join(model_dir, "model.safetensors"), device="cpu")
    model.load_state_dict(sd, strict=True)
    del sd

    for full_name, layer in owq_layers.items():
        if merge_weights:
            set_submodule(model, full_name, layer.to_linear(compute_dtype=compute_dtype))
        else:
            layer.prepare_fast_unpack(compute_dtype=compute_dtype)

    model.to(device=device, dtype=compute_dtype).eval()
    return model, processor