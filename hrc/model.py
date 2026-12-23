"""One causal history per decision. Candidate slots share all parameters."""

import torch
from torch import nn
from torch.nn import functional as F

from .protocol import PHASES, RGB_DIM, SENSORS, WINDOW

VARIANTS = (
    "mlp",
    "gru",
    "transformer",
    "temporal_channel",
    "clip_transformer",
    "clip_modality",
    "clip_cross",
)
# Optional instance heads share the additive CLIP Transformer backbone.
INSTANCE_VARIANTS = ("clip_relative", "clip_instance")
# Additive CLIP controls. Keep the 3D tracking flag shared with the retained
# wrist modality. The uv-valid flag belongs to position alone.
REMOVED_CHANNELS = {
    "clip_no_gaze": tuple(range(4)),
    "clip_no_position": tuple(i + k for i in (12, 24) for k in range(1, 7)),
    "clip_no_orientation": tuple(i + k for i in (12, 24) for k in range(7, 11)),
    "clip_no_vio": tuple(range(4, 12)),
}
SIGNAL_VARIANTS = (*REMOVED_CHANNELS, "clip_no_context")
GROUPS = (slice(0, 4), slice(4, 12), slice(12, 24), slice(24, 36))


def transformer(width):
    layer = nn.TransformerEncoderLayer(
        width, 4, width * 2, dropout=0.1, activation="gelu", batch_first=True
    )
    return nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)


class JointPredictor(nn.Module):
    def __init__(self, variant, width=48):
        super().__init__()
        if variant not in (*VARIANTS, *INSTANCE_VARIANTS, *SIGNAL_VARIANTS, "learned"):
            raise ValueError("Unknown architecture")
        self.variant = variant
        if variant in REMOVED_CHANNELS:
            keep = torch.ones(len(SENSORS))
            keep[list(REMOVED_CHANNELS[variant])] = 0
            self.register_buffer("keep", keep, persistent=False)
        self.uses_rgb = variant.startswith("clip_") or variant == "learned"
        self.object_token = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))
        self.input = nn.LayerNorm(width)
        self.time = nn.Parameter(torch.zeros(WINDOW, width))
        self.help = nn.Linear(width, 2)
        self.phase = nn.Linear(width, 2)
        self.hand = nn.Linear(width, 2)
        self.object_query = nn.Linear(width, width)
        if variant == "clip_modality":
            self.groups = nn.ModuleList(nn.Linear(s.stop - s.start, width) for s in GROUPS)
            self.weights = nn.Linear(6 * width, 6)
        else:
            self.sensor = nn.Linear(len(SENSORS), width)
        if variant == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(WINDOW * width, width),
                nn.GELU(),
                nn.LayerNorm(width),
            )
        elif variant == "gru":
            self.encoder = nn.GRU(width, width, batch_first=True)
        else:
            self.encoder = transformer(width)
        if self.uses_rgb:
            self.rgb = nn.Linear(RGB_DIM + 1, width)
        if variant == "temporal_channel":
            self.channel = nn.Linear(WINDOW, width)
            self.identity = nn.Parameter(0.02 * torch.randn(1, len(SENSORS) + width, width))
            self.channel_encoder = transformer(width)
            self.mix = nn.Linear(2 * width, 2)
        if variant == "clip_cross":
            self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
            self.norm = nn.LayerNorm(width)
        if variant == "clip_relative":
            self.relative = nn.Sequential(
                nn.Linear(3, width), nn.GELU(), nn.Linear(width, 1, bias=False)
            )
        if variant == "clip_instance":
            self.instance = nn.MultiheadAttention(width, 4, batch_first=True)
        if variant == "learned":
            # Strict inference compatibility with the archived pilot.
            self.refine = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Linear(width * 2, width),
            )
            self.gate = nn.Linear(width, width)

    def fuse(self, sensor, pooled, valid, visual, rgb_valid):
        if self.variant == "clip_modality":
            groups = [layer(sensor[..., s]) for s, layer in zip(GROUPS, self.groups)]
            values = torch.stack([*groups, pooled, visual], dim=2)
            available = torch.stack(
                [
                    sensor[..., 2] > 0,
                    sensor[..., 11] > 0,
                    sensor[..., 12] > 0,
                    sensor[..., 24] > 0,
                    valid.any(-1),
                    rgb_valid.bool(),
                ],
                dim=2,
            )
            values = values.masked_fill(~available.unsqueeze(-1), 0)
            logits = self.weights(values.flatten(2)).masked_fill(
                ~available, torch.finfo(values.dtype).min
            )
            return (values * logits.softmax(-1).unsqueeze(-1)).sum(2)
        x = self.sensor(sensor) + pooled
        if self.variant == "clip_cross":
            # Queries are sensor/object ticks. Keys and values are valid CLIP ticks.
            # Unmask a dummy key for empty rows and zero the resulting attention.
            padding = ~rgb_valid.bool()
            empty = padding.all(1)
            padding[empty, 0] = False
            memory = visual + self.time
            context, _ = self.cross(
                x + self.time, memory, memory, key_padding_mask=padding, need_weights=False
            )
            return self.norm(x + context.masked_fill(empty[:, None, None], 0))
        return x if visual is None else x + visual

    def forward(self, rgb, rgb_valid, sensor, candidates):
        if self.variant in REMOVED_CHANNELS:
            sensor = sensor * self.keep
        valid = candidates[..., 2] > 0
        tokens = self.object_token(candidates[..., :2]).masked_fill(~valid.unsqueeze(-1), 0)
        pooled = tokens.sum(2) / valid.sum(2, keepdim=True).clamp_min(1)
        if self.variant == "clip_no_context":
            # The final instance scorer still needs the current candidate set.
            pooled = torch.zeros_like(pooled)
        visual = None
        if self.uses_rgb:
            flag = rgb_valid.unsqueeze(-1)
            visual = self.rgb(torch.cat([rgb * flag, flag], dim=-1))
        x = self.fuse(sensor, pooled, valid, visual, rgb_valid)
        seq = self.encoder(self.input(x) + self.time)
        if self.variant == "mlp":
            z = seq
        elif self.variant == "gru":
            z = seq[0][:, -1]
        else:
            z = seq[:, -1]
        if self.variant == "temporal_channel":
            channels = self.channel(torch.cat([sensor, pooled], -1).transpose(1, 2))
            channel = self.channel_encoder(channels + self.identity).mean(1)
            weights = self.mix(torch.cat([z, channel], -1)).softmax(-1)
            z = z * weights[:, :1] + channel * weights[:, 1:]
        if self.variant == "learned":
            z = z + torch.sigmoid(self.gate(z)) * self.refine(z)
        root = self.help(z).log_softmax(-1)
        task = self.phase(z).log_softmax(-1)
        log_phase = torch.cat([root[:, :1], root[:, 1:] + task], dim=-1)
        current = tokens[:, -1]
        if self.variant == "clip_instance":
            # Each centre queries the observed history, without any slot embedding.
            context, _ = self.instance(current, seq, seq, need_weights=False)
            current = current + context
        scores = (current * self.object_query(z).unsqueeze(1)).sum(-1) / z.shape[-1] ** 0.5
        if self.variant == "clip_relative":
            offset = candidates[:, -1, :, :2] - sensor[:, -1, None, :2]
            distance2 = offset.square().sum(-1, keepdim=True)
            bias = self.relative(torch.cat([offset, distance2], -1)).squeeze(-1)
            scores = scores + bias * sensor[:, -1, 2:3]
        visible = valid[:, -1]
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        return {
            "log_phase": log_phase,
            "hand": self.hand(z),
            "object": scores,
            "visible": visible,
            "hidden": z,
        }


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    if cfg.get("protocol") != "hrc-v1" and (
        cfg["variant"] != "learned" or cfg.get("ablation") != "full"
    ):
        raise ValueError("Expected a benchmark checkpoint or the original full learned pilot")
    model = JointPredictor(cfg["variant"], cfg.get("width", 48)).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg


def decode(output, candidates):
    """Object probabilities are conditional on current visible instances. Empty rows abstain."""
    probs = output["object"].softmax(-1) * output["visible"]
    index = probs.argmax(-1)
    rows = torch.arange(len(index), device=index.device)
    has_candidate = output["visible"].any(-1)
    xy = candidates[rows, -1, index, :2].masked_fill(~has_candidate[:, None], float("nan"))
    return {
        "phase": output["log_phase"].exp(),
        "hand": output["hand"].softmax(-1),
        "object_index": index.masked_fill(~has_candidate, -1),
        "object_xy": xy,
        "object_probability": probs[rows, index],
        "has_candidate": has_candidate,
    }


@torch.inference_mode()
def decisions(output, candidates, scope):
    """Make JSON-compatible decisions, after scoring all three heads independently."""
    data = decode(output, candidates)
    rows = []
    for i, phase_id in enumerate(data["phase"].argmax(-1).tolist()):
        phase = PHASES[phase_id]
        row = {
            "intention": phase,
            "action_probability": float(data["phase"][i, phase_id]),
            "intention_probabilities": dict(zip(PHASES, data["phase"][i].tolist())),
            "selected_object": None,
            "receiving_hand": None,
        }
        if (phase == "fetch" or (phase == "handover" and scope == "fetch-handover")) and data[
            "has_candidate"
        ][i]:
            row["selected_object"] = {
                "candidate_index": int(data["object_index"][i]),
                "uv": data["object_xy"][i].tolist(),
                "selection_probability": float(data["object_probability"][i]),
            }
        if phase == "handover":
            side = int(data["hand"][i].argmax())
            row["receiving_hand"] = {
                "side": ("left", "right")[side],
                "probability": float(data["hand"][i, side]),
            }
        rows.append(row)
    return rows


def supervision(output, phase, hand, target, scope):
    annotated = (target >= 0) & ((phase == 1) | ((scope == "fetch-handover") & (phase == 2)))
    selected = annotated & output["visible"].gather(1, target.clamp_min(0)[:, None]).squeeze(1)
    with_hand = (phase == 2) & (hand >= 0)
    return annotated, selected, with_hand


def objective(output, phase, hand, target, scope):
    _, selected, with_hand = supervision(output, phase, hand, target, scope)
    loss = F.nll_loss(output["log_phase"], phase)
    if selected.any():
        loss = loss + F.cross_entropy(output["object"][selected], target[selected])
    if with_hand.any():
        loss = loss + F.cross_entropy(output["hand"][with_hand], hand[with_hand])
    return loss
