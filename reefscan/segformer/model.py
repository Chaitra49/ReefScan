"""
ReefScan India - SegFormer Model Module
Loads a pretrained SegFormer (trained on 3-channel RGB, ADE20k) and adapts
it for:
  - N-channel input (6 Sentinel-2 bands + 4 spectral indices, see config_seg)
  - 5-class output (healthy_coral, bleached_coral, algae, sand, water)

The first patch-embedding conv is replaced to accept N channels; its weights
are initialized by averaging the pretrained 3-channel RGB weights and tiling
them across the new channels (a standard, well-tested trick for adapting
RGB-pretrained CNNs/ViTs to multispectral input) rather than random init,
so training starts from a reasonable point instead of from scratch.
"""

import logging

import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation

from reefscan.segformer import config_seg as sconfig

logger = logging.getLogger(__name__)


def _adapt_first_conv(conv: nn.Conv2d, num_channels: int) -> nn.Conv2d:
    """Replace a Conv2d's input channels, reusing pretrained weights."""
    old_weight = conv.weight.data  # shape (out_c, 3, k, k)
    out_c, in_c, kh, kw = old_weight.shape

    new_conv = nn.Conv2d(
        num_channels, out_c, kernel_size=(kh, kw),
        stride=conv.stride, padding=conv.padding, bias=(conv.bias is not None),
    )

    # Average the pretrained RGB filters -> single-channel "template", then
    # tile it across all new input channels, scaled so activation magnitude
    # stays roughly similar to the original 3-channel case.
    avg_weight = old_weight.mean(dim=1, keepdim=True)  # (out_c, 1, k, k)
    tiled = avg_weight.repeat(1, num_channels, 1, 1) * (in_c / num_channels)
    new_conv.weight.data = tiled
    if conv.bias is not None:
        new_conv.bias.data = conv.bias.data.clone()

    return new_conv


def build_model(
    num_channels: int = sconfig.NUM_INPUT_CHANNELS,
    num_labels: int = sconfig.NUM_SEG_CLASSES,
    pretrained: str = sconfig.PRETRAINED_MODEL,
) -> SegformerForSemanticSegmentation:
    """
    Build a SegFormer model adapted for multispectral input and the 5-class
    habitat scheme.
    """
    id2label = {i: name for i, name in sconfig.SEG_CLASSES.items()}
    label2id = {name: i for i, name in id2label.items()}

    logger.info("Loading pretrained SegFormer weights from '%s' ...", pretrained)
    model = SegformerForSemanticSegmentation.from_pretrained(
        pretrained,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,  # decode_head classifier shape differs (5 vs original)
    )

    # Adapt the first patch-embedding conv for N input channels.
    if hasattr(model.segformer, "stages"):
        first_stage = model.segformer.stages[0].patch_embeddings
    elif hasattr(model.segformer, "encoder"):
        first_stage = model.segformer.encoder.patch_embeddings[0]
    else:
        first_stage = getattr(model.segformer, "patch_embeddings", None)

    old_conv = first_stage.proj
    if old_conv.in_channels != num_channels:
        logger.info(
            "Adapting first conv layer: %d -> %d input channels.",
            old_conv.in_channels, num_channels,
        )
        first_stage.proj = _adapt_first_conv(old_conv, num_channels)


    return model


def save_checkpoint(model: SegformerForSemanticSegmentation, path) -> None:
    path = str(path)
    torch.save(model.state_dict(), path)
    logger.info("Saved checkpoint to %s", path)


def load_checkpoint(
    path,
    num_channels: int = sconfig.NUM_INPUT_CHANNELS,
    num_labels: int = sconfig.NUM_SEG_CLASSES,
    device: str = "cpu",
) -> SegformerForSemanticSegmentation:
    model = build_model(num_channels=num_channels, num_labels=num_labels)
    state_dict = torch.load(str(path), map_location=device)

    # Remap keys between transformers v4 and v5 if needed
    model_keys = set(model.state_dict().keys())
    new_state_dict = {}
    for k, v in state_dict.items():
        if k in model_keys:
            new_state_dict[k] = v
        else:
            k_v5 = k
            if "encoder.patch_embeddings." in k:
                parts = k.split("encoder.patch_embeddings.")
                stage_idx = parts[1].split(".")[0]
                rest = ".".join(parts[1].split(".")[1:])
                k_v5 = f"{parts[0]}stages.{stage_idx}.patch_embeddings.{rest}"
            elif "encoder.block." in k:
                parts = k.split("encoder.block.")
                sub_parts = parts[1].split(".")
                stage_idx, block_idx = sub_parts[0], sub_parts[1]
                rest = ".".join(sub_parts[2:])
                k_v5 = f"{parts[0]}stages.{stage_idx}.blocks.{block_idx}.{rest}"
            elif "encoder.layer_norm." in k:
                parts = k.split("encoder.layer_norm.")
                stage_idx = parts[1].split(".")[0]
                rest = ".".join(parts[1].split(".")[1:])
                k_v5 = f"{parts[0]}stages.{stage_idx}.layer_norm.{rest}"
            elif "decode_head.linear_c." in k:
                k_v5 = k.replace("decode_head.linear_c.", "decode_head.linear_projections.")

            if k_v5 in model_keys:
                new_state_dict[k_v5] = v
            else:
                new_state_dict[k] = v

    try:
        model.load_state_dict(new_state_dict)
    except Exception as e:
        logger.warning("Strict state_dict load failed (%s) -- loading with strict=False", e)
        model.load_state_dict(new_state_dict, strict=False)

    model.to(device)
    model.eval()
    logger.info("Loaded checkpoint from %s", path)
    return model

