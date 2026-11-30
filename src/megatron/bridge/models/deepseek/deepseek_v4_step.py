# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DSv4-specific training step with contiguous CP partition support.

DSv4 hybrid attention uses a CSA (Compressed Sparse Attention) compressor that
exchanges boundary hidden states between adjacent CP ranks. This requires
contiguous token assignment (each rank gets a consecutive slice), unlike the
default zigzag interleaved assignment used by standard causal models.

At CP>1, this step requires packed THD metadata and both native model fields
attention_cp_layout=linear_cp_layout='contiguous'. Non-packed batches and
zigzag layouts are rejected; there is no fallback to the standard zigzag CP
partitioner. A legacy dev-only cp_partition_mode setting is not sufficient.
With development MCore and DSV4_ZZ=1 the model config carries
cp_partition_mode='headtail' (attention_cp_layout stays 'contiguous'): each CP
rank then takes chunks r and 2*cp_size-1-r of the pack instead of one slice.
Use --step-func dsv4_step with a packed dataset. MCore's native DSv4 packed-CP
support validates the supported model topology.
"""

import inspect
import logging
from typing import Iterable

import torch
from megatron.core import parallel_state
from megatron.core.models.gpt import GPTModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.utils import get_batch_on_this_cp_rank

from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.gpt_step import (
    _create_loss_function,
    _current_stage_needs_mtp_inputs_from_layout,
    _forward_step_common,
    _has_packed_sequence_metadata,
    _middle_pp_stage_needs_batch,
    get_batch_from_iterator,
)
from megatron.bridge.training.state import GlobalState
from megatron.bridge.utils.common_utils import warn_rank_0


try:
    from megatron.core.context_parallel_layout import finalize_packed_seq_params
except ImportError:
    # Older MCore releases do not expose precomputed THD CP layout routes.
    finalize_packed_seq_params = None

# Development MCore carries the CP layout on PackedSeqParams and prebuilds THD CP routes per
# microbatch; main MCore takes the layout from the model config only.
_DEV_MCORE_PACKED_CP = hasattr(PackedSeqParams, "cp_partition_mode")
# Older MCore finalize_packed_seq_params cannot take a host copy of the route boundaries.
_FINALIZE_PARAMS = (
    inspect.signature(finalize_packed_seq_params).parameters if finalize_packed_seq_params is not None else {}
)
_FINALIZE_ACCEPTS_CU_SEQLENS_HOST = "cu_seqlens_host" in _FINALIZE_PARAMS
_FINALIZE_ACCEPTS_CU_SEQLENS_KV_HOST = "cu_seqlens_kv_host" in _FINALIZE_PARAMS
# Device keys whose pinned CPU source get_batch_from_iterator keeps as "<key>_host" for packed
# contiguous CP, so the THD CP route can be built from host boundaries without a device-to-host sync.
_DSV4_HOST_COPY_KEYS = ("cu_seqlens_q_padded", "cu_seqlens_q", "cu_seqlens_kv_padded", "cu_seqlens_kv")
_DSV4_HOST_CU_SEQLENS_KEYS = tuple(f"{key}_host" for key in _DSV4_HOST_COPY_KEYS)
_warned_host_cu_seqlens_unused = False

logger = logging.getLogger(__name__)

# Keep global packed boundaries for every pipeline stage. CP layout is a model
# configuration field on main, not a PackedSeqParams field.
_DSV4_CURRENT_PACKED_SEQ_PARAM_KEYS = (
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "cu_seqlens_q_padded",
    "cu_seqlens_kv_padded",
    "max_seqlen_q",
    "max_seqlen_kv",
    "pad_between_seqs",
    "total_tokens",
    # Development MCore only (see _DEV_MCORE_PACKED_CP): forwarded as the Oct-28 DSv4 step did.
    "padding_mask",
    "cp_partition_mode",
    "cu_seqlens_q_padded_host",
    "cu_seqlens_q_host",
    "cu_seqlens_kv_padded_host",
    "cu_seqlens_kv_host",
)
_DSV4_LEGACY_PACKED_SEQ_PARAM_KEYS = (
    "cu_seqlens",
    "cu_seqlens_unpadded",
    "cu_seqlens_argmin",
    "max_seqlen",
    "cu_seqlens_unpadded_argmin",
    "total_tokens",
)


def _packed_metadata_for_forward(batch: dict) -> dict | None:
    """Extract global packed-sequence boundaries for native DSv4 attention.

    Unlike gpt_step, this does not forward ``padding_mask`` to the model, so
    MoE router statistics still count alignment padding in DSv4 packed batches. With development
    MCore, ``padding_mask``, ``cp_partition_mode`` and host boundary copies are forwarded as well.
    """
    if batch.get("cu_seqlens_q") is not None:
        keys = _DSV4_CURRENT_PACKED_SEQ_PARAM_KEYS
        if not _DEV_MCORE_PACKED_CP:
            keys = tuple(k for k in keys if k != "padding_mask")
        return {k: batch[k] for k in keys if batch.get(k) is not None}
    if batch.get("cu_seqlens") is not None:
        return {k: batch[k] for k in _DSV4_LEGACY_PACKED_SEQ_PARAM_KEYS if batch.get(k) is not None}
    return None


# Sequence-length metadata keys — excluded from token-dimension slicing.
_SEQLEN_KEYS = frozenset(
    {
        "cu_seqlens",
        "cu_seqlens_unpadded",
        "cu_seqlens_argmin",
        "cu_seqlens_unpadded_argmin",
        "max_seqlen",
        "cu_seqlens_q",
        "cu_seqlens_kv",
        "cu_seqlens_q_padded",
        "cu_seqlens_kv_padded",
        "max_seqlen_q",
        "max_seqlen_kv",
        "token_count",
        "attention_mask",
        "total_tokens",
        "pad_between_seqs",
        "cp_partition_mode",
        # Host copies of global boundaries; never sliced or used as the data tensor.
        "cu_seqlens_q_padded_host",
        "cu_seqlens_q_host",
        "cu_seqlens_kv_padded_host",
        "cu_seqlens_kv_host",
    }
)

# These are the sequence-shaped fields selected by get_batch_from_iterator.
# padding_mask follows tokens; attention_mask is retained as global metadata.
_TOKEN_KEYS = ("tokens", "labels", "loss_mask", "position_ids", "padding_mask")


def _partition_packed_batch_contiguous(
    batch: dict[str, torch.Tensor], cp_size: int, cp_rank: int | None = None
) -> dict[str, torch.Tensor]:
    """Slice a consecutive [start, end) token window for this CP rank.

    Only tokens, labels, loss_mask, position_ids, and padding_mask are sliced.
    Sequence-length metadata (cu_seqlens, max_seqlen, ...) is intentionally kept
    at global values — the DSv4 CSA compressor needs global sequence boundaries to
    correctly exchange boundary hidden states between adjacent CP ranks.
    This mirrors how zigzag mode leaves cu_seqlens untouched.

    The packed sequence length must be divisible by cp_size — ensure
    packed_sequence_size = N * cp_size when running pack_sft_data.
    """
    cp_rank = parallel_state.get_context_parallel_rank() if cp_rank is None else cp_rank
    if not 0 <= cp_rank < cp_size:
        raise ValueError("CP rank must be within its explicit process group.")

    unexpected = [k for k, v in batch.items() if v is not None and k not in _SEQLEN_KEYS and k not in _TOKEN_KEYS]
    if unexpected:
        raise ValueError(f"Unsupported populated packed batch fields: {unexpected}.")
    _data_val = next((batch[k] for k in _TOKEN_KEYS if batch.get(k) is not None), None)
    if _data_val is None:
        return batch  # middle PP stage with no data tensors — nothing to slice

    if not isinstance(_data_val, torch.Tensor) or _data_val.ndim != 2 or _data_val.size(0) != 1:
        raise ValueError("DSv4 packed CP requires micro-batch size 1 and [1, tokens] data tensors.")
    total_tokens = _data_val.size(1)
    if total_tokens % cp_size != 0:
        raise RuntimeError(
            f"Contiguous CP partitioning requires packed sequence length ({total_tokens}) "
            f"to be divisible by cp_size ({cp_size}). "
            "Set packed_sequence_size to a multiple of cp_size when running pack_sft_data."
        )
    local_len = total_tokens // cp_size
    start = cp_rank * local_len
    end = start + local_len

    for key in _TOKEN_KEYS:
        val = batch.get(key)
        if val is None:
            continue
        if not isinstance(val, torch.Tensor) or val.ndim != 2 or val.shape != _data_val.shape:
            raise ValueError(f"Packed data field {key!r} must match the global [1, tokens] shape.")
        batch[key] = val[:, start:end].contiguous()

    return batch


def _partition_packed_batch_headtail(
    batch: dict[str, torch.Tensor], cp_size: int, cp_rank: int
) -> dict[str, torch.Tensor]:
    """DSV4_ZZ head/tail CP slicing: rank r takes chunks r and 2*cp_size-1-r of the pack.

    Development MCore switches a DSv4 contiguous-CP config to ``cp_partition_mode='headtail'``
    when ``DSV4_ZZ=1``. The packed buffer is cut into ``2 * cp_size`` equal chunks whatever the
    document boundaries (per-pack head/tail; equal to TE per-document zigzag on single-document
    packs). The same token fields as the contiguous mode are sliced and sequence-length metadata
    stays global.
    """
    if not 0 <= cp_rank < cp_size:
        raise ValueError("CP rank must be within its explicit process group.")
    unexpected = [k for k, v in batch.items() if v is not None and k not in _SEQLEN_KEYS and k not in _TOKEN_KEYS]
    if unexpected:
        raise ValueError(f"Unsupported populated packed batch fields: {unexpected}.")
    _data_val = next((batch[k] for k in _TOKEN_KEYS if batch.get(k) is not None), None)
    if _data_val is None:
        return batch  # middle PP stage with no data tensors — nothing to slice
    if not isinstance(_data_val, torch.Tensor) or _data_val.ndim != 2 or _data_val.size(0) != 1:
        raise ValueError("DSv4 packed CP requires micro-batch size 1 and [1, tokens] data tensors.")
    total_tokens = _data_val.size(1)
    if total_tokens % (2 * cp_size) != 0:
        raise RuntimeError(
            f"Head/tail CP partitioning requires packed sequence length ({total_tokens}) "
            f"to be divisible by 2 * cp_size ({2 * cp_size})."
        )
    chunk = total_tokens // (2 * cp_size)
    tail = 2 * cp_size - 1 - cp_rank
    for key in _TOKEN_KEYS:
        val = batch.get(key)
        if val is None:
            continue
        if not isinstance(val, torch.Tensor) or val.ndim != 2 or val.shape != _data_val.shape:
            raise ValueError(f"Packed data field {key!r} must match the global [1, tokens] shape.")
        batch[key] = torch.cat(
            (val[:, cp_rank * chunk : (cp_rank + 1) * chunk], val[:, tail * chunk : (tail + 1) * chunk]), dim=1
        ).contiguous()
    try:
        from megatron.core.transformer.experimental_attention_variant.csa_utils.headtail_layout import (
            zz_log_once,
        )
    except ImportError:
        zz_log_once = None
    if zz_log_once is not None:
        zz_log_once(
            "bridge_slice",
            f"Bridge DSv4 step: head/tail CP slicing (cp_size={cp_size}, cp_rank={cp_rank}, total={total_tokens})",
        )
    return batch


def _warn_host_cu_seqlens_unused() -> None:
    """Warn once (rank 0) that this MCore rebuilds THD CP routes from device cu_seqlens."""
    global _warned_host_cu_seqlens_unused
    if _warned_host_cu_seqlens_unused:
        return
    _warned_host_cu_seqlens_unused = True
    warn_rank_0(
        "Host cu_seqlens copies are present but this MCore's finalize_packed_seq_params has no "
        "cu_seqlens_host argument; THD CP routes are built by MCore from the packed metadata."
    )


def _finalize_dsv4_packed_seq_params(params: PackedSeqParams, host_metadata: dict) -> PackedSeqParams:
    """Prebuild THD CP routes before the attention forward or graph capture (development MCore).

    The forward step skips ``total_tokens``: DSv4 has no SSM layers that need seq_idx.
    """
    if finalize_packed_seq_params is None:
        return params
    # Same source as MCore's route boundaries: padded when present, else unpadded.
    if getattr(params, "cu_seqlens_q_padded", None) is not None:
        cu_seqlens_host = host_metadata.get("cu_seqlens_q_padded_host")
    else:
        cu_seqlens_host = host_metadata.get("cu_seqlens_q_host")
    if getattr(params, "cu_seqlens_kv_padded", None) is not None:
        cu_seqlens_kv_host = host_metadata.get("cu_seqlens_kv_padded_host")
    else:
        cu_seqlens_kv_host = host_metadata.get("cu_seqlens_kv_host")
    if cu_seqlens_host is not None and _FINALIZE_ACCEPTS_CU_SEQLENS_HOST:
        kwargs = {"cu_seqlens_host": cu_seqlens_host.squeeze()}
        if cu_seqlens_kv_host is not None and _FINALIZE_ACCEPTS_CU_SEQLENS_KV_HOST:
            kwargs["cu_seqlens_kv_host"] = cu_seqlens_kv_host.squeeze()
        return finalize_packed_seq_params(params, **kwargs)
    if cu_seqlens_host is not None:
        _warn_host_cu_seqlens_unused()
    return finalize_packed_seq_params(params)


def get_batch(  # pragma: no cover
    data_iterator: Iterable, cfg: ConfigContainer, use_mtp: bool = False, *, pg_collection, vp_stage: int | None = None
):
    """get_batch with DSv4 contiguous CP partition support.

    Native attention_cp_layout selects contiguous partitioning. Every CP
    pipeline stage consumes the global packed metadata before token slicing.
    """
    model_cfg = getattr(cfg, "model", None)
    cp_size = pg_collection.cp.size()
    if cp_size > 1 and getattr(model_cfg, "attention_cp_layout", None) != "contiguous":
        raise ValueError("DSv4 packed context parallelism requires attention_cp_layout='contiguous'.")
    if cp_size > 1 and getattr(model_cfg, "linear_cp_layout", None) != "contiguous":
        raise ValueError("DSv4 packed context parallelism requires linear_cp_layout='contiguous'.")
    vp_size = getattr(model_cfg, "virtual_pipeline_model_parallel_size", None)
    is_first = is_pp_first_stage(pg_collection.pp) and (
        vp_stage is None or is_vp_first_stage(vp_stage=vp_stage, vp_size=vp_size)
    )
    is_last = is_pp_last_stage(pg_collection.pp) and (
        vp_stage is None or is_vp_last_stage(vp_stage=vp_stage, vp_size=vp_size)
    )
    is_middle = (not is_first) and (not is_last)
    # Packed datasets already request full fields. With CP>1, also read a
    # non-packed batch on middle stages so every stage rejects it consistently.
    include_full_batch_fields = is_middle and (cp_size > 1 or _middle_pp_stage_needs_batch(cfg))
    include_mtp_inputs = use_mtp and _current_stage_needs_mtp_inputs_from_layout(
        cfg, pg_collection=pg_collection, is_last=is_last, vp_stage=vp_stage
    )
    if is_middle and not include_full_batch_fields and not include_mtp_inputs:
        return None, None, None, None, None, None

    batch = get_batch_from_iterator(
        data_iterator,
        include_mtp_inputs=include_mtp_inputs,
        skip_getting_attention_mask_from_dataset=getattr(
            cfg.dataset, "skip_getting_attention_mask_from_dataset", True
        ),
        is_first_pp_stage=is_first,
        is_last_pp_stage=is_last,
        include_full_batch_fields=include_full_batch_fields,
        host_copy_keys=_DSV4_HOST_COPY_KEYS if (cp_size > 1 and _DEV_MCORE_PACKED_CP) else (),
    )

    has_packed = _has_packed_sequence_metadata(batch)
    if cp_size > 1:
        if not has_packed:
            raise ValueError("DSv4 context parallelism requires packed THD metadata; use a packed dataset.")
        # DSV4_ZZ=1 (development MCore): the model config carries cp_partition_mode='headtail'
        # while attention_cp_layout stays 'contiguous'.
        headtail = getattr(model_cfg, "cp_partition_mode", None) == "headtail"
        if headtail and not _DEV_MCORE_PACKED_CP:
            raise ValueError("Head/tail CP needs an MCore whose PackedSeqParams carries cp_partition_mode.")
        if headtail:
            batch = _partition_packed_batch_headtail(batch, cp_size, pg_collection.cp.rank())
        else:
            batch = _partition_packed_batch_contiguous(batch, cp_size, pg_collection.cp.rank())
        if _DEV_MCORE_PACKED_CP:
            # Development MCore reads the CP layout from PackedSeqParams.
            batch["cp_partition_mode"] = "headtail" if headtail else "contiguous"
    elif not has_packed:
        batch = get_batch_on_this_cp_rank(batch, dynamic_cp=False, cp_group=pg_collection.cp)

    return (
        batch["tokens"],
        batch["labels"],
        batch["loss_mask"],
        batch.get("attention_mask"),
        batch["position_ids"],
        _packed_metadata_for_forward(batch),
    )


def forward_step(  # pragma: no cover
    state: GlobalState, data_iterator: Iterable, model: GPTModel, return_schedule_plan: bool = False
):
    """Forward training step for DSv4 with contiguous CP partition support."""
    output, loss_mask = _forward_step_common(
        state,
        data_iterator,
        model,
        return_schedule_plan,
        _get_batch_fn=get_batch,
        _finalize_packed_seq_params_fn=_finalize_dsv4_packed_seq_params if _DEV_MCORE_PACKED_CP else None,
    )
    return output, _create_loss_function(
        loss_mask,
        check_for_nan_in_loss=state.cfg.rerun_state_machine.check_for_nan_in_loss,
        check_for_spiky_loss=state.cfg.rerun_state_machine.check_for_spiky_loss,
    )
