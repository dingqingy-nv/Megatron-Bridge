# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""DSv4 Pro benchmark configs and helpers for development MCore (dev branch).

Ported from the Oct-28 Bridge snapshot (8cc482f) used by the Rubin DSV4 Pro proxy runs.

The fixed THD dataset reproduces the one-sequence-per-pack shape of the supplied
fixed-length mock runs. It does not implement MCore's general variable-length
``dp_balanced`` data scheduler or reproduce its random token stream.
"""

import os
from dataclasses import dataclass, field, fields
from typing import ClassVar

import torch
from megatron.core.transformer.spec_utils import ModuleSpec
from torch.utils.data import Dataset

from megatron.bridge.data.base import DatasetBuildContext, DatasetProvider
from megatron.bridge.data.packing.config import PackedSequenceSpecs
from megatron.bridge.models.deepseek.deepseek_v4_bridge import set_deepseek_v4_pipeline_model_parallel_layout
from megatron.bridge.models.deepseek.deepseek_v4_hybrid_provider import DeepSeekV4HybridModelProvider
from megatron.bridge.perf_recipes._common import _benchmark_common
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.recipes.utils.optimizer_utils import distributed_muon_with_cosine_annealing
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_with_mxfp8_mixed

_MCORE_CAPABILITIES = (
    "moe_megakernel_backend",
    "moe_megakernel_backend_config",
    "moe_hybridep_routing_map_mode",
    "mhc_recompute_layer_num",
    "mhc_recompute_attn_cuda_graph_split",
    "cuda_graph_dynamic_microbatches",
    "pipeline_p2p_fixed_shape",
    "sequence_packing_scheduler",
    "max_seqlen_per_dp_cp_rank",
    "pad_packed_seq_alignment",
    "thd_max_packed_sequences",
    "cp_partition_mode",
    "dsa_indexer_precision",
    "o_groups",
    "o_lora_rank",
    "moe_n_hash_layers",
    "actual_vocab_size",
)


def dsv4_dev_hybrid_stack_spec(config: DeepSeekV4HybridModelProvider) -> ModuleSpec:
    """Build the config-aware CSA/HCA/MTP stack from development MCore."""
    from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_dsv4_stack_spec

    return hybrid_dsv4_stack_spec(config)


def configure_dsv4_dev_model(model: DeepSeekV4HybridModelProvider) -> None:
    """Select the logged development-MCore model API, rejecting missing features.

    Call after choosing the main hybrid pattern and the MTP depth. Compression
    ratios are expanded per hybrid symbol, including MTP attention and MoE.
    """
    declared_fields = {item.name for item in fields(model)}
    missing = sorted(set(_MCORE_CAPABILITIES) - declared_fields)
    if missing:
        raise RuntimeError(
            "The DSv4 GB300 performance recipes require the development MCore dsv4 "
            "revision d211e50e888fcb8640ddc9923e98940800afcfd3 and its kernel container. "
            f"The installed MCore is missing configuration fields: {', '.join(missing)}."
        )

    if "enable_hyper_connections" in declared_fields:
        if "num_residual_streams" not in declared_fields:
            raise RuntimeError("The installed MCore does not declare num_residual_streams for mHC.")
        model.enable_hyper_connections = True
        model.num_residual_streams = 4
    elif "enable_mhc_connections" in declared_fields:
        if "mhc_num_residual_streams" not in declared_fields:
            raise RuntimeError("The installed MCore does not declare mhc_num_residual_streams for mHC.")
        model.enable_mhc_connections = True
        model.mhc_num_residual_streams = 4
    else:
        raise RuntimeError("The installed MCore does not declare the DSv4 mHC configuration fields.")

    model.hybrid_stack_spec = dsv4_dev_hybrid_stack_spec
    # The development pin predates the mainline names output_projection_groups,
    # output_projection_lora_rank, and moe_num_hash_layers. Assign its
    # declared fields so these settings survive dataclass serialization.
    model.o_groups = 16
    model.o_lora_rank = 1024
    model.moe_n_hash_layers = 3
    model.actual_vocab_size = 129280
    if model.hybrid_layer_pattern is None:
        raise ValueError("Set the DSv4 main hybrid pattern before configuring its development-MCore stack.")
    main_pattern = model.hybrid_layer_pattern.split("/", 1)[0].replace("|", "")
    mtp_pattern = model.mtp_hybrid_override_pattern or ""
    symbols = main_pattern + mtp_pattern * (model.mtp_num_layers or 0)
    ratios = {"H": 128, "C": 4, "W": 0, "E": 0}
    if set(symbols) - ratios.keys():
        raise ValueError("The DSv4 performance recipe requires explicit H/C/W attention and E MoE symbols.")
    model.csa_compress_ratios = [ratios[symbol] for symbol in symbols]


class _FixedTHDMockDataset(Dataset):
    """Deterministic synthetic next-token samples with static packed metadata."""

    def __init__(
        self, *, num_samples: int, seq_length: int, vocab_size: int, seed: int, eod: int, metadata_capacity: int
    ) -> None:
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        self.seed = seed
        self.eod = eod
        self.metadata_capacity = metadata_capacity

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < self.num_samples:
            raise IndexError(index)
        generator = torch.Generator().manual_seed(self.seed + index)
        # MCore MockVarlenDataset samples length-1 token IDs and appends EOD.
        # Next-token shifting leaves length-1 valid targets; pad the final slot.
        token_stream = torch.randint(self.vocab_size, (self.seq_length + 1,), generator=generator)
        token_stream[-2:] = self.eod
        tokens = token_stream[:-1].clone()
        labels = token_stream[1:].clone()
        tokens[-1] = labels[-1] = 0
        loss_mask = torch.ones(self.seq_length, dtype=torch.float32)
        loss_mask[-1] = 0.0
        position_ids = torch.arange(self.seq_length, dtype=torch.int64)
        position_ids[-1] = 0
        padding_mask = torch.zeros(self.seq_length, dtype=torch.bool)
        padding_mask[-1] = True
        cu_seqlens = torch.full((self.metadata_capacity + 1,), self.seq_length - 1, dtype=torch.int32)
        cu_seqlens[0] = 0
        cu_seqlens_padded = torch.full((self.metadata_capacity + 1,), self.seq_length, dtype=torch.int32)
        cu_seqlens_padded[0] = 0
        return {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            "position_ids": position_ids,
            "padding_mask": padding_mask,
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_kv": cu_seqlens.clone(),
            "cu_seqlens_q_padded": cu_seqlens_padded,
            "cu_seqlens_kv_padded": cu_seqlens_padded.clone(),
            "max_seqlen_q": torch.tensor(self.seq_length, dtype=torch.int32),
            "max_seqlen_kv": torch.tensor(self.seq_length, dtype=torch.int32),
            "pad_between_seqs": torch.tensor(True),
        }


@dataclass(kw_only=True)
class FixedTHDMockDatasetConfig(DatasetProvider):
    """One fixed synthetic sequence per MBS1 pack for the DSv4 benchmarks.

    The offline-packing metadata declaration makes Bridge retain boundaries on
    intermediate PP stages. Samples are generated in memory; no pack file is used.
    """

    # The performance launcher selects the DSv4 forward step (contiguous CP + prebuilt THD routes).
    dsv4_dev_forward_step: ClassVar[bool] = True
    # Development MCore keys THD CUDA-graph capture on model.sequence_packing_scheduler; these packs are
    # final, so Bridge must not wrap the iterator with the scheduler (see set_dataset_owns_packed_batches).
    owns_model_sequence_packing_scheduler: ClassVar[bool] = True

    seq_length: int
    vocab_size: int
    seed: int
    metadata_capacity: int
    dataloader_type: str = "single"
    num_workers: int = 0
    persistent_workers: bool = False
    skip_getting_attention_mask_from_dataset: bool = True
    enable_offline_packing: bool = field(init=False, default=True)
    pad_to_max_length: bool = field(init=False, default=True)
    offline_packing_specs: PackedSequenceSpecs = field(init=False)

    def __post_init__(self) -> None:
        self.finalize()

    def finalize(self) -> None:
        """Validate the fixed pack dimensions and expose static graph metadata."""
        super().finalize()
        if self.seq_length < 2 or self.vocab_size < 2 or self.metadata_capacity < 1:
            raise ValueError("DSv4 fixed THD data requires seq_length/vocab_size >= 2 and metadata_capacity >= 1.")
        self.offline_packing_specs = PackedSequenceSpecs(
            packed_sequence_size=self.seq_length,
            max_single_sequence_length=self.seq_length,
            pad_cu_seqlens=True,
            pad_seq_to_mult=1,
        )

    def build_datasets(self, context: DatasetBuildContext) -> tuple[Dataset | None, Dataset | None, Dataset | None]:
        """Build reproducible train, validation, and test sample streams."""
        if context.tokenizer is None:
            raise ValueError("DSv4 fixed THD mock data requires the configured tokenizer.")
        eod = context.tokenizer.eod
        if not 0 <= eod < self.vocab_size:
            raise ValueError("The tokenizer EOD ID must be within the configured model vocabulary.")

        def build(num_samples: int, split: int) -> Dataset | None:
            if not num_samples:
                return None
            return _FixedTHDMockDataset(
                num_samples=num_samples,
                seq_length=self.seq_length,
                vocab_size=self.vocab_size,
                seed=self.seed + split * 1_000_000_000,
                eod=eod,
                metadata_capacity=self.metadata_capacity,
            )

        return build(context.train_samples, 0), build(context.valid_samples, 1), build(context.test_samples, 2)


def _set_dsv4_pp_layout(model_cfg: DeepSeekV4HybridModelProvider, *, default_counts: list[int]) -> None:
    """Set the PP/VPP layout, with a benchmark override from the environment.

    ``DSV4_PP_VP`` replaces the virtual pipeline size (1 = non-interleaved) and ``DSV4_PP_LAYOUT``
    gives the logical layers per virtual stage as comma-separated counts in VPP-major, PP-minor
    order. Both unset keep ``default_counts`` and the recipe's VPP size.
    """
    vp = os.environ.get("DSV4_PP_VP")
    if vp:
        model_cfg.virtual_pipeline_model_parallel_size = None if int(vp) == 1 else int(vp)
    layout = os.environ.get("DSV4_PP_LAYOUT")
    counts = [int(count) for count in layout.split(",")] if layout else default_counts
    set_deepseek_v4_pipeline_model_parallel_layout(model_cfg, logical_layers_per_stage=counts)


def deepseek_v4_pro_dev_pretrain_256gpu_fp8mx_base() -> ConfigContainer:
    """Match the 61-block + MTP, 256-GPU development-MCore Pro benchmark (GB300 settings).

    Requires the MCore ``dsv4`` revision documented in the DeepSeek V4 example.
    Uses forced load balancing and fixed synthetic THD packs for performance
    correlation, not convergence validation. No Hugging Face download is needed.
    """
    cfg = _pretrain_common()
    cfg.model = DeepSeekV4HybridModelProvider(
        num_layers=122,
        hidden_size=7168,
        num_attention_heads=128,
        hybrid_layer_pattern="HEHECE" + "HECE" * 29,
        mtp_num_layers=1,
        mtp_hybrid_override_pattern="WE",
        vocab_size=129280,
    )
    # Reject unsupported runtimes before assigning development-only fields.
    configure_dsv4_dev_model(cfg.model)

    cfg.model.experimental_attention_variant = "dsv4_hybrid"
    cfg.model.multi_latent_attention = True
    cfg.model.q_lora_rank = 1536
    cfg.model.v_head_dim = 512
    cfg.model.qk_pos_emb_head_dim = 64
    cfg.model.qk_head_dim = cfg.model.kv_lora_rank = 448
    cfg.model.qk_layernorm = True
    cfg.model.layernorm_epsilon = 1e-6
    cfg.model.position_embedding_type = "rope"
    cfg.model.rope_type = "yarn"
    cfg.model.rotary_base = 10000
    cfg.model.csa_compress_rotary_base = 40000
    cfg.model.rotary_scaling_factor = 4.0
    cfg.model.original_max_position_embeddings = 65536
    cfg.model.mscale = cfg.model.mscale_all_dim = 1.0
    cfg.model.csa_window_size = 128
    cfg.model.dsa_indexer_n_heads = 64
    cfg.model.dsa_indexer_head_dim = 128
    cfg.model.dsa_indexer_topk = 1024
    cfg.model.dsa_indexer_precision = "mxfp8"
    cfg.model.dsa_indexer_loss_coeff = 0.01
    cfg.model.dsa_indexer_use_sparse_loss = True
    cfg.model.dsa_kernel_backend = "cudnn"
    cfg.model.attention_backend = None  # Resolve to MCore's auto backend.
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.activation_func = torch.nn.functional.silu
    cfg.model.gated_linear_unit = True
    cfg.model.activation_func_clamp_value = 10.0
    cfg.model.bias_activation_fusion = True
    cfg.model.gradient_accumulation_fusion = True
    cfg.model.num_moe_experts = 384
    cfg.model.ffn_hidden_size = 19072
    cfg.model.moe_ffn_hidden_size = 3072
    cfg.model.moe_shared_expert_intermediate_size = 3072
    cfg.model.moe_router_topk = 6
    cfg.model.moe_router_load_balancing_type = "seq_aux_loss"
    cfg.model.moe_aux_loss_coeff = 1e-4
    cfg.model.moe_router_score_function = "sqrtsoftplus"
    cfg.model.moe_router_topk_scaling_factor = 2.5
    cfg.model.moe_router_enable_expert_bias = True
    cfg.model.moe_router_bias_update_rate = 1e-3
    cfg.model.moe_router_dtype = "fp32"
    cfg.model.moe_router_fusion = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_router_padding_for_quantization = True
    cfg.model.moe_router_padding_for_fp8 = False
    cfg.model.mtp_loss_scaling_factor = 0.1
    cfg.model.use_fused_mhc = True
    cfg.model.mhc_sinkhorn_iterations = 20
    cfg.model.seq_length = 65536
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.virtual_pipeline_model_parallel_size = 4
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.context_parallel_size = 16
    cfg.model.expert_model_parallel_size = 64
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.cp_partition_mode = "contiguous"
    cfg.model.calculate_per_token_loss = True
    # Bridge never wraps the iterator with this scheduler (FixedTHD yields final packs, one sample per
    # microbatch); development MCore uses it for THD CUDA-graph inputs and the fixed-shape PP P2P.
    cfg.model.sequence_packing_scheduler = "dp_balanced"
    cfg.model.max_seqlen_per_dp_cp_rank = 4096
    cfg.model.pad_packed_seq_alignment = "max"
    cfg.model.pipeline_p2p_fixed_shape = True
    cfg.model.thd_max_packed_sequences = 8
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_hybridep_routing_map_mode = "bool"
    cfg.model.moe_megakernel_backend = "mok"
    cfg.model.moe_megakernel_backend_config = {
        "fwd_num_comm_sms": 28,
        "bwd_num_comm_sms": 28,
        "minibatch_size": 4096,
        "macrobatch_size": 32768,
        "schedule_capacity_multiplier": 0.0625,
        "all_gather_top_experts_chunk_bytes": 2048,
    }
    _set_dsv4_pp_layout(cfg.model, default_counts=[3] + [4] * 14 + [2])
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["mla_up_proj", "mhc"]
    cfg.model.mhc_recompute_layer_num = 2
    cfg.model.mhc_recompute_attn_cuda_graph_split = True
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_scope = ["attn"]
    cfg.model.cuda_graph_warmup_steps = 1
    cfg.model.cuda_graph_dynamic_microbatches = True
    cfg.model.use_transformer_engine_op_fuser = False

    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    _benchmark_common(cfg, cross_entropy_impl="native")
    cfg.mixed_precision.fp8_param_gather = True
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = True
    cfg.mixed_precision.grad_reduce_in_fp32 = True
    cfg.optimizer, cfg.scheduler = distributed_muon_with_cosine_annealing(
        muon_use_nesterov=False,
        muon_num_ns_steps=10,
        lr_warmup_iters=0,
        lr_decay_iters=50,
        max_lr=2e-4,
        min_lr=2e-5,
        weight_decay=0.1,
        clip_grad=1.0,
    )
    # The pinned MCore routes "muon" through its emerging-optimizer factory.
    cfg.optimizer.optimizer = "muon"
    cfg.optimizer.use_distributed_optimizer = False
    cfg.optimizer.use_layer_wise_distributed_optimizer = True
    cfg.optimizer.muon_coefficient_type = "deepseekv4"
    cfg.optimizer.muon_split_qkv = True
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.999
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.scheduler.lr_warmup_init = 2e-5
    cfg.scheduler.start_weight_decay = cfg.scheduler.end_weight_decay = 0.1
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = False
    cfg.ddp.bucket_size = 64000000
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_grad_reduce=True,
        overlap_param_gather=True,
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        align_param_gather=True,
        bucket_size=64000000,
        overlap_moe_expert_parallel_comm=False,
        delay_wgrad_compute=False,
    )
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_iters = 32
    cfg.validation.eval_interval = 200
    cfg.rng.seed = 1234
    cfg.dist.enable_megatron_core_experimental = True
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.tokenizer.make_vocab_size_divisible_by = 128
    cfg.tokenizer.tensor_model_parallel_size = 1
    cfg.tokenizer.rank = 0
    cfg.dataset = FixedTHDMockDatasetConfig(seq_length=65536, vocab_size=129280, seed=1234, metadata_capacity=8)
    # Environment values exported by both measured launch scripts.
    cfg.env_vars = {
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        "NCCL_NVLS_ENABLE": 0,
        "NUM_OF_IN_FLIGHT_S2G_DISPATCH_API": 8,
        "NUM_OF_STAGES_DISPATCH_API": 10,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVTE_CPU_OFFLOAD_V1": 1,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FUSED_ATTN": 1,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
    }
    return cfg


def deepseek_v4_pro_dev_pretrain_64gpu_fp8mx_proxy_base() -> ConfigContainer:
    """Keep the first 16 Pro blocks + MTP on 64 GPUs, matching the proxy log.

    Retains full width, experts, 64K sequences and batch sizes. This reduces GPU
    cost per iteration, but does not exercise the full recipe's PP/VPP schedule.
    """
    cfg = deepseek_v4_pro_dev_pretrain_256gpu_fp8mx_base()
    cfg.model.num_layers = 32
    cfg.model.hybrid_layer_pattern = cfg.model.hybrid_layer_pattern.replace("|", "")[:32]
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    configure_dsv4_dev_model(cfg.model)
    cfg.comm_overlap.overlap_p2p_comm = False
    cfg.comm_overlap.align_param_gather = False
    return cfg
