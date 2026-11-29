# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""VRNVL72 performance recipes for DeepSeek V4."""

from megatron.bridge.perf_recipes._common import _enable_ncclep
from megatron.bridge.models.deepseek.deepseek_v4_bridge import set_deepseek_v4_pipeline_model_parallel_layout
from megatron.bridge.perf_recipes.deepseek.gb300._deepseek_v4_compat import (
    configure_dsv4_dev_model,
    deepseek_v4_pro_dev_pretrain_64gpu_fp8mx_proxy_base,
    deepseek_v4_pro_dev_pretrain_256gpu_fp8mx_base,
)
from megatron.bridge.perf_recipes.deepseek.gb300.deepseek_v4 import (
    deepseek_v4_flash_pretrain_128gpu_gb300_fp8mx_config,
)
from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.training.config import ConfigContainer


def deepseek_v4_flash_pretrain_128gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """DeepSeek V4 Flash pretrain: 128× VRNVL72, MXFP8, NCCL EP (alias of GB300)."""
    cfg = deepseek_v4_flash_pretrain_128gpu_gb300_fp8mx_config()
    _enable_ncclep(cfg)

    # Rubin's grouped GLU kernel does not support DeepSeek V4's SwiGLU clamp parameters. This is a
    # benchmark-only override that preserves the lower-memory CutDSL fusion and full CUDA graph.
    cfg.model.activation_func_clamp_value = None
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.model.moe_use_grouped_tensor = True

    # Keep the VRNVL72 launch environment explicit instead of inheriting it from GB300.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        "NCCL_NVLS_ENABLE": 0,
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        # Allow cuDNN attention kernels without deterministic dprob support on Rubin.
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
    }
    return cfg


def deepseek_v4_pro_pretrain_64gpu_vrnvl72_fp8mx_proxy_config() -> ConfigContainer:
    """DeepSeek V4 Pro proxy: 16 main blocks + MTP on 64 Rubin GPUs (development MCore).

    Requires development MCore (``dev`` branch) with the DSv4 hybrid stack and a
    compatible kernel container. Retains the GB300 proxy's model and training
    settings, using the communication SM allocation from the Rubin benchmark.
    Launch with ``--gpu vrnvl72`` (or the ``vr200`` alias) ``--num_gpus 64 --config_variant proxy``.
    """
    cfg = deepseek_v4_pro_dev_pretrain_64gpu_fp8mx_proxy_base()
    cfg.model.moe_megakernel_backend_config = {
        **cfg.model.moe_megakernel_backend_config,
        "fwd_num_comm_sms": 40,
        "bwd_num_comm_sms": 40,
    }
    return cfg


def deepseek_v4_pro_pretrain_64gpu_vrnvl72_fp8mx_proxy61_config() -> ConfigContainer:
    """DeepSeek V4 Pro full-depth proxy: all 61 main blocks + MTP at PP1 on 64 Rubin GPUs.

    Same as the ``proxy`` variant except the depth, so per-GPU memory matches a PP1
    full-model run with the same expert shard per GPU (set experts/EP with overrides).
    Launch with ``--gpu vr200 --num_gpus 64 --config_variant proxy61``.
    """
    cfg = deepseek_v4_pro_dev_pretrain_256gpu_fp8mx_base()
    cfg.model.hybrid_layer_pattern = cfg.model.hybrid_layer_pattern.replace("|", "")
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    configure_dsv4_dev_model(cfg.model)
    cfg.comm_overlap.overlap_p2p_comm = False
    cfg.comm_overlap.align_param_gather = False
    cfg.model.moe_megakernel_backend_config = {
        **cfg.model.moe_megakernel_backend_config,
        "fwd_num_comm_sms": 40,
        "bwd_num_comm_sms": 40,
    }
    return cfg


def deepseek_v4_pro_pretrain_256gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """DeepSeek V4 Pro full model on 256 Rubin GPUs: the PP4/VP4 base recipe (CP16, EP64).

    Same model, parallel layout, recompute and CUDA-graph settings as the shared 256-GPU
    base, with the Rubin communication-SM allocation used by the ``proxy`` variant, so
    a full-model run and the 64-GPU ``proxy`` run form a matched pair for the PP cost.
    Launch with ``--gpu vr200 --num_gpus 256`` (no config variant).
    """
    cfg = deepseek_v4_pro_dev_pretrain_256gpu_fp8mx_base()
    cfg.model.moe_megakernel_backend_config = {
        **cfg.model.moe_megakernel_backend_config,
        "fwd_num_comm_sms": 40,
        "bwd_num_comm_sms": 40,
    }
    return cfg
