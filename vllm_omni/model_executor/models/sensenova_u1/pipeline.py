"""Static AR/DiT pipeline for the fair SenseNova-U1 compatibility baseline."""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.sensenova_u1"

SENSENOVA_U1_SPLIT_PIPELINE = PipelineConfig(
    model_type="sensenova_u1_split",
    model_arch="OmniSenseNovaU1ForConditionalGeneration",
    hf_architectures=("NEOChatModel",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="ar",
            execution_type=StageExecutionType.LLM_AR,
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            model_arch="OmniSenseNovaU1ForConditionalGeneration",
            engine_output_type="text",
            prompt_expand_func=f"{_PROC}.expand_sensenova_cfg",
            omni_kv_config={
                "need_send_cache": True,
                "kv_transfer_criteria": {"type": "prefill_finished"},
            },
            sampling_constraints={"detokenize": True},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(0,),
            final_output=True,
            final_output_type="image",
            cfg_kv_collect_func=f"{_PROC}.collect_sensenova_cfg",
            omni_kv_config={"need_recv_cache": True},
        ),
    ),
)

__all__ = ["SENSENOVA_U1_SPLIT_PIPELINE"]
