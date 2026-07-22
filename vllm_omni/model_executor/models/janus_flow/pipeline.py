from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

_PROC = "vllm_omni.model_executor.stage_input_processors.staged_generation"

JANUS_FLOW_PIPELINE = PipelineConfig(
    model_type="janus_flow",
    model_arch="OmniJanusFlowForConditionalGeneration",
    hf_architectures=("JanusFlowPipeline", "CustomJanusFlowForConditionalGeneration"),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="ar",
            execution_type=StageExecutionType.LLM_AR,
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            model_arch="OmniJanusFlowForConditionalGeneration",
            engine_output_type="text",
            prompt_expand_func=f"{_PROC}.expand_janus_flow_cfg",
            omni_kv_config={"need_send_cache": True, "kv_transfer_criteria": {"type": "prefill_finished"}},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(0,),
            final_output=True,
            final_output_type="image",
            cfg_kv_collect_func=f"{_PROC}.collect_cfg_prefixes",
            omni_kv_config={"need_recv_cache": True},
        ),
    ),
)

JANUS_FLOW_SINGLE_STAGE_PIPELINE = PipelineConfig(
    model_type="janus_flow_single_stage",
    model_arch="JanusFlowPipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            final_output=True,
            final_output_type="image",
        ),
    ),
)

__all__ = ["JANUS_FLOW_PIPELINE", "JANUS_FLOW_SINGLE_STAGE_PIPELINE"]
