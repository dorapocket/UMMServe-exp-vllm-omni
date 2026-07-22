from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

_PROC = "vllm_omni.model_executor.stage_input_processors.staged_generation"

SHOW_O2_PIPELINE = PipelineConfig(
    model_type="custom_show_o2",
    model_arch="OmniShowO2ForConditionalGeneration",
    hf_architectures=("CustomShowO2ForConditionalGeneration", "ShowO2Pipeline"),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="ar",
            execution_type=StageExecutionType.LLM_AR,
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            model_arch="OmniShowO2ForConditionalGeneration",
            engine_output_type="text",
            prompt_expand_func=f"{_PROC}.expand_show_o2_cfg",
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

SHOW_O2_SINGLE_STAGE_PIPELINE = PipelineConfig(
    model_type="custom_show_o2_single_stage",
    model_arch="ShowO2Pipeline",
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

__all__ = ["SHOW_O2_PIPELINE", "SHOW_O2_SINGLE_STAGE_PIPELINE"]
