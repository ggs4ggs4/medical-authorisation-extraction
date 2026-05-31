from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    workbook: Path
    pdf_dir: Path
    outputs_dir: Path


@dataclass
class RuntimeConfig:
    indication_default: str
    max_rows: int | None
    enable_rxnorm: bool
    enable_llm: bool
    enable_dense_retrieval: bool


@dataclass
class ModelConfig:
    primary_extractor: str
    adjudicator: str
    dense_model: str
    llama_provider: str


@dataclass
class RetrievalConfig:
    top_k_graph: int
    top_k_keyword: int
    top_k_dense: int
    top_k_final: int
    max_evidence_to_llm: int
    page_window: int


@dataclass
class ChunkingConfig:
    min_chunk_words: int
    max_chunk_words: int
    overlap_words: int


@dataclass
class ScoringConfig:
    penalty_brand_step_first: int
    penalty_brand_step_additional: int
    penalty_generic_step_first: int
    penalty_generic_step_additional: int
    penalty_phototherapy_mandatory: int
    penalty_tb_required: int
    penalty_specialist: int
    penalty_initial_lt_6: int
    penalty_initial_eq_6: int
    penalty_reauth_lt_6: int
    penalty_reauth_eq_6: int


@dataclass
class ParallelismConfig:
    row_batch_size: int
    row_max_workers: int
    extraction_family_max_workers: int
    critic_tool_call_max_workers: int
    llm_call_delay_seconds: float


@dataclass
class PipelineConfig:
    paths: PathsConfig
    runtime: RuntimeConfig
    models: ModelConfig
    retrieval: RetrievalConfig
    chunking: ChunkingConfig
    scoring: ScoringConfig
    parallelism: ParallelismConfig

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "PipelineConfig":
        config_path = Path(config_path)
        with config_path.open("r", encoding="utf-8") as handle:
            payload: dict[str, Any] = yaml.safe_load(handle)

        paths = payload["paths"]
        runtime = payload["runtime"]
        models = payload["models"]
        retrieval = payload["retrieval"]
        chunking = payload["chunking"]
        scoring = payload["scoring"]
        parallelism = payload.get("parallelism", {})

        def _positive_int(raw: Any, default: int) -> int:
            try:
                value = int(raw)
            except Exception:  # noqa: BLE001
                value = default
            return max(1, value)

        def _non_negative_float(raw: Any, default: float) -> float:
            try:
                value = float(raw)
            except Exception:  # noqa: BLE001
                value = float(default)
            return max(0.0, value)

        return cls(
            paths=PathsConfig(
                workbook=Path(paths["workbook"]),
                pdf_dir=Path(paths["pdf_dir"]),
                outputs_dir=Path(paths["outputs_dir"]),
            ),
            runtime=RuntimeConfig(
                indication_default=runtime["indication_default"],
                max_rows=runtime.get("max_rows"),
                enable_rxnorm=bool(runtime["enable_rxnorm"]),
                enable_llm=bool(runtime["enable_llm"]),
                enable_dense_retrieval=bool(runtime["enable_dense_retrieval"]),
            ),
            models=ModelConfig(
                primary_extractor=models["primary_extractor"],
                adjudicator=models["adjudicator"],
                dense_model=models["dense_model"],
                llama_provider=str(models.get("llama_provider", "groq")),
            ),
            retrieval=RetrievalConfig(
                top_k_graph=int(retrieval["top_k_graph"]),
                top_k_keyword=int(retrieval["top_k_keyword"]),
                top_k_dense=int(retrieval["top_k_dense"]),
                top_k_final=int(retrieval["top_k_final"]),
                max_evidence_to_llm=int(retrieval["max_evidence_to_llm"]),
                page_window=int(retrieval["page_window"]),
            ),
            chunking=ChunkingConfig(
                min_chunk_words=int(chunking["min_chunk_words"]),
                max_chunk_words=int(chunking["max_chunk_words"]),
                overlap_words=int(chunking["overlap_words"]),
            ),
            scoring=ScoringConfig(
                penalty_brand_step_first=int(scoring["penalty_brand_step_first"]),
                penalty_brand_step_additional=int(scoring["penalty_brand_step_additional"]),
                penalty_generic_step_first=int(scoring["penalty_generic_step_first"]),
                penalty_generic_step_additional=int(scoring["penalty_generic_step_additional"]),
                penalty_phototherapy_mandatory=int(scoring["penalty_phototherapy_mandatory"]),
                penalty_tb_required=int(scoring["penalty_tb_required"]),
                penalty_specialist=int(scoring["penalty_specialist"]),
                penalty_initial_lt_6=int(scoring["penalty_initial_lt_6"]),
                penalty_initial_eq_6=int(scoring["penalty_initial_eq_6"]),
                penalty_reauth_lt_6=int(scoring["penalty_reauth_lt_6"]),
                penalty_reauth_eq_6=int(scoring["penalty_reauth_eq_6"]),
            ),
            parallelism=ParallelismConfig(
                row_batch_size=_positive_int(parallelism.get("row_batch_size", 2), 2),
                row_max_workers=_positive_int(parallelism.get("row_max_workers", 2), 2),
                extraction_family_max_workers=_positive_int(
                    parallelism.get("extraction_family_max_workers", 3),
                    3,
                ),
                critic_tool_call_max_workers=_positive_int(
                    parallelism.get("critic_tool_call_max_workers", 3),
                    3,
                ),
                llm_call_delay_seconds=_non_negative_float(
                    parallelism.get("llm_call_delay_seconds", 0.0),
                    0.0,
                ),
            ),
        )
