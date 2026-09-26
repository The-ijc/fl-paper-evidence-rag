"""Compare FL-LLM generator capacity with one frozen evidence set."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from urllib import request as urllib_request


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from generator_backend import (  # noqa: E402
    OllamaGeneratorBackend,
    QwenGeneratorBackend,
    validate_evidence_citations,
)
from rag_agent import (  # noqa: E402
    FLResearchAgent,
    INSUFFICIENT_EVIDENCE_ANSWER,
    INVALID_ATTRIBUTION_ANSWER,
    route_question,
)


OUTPUT_PATH = PROJECT_ROOT / "results" / "generator_capacity_eval_0_5b_3b_7b.json"
OLLAMA_BASE_URL = "http://localhost:11434"

CASES = (
    {
        "id": "critical_fedprox_scaffold",
        "kind": "comparison",
        "question": "Compare FedProx and SCAFFOLD.",
        "source": "fixed critical case",
    },
    {
        "id": "critical_personalized_fl",
        "kind": "personalization",
        "question": (
            "How do personalized federated learning methods balance global "
            "and local objectives?"
        ),
        "source": "fixed critical case / Gradio example",
    },
    {
        "id": "critical_fedprox_single",
        "kind": "single_method",
        "question": "How does FedProx handle client heterogeneity?",
        "source": "fixed critical case",
    },
    {
        "id": "extended_fedbn_single",
        "kind": "single_method",
        "question": "How does FedBN handle feature shift?",
        "source": "Gradio example",
    },
    {
        "id": "extended_fedprox_fedbn",
        "kind": "comparison",
        "question": "Compare FedProx and FedBN.",
        "source": "requested regression case",
    },
    {
        "id": "extended_personalized_comparison",
        "kind": "personalization",
        "question": (
            "Which papers should be retrieved to compare \"Personalized "
            "Federated Learning with Moreau Envelopes\" with \"Personalized "
            "Cross-Silo Federated Learning on Non-IID Data\"?"
        ),
        "source": "FL100-R045",
    },
    {
        "id": "extended_model_heterogeneity",
        "kind": "model_heterogeneity",
        "question": "What is model-heterogeneous federated learning?",
        "source": "Gradio example",
    },
    {
        "id": "extended_distillation",
        "kind": "distillation",
        "question": "How is knowledge distillation used in federated learning?",
        "source": "Gradio example",
    },
    {
        "id": "extended_federated_lora",
        "kind": "federated_lora",
        "question": "How can LoRA be used in federated learning?",
        "source": "Gradio example",
    },
    {
        "id": "critical_insufficient",
        "kind": "insufficient",
        "question": (
            "当前知识库是否足以回答 FedAvg 在生产系统中的安全聚合协议细节？"
        ),
        "source": "current real insufficient case",
    },
)

MODEL_SPECS = (
    {
        "id": "qwen2_5_0_5b_transformers",
        "factory": lambda: QwenGeneratorBackend(),
        "ollama_model": None,
    },
    {
        "id": "qwen2_5_3b_ollama",
        "factory": lambda: OllamaGeneratorBackend(
            model_name="qwen2.5:3b-instruct-q4_K_M"
        ),
        "ollama_model": "qwen2.5:3b-instruct-q4_K_M",
    },
    {
        "id": "qwen2_5_7b_ollama",
        "factory": lambda: OllamaGeneratorBackend(
            model_name="qwen2.5:7b-instruct-q4_K_M"
        ),
        "ollama_model": "qwen2.5:7b-instruct-q4_K_M",
    },
)


def write_report(report: dict) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(OUTPUT_PATH)


def unload_ollama_model(model_name: str) -> None:
    payload = json.dumps({
        "model": model_name,
        "keep_alive": 0,
    }).encode("utf-8")
    http_request = urllib_request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib_request.urlopen(http_request, timeout=30) as response:
        response.read()


def freeze_cases(agent: FLResearchAgent) -> dict[str, dict]:
    frozen: dict[str, dict] = {}
    for definition in CASES:
        question = definition["question"]
        results = agent.retrieve(question, top_k=3)
        context = agent.build_context(results)
        frozen[definition["id"]] = {
            **definition,
            "route": route_question(question),
            "evidence_status": agent.evaluate_evidence_status(
                question,
                results,
            ),
            "results": results,
            "context": context,
            "context_sha256": hashlib.sha256(
                context.encode("utf-8")
            ).hexdigest(),
        }
        print(
            f"FIXED {definition['id']} "
            f"{frozen[definition['id']]['evidence_status']}",
            flush=True,
        )
    return frozen


def evaluate_case(
    agent: FLResearchAgent,
    backend,
    case: dict,
) -> dict:
    started = time.perf_counter()
    if case["evidence_status"] == "insufficient":
        return {
            "model_invoked": False,
            "initial_answer": None,
            "revision_triggered": False,
            "revised_answer": None,
            "candidate_answer": None,
            "final_answer": INSUFFICIENT_EVIDENCE_ANSWER,
            "summary_hidden": False,
            "citation_validation": None,
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    initial_answer = backend.generate(
        question=case["question"],
        route=case["route"],
        context=case["context"],
        max_new_tokens=220,
    )
    validation = agent.validate_generated_answer(
        initial_answer,
        case["results"],
        case["question"],
    )
    initial_validation = validation
    revision_triggered = not validation["is_valid"]
    revised_answer = None
    candidate_answer = initial_answer

    if revision_triggered:
        revised_answer = backend.revise(
            question=case["question"],
            route=case["route"],
            context=case["context"],
            previous_answer=initial_answer,
            max_new_tokens=220,
        )
        candidate_answer = revised_answer
        validation = agent.validate_generated_answer(
            candidate_answer,
            case["results"],
            case["question"],
        )
        validation["attempts"] = 2
        validation["initial_failure"] = {
            key: value
            for key, value in initial_validation.items()
            if key != "allowed_ids"
        }
    else:
        validation["attempts"] = 1

    citation_only = validate_evidence_citations(
        candidate_answer,
        {f"E{rank}" for rank in range(1, len(case["results"]) + 1)},
    )
    summary_hidden = not validation["is_valid"]
    final_answer = (
        INVALID_ATTRIBUTION_ANSWER
        if summary_hidden
        else candidate_answer
    )
    return {
        "model_invoked": True,
        "initial_answer": initial_answer,
        "revision_triggered": revision_triggered,
        "revised_answer": revised_answer,
        "candidate_answer": candidate_answer,
        "final_answer": final_answer,
        "summary_hidden": summary_hidden,
        "citation_only_valid": citation_only["is_valid"],
        "citation_validation": validation,
        "latency_seconds": round(time.perf_counter() - started, 3),
    }


def summarize(cases: dict[str, dict], outputs: dict[str, dict]) -> dict:
    sufficient_ids = [
        case_id
        for case_id, case in cases.items()
        if case["evidence_status"] == "sufficient"
    ]
    comparison_ids = [
        case_id
        for case_id in sufficient_ids
        if cases[case_id]["kind"] == "comparison"
    ]
    latencies = [outputs[case_id]["latency_seconds"] for case_id in sufficient_ids]
    valid_visible = [
        case_id
        for case_id in sufficient_ids
        if not outputs[case_id]["summary_hidden"]
        and outputs[case_id]["citation_validation"]["is_valid"]
    ]
    citation_valid = [
        case_id
        for case_id in sufficient_ids
        if outputs[case_id]["citation_only_valid"]
    ]
    attribution_valid = [
        case_id
        for case_id in sufficient_ids
        if outputs[case_id]["citation_validation"]["claim_attribution"][
            "is_valid"
        ]
    ]
    complete_comparisons = [
        case_id
        for case_id in comparison_ids
        if outputs[case_id]["citation_validation"]["answer_scope"]["is_valid"]
    ]
    unsupported_claims = sum(
        1
        for case_id in sufficient_ids
        for issue in outputs[case_id]["citation_validation"][
            "claim_attribution"
        ]["issues"]
        if issue["type"] == "unsupported_risky_claim"
    )
    return {
        "sufficient_case_count": len(sufficient_ids),
        "valid_visible_answer_count": len(valid_visible),
        "valid_visible_answer_rate": len(valid_visible) / len(sufficient_ids),
        "comparison_count": len(comparison_ids),
        "comparison_complete_count": len(complete_comparisons),
        "comparison_completeness_rate": (
            len(complete_comparisons) / len(comparison_ids)
        ),
        "citation_valid_count": len(citation_valid),
        "citation_validity_rate": len(citation_valid) / len(sufficient_ids),
        "cross_evidence_attribution_valid_count": len(attribution_valid),
        "cross_evidence_attribution_valid_rate": (
            len(attribution_valid) / len(sufficient_ids)
        ),
        "unsupported_claim_count": unsupported_claims,
        "revision_count": sum(
            outputs[case_id]["revision_triggered"]
            for case_id in sufficient_ids
        ),
        "hidden_summary_count": sum(
            outputs[case_id]["summary_hidden"]
            for case_id in sufficient_ids
        ),
        "mean_generation_latency_seconds": statistics.mean(latencies),
        "median_generation_latency_seconds": statistics.median(latencies),
    }


def public_case_record(case: dict) -> dict:
    return {
        key: value
        for key, value in case.items()
        if key not in {"results", "context"}
    } | {
        "sources": [
            {
                "rank": rank,
                "chunk_id": item.get("chunk_id"),
                "paper_id": item.get("paper_id"),
                "title": item.get("title"),
                "page": item.get("page"),
                "score": item.get("score"),
            }
            for rank, item in enumerate(case["results"], start=1)
        ]
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    agent = FLResearchAgent(
        load_generator=False,
        retriever_version="v3_1",
    )
    frozen_cases = freeze_cases(agent)
    report = {
        "evaluation_type": "generator engineering evaluation",
        "retriever_version": agent.retriever_version,
        "top_k": 3,
        "cases": {
            case_id: public_case_record(case)
            for case_id, case in frozen_cases.items()
        },
        "models": {},
    }
    write_report(report)

    for spec in MODEL_SPECS:
        print(f"MODEL {spec['id']}", flush=True)
        backend = spec["factory"]()
        outputs = {}
        for case_id, case in frozen_cases.items():
            print(f"RUN {spec['id']} {case_id}", flush=True)
            outputs[case_id] = evaluate_case(agent, backend, case)
        report["models"][spec["id"]] = {
            "model_info": backend.get_model_info(),
            "summary": summarize(frozen_cases, outputs),
            "outputs": outputs,
        }
        write_report(report)
        del backend
        gc.collect()
        if spec["ollama_model"]:
            unload_ollama_model(spec["ollama_model"])

    print(f"SAVED {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
