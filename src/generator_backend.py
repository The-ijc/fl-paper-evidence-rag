from abc import ABC, abstractmethod
import json
from pathlib import Path
import re
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request
import warnings

import torch

from sft_pipeline import (
    build_system_prompt,
    build_user_prompt,
    resolve_model_source,
)


GENERATOR_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OLLAMA_GENERATOR_MODEL_NAME = "qwen2.5:7b-instruct-q4_K_M"
OLLAMA_BASE_URL = "http://localhost:11434"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GENERATION_DEFAULTS = {
    "do_sample": False,
    "temperature": None,
}

EVIDENCE_CITATION_PATTERN = re.compile(r"\[E([1-9]\d*)\]")
BRACKET_REFERENCE_PATTERN = re.compile(r"\[([^\]\n]{1,80})\]")
SENTENCE_PATTERN = re.compile(r".*?(?:[.!?。！？](?:\s+|$)|$)", re.DOTALL)
CITATION_AT_SENTENCE_END_PATTERN = re.compile(
    r"(?:\[E[1-9]\d*\])+\s*[.!?。！？]?$"
)
CONTEXT_HEADER_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:Paper|Source file|Page|Evidence)\s*:",
    re.IGNORECASE,
)
SCOPED_CLAIM_PATTERN = re.compile(
    r"(?:^|\n)\s*\[?(E[1-9]\d*)\]?\s*(?::|：|-)?\s+",
    re.MULTILINE,
)
GENERALIZATION_PATTERN = re.compile(
    r"\b(?:these|all|such)\s+(?:methods|approaches|techniques)\b"
    r"|\brecent efforts\b"
    r"|personalized federated learning methods"
    r"|(?:这些|上述|所有)(?:方法|技术|方案)",
    re.IGNORECASE,
)
SINGLE_SOURCE_MECHANISMS = (
    "lora",
    "moreau envelope",
    "proximal term",
    "control variate",
    "batch normalization",
    "knowledge distillation",
)
RISKY_CLAIM_TERMS = {
    "best": ("best",),
    "outperform": ("outperform", "outperforms", "outperformed"),
    "faster": ("faster",),
    "slower": ("slower",),
    "communication cost": ("communication cost",),
    "lower communication": ("lower communication",),
    "larger step size": ("larger step size",),
    "stronger privacy": ("stronger privacy",),
}


class GeneratorUnavailableError(RuntimeError):
    """Raised when a configured external generator cannot be reached."""


def normalize_attributed_draft(
    draft: str,
    allowed_ids: set[str],
) -> str:
    """Convert evidence-scoped model lines into safe inline citations."""
    matches = list(SCOPED_CLAIM_PATTERN.finditer(draft))
    normalized: list[str] = []

    for index, match in enumerate(matches):
        evidence_id = match.group(1)
        if evidence_id not in allowed_ids:
            continue

        end = matches[index + 1].start() if index + 1 < len(matches) else len(draft)
        claim_block = draft[match.end():end].strip()
        if not claim_block or CONTEXT_HEADER_PATTERN.search(claim_block):
            continue

        claim_block = BRACKET_REFERENCE_PATTERN.sub("", claim_block).strip()
        first_sentence_match = next(
            (
                sentence.group(0).strip()
                for sentence in SENTENCE_PATTERN.finditer(claim_block)
                if sentence.group(0).strip()
            ),
            "",
        )
        claim = first_sentence_match.rstrip(".!?。！？ ").strip()
        if not claim or not re.search(r"[A-Za-z\u4e00-\u9fff]", claim):
            continue

        normalized.append(f"{claim} [{evidence_id}].")

    return "\n\n".join(dict.fromkeys(normalized))


def audit_claim_attribution(
    answer: str,
    evidence_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Catch lexical cross-evidence transfers and unsupported comparisons."""
    evidence = {
        f"E{rank}": " ".join([
            str(item.get("title", "")),
            str(item.get("text", "")),
        ]).casefold()
        for rank, item in enumerate(evidence_items, start=1)
    }
    issues: list[dict[str, Any]] = []
    sentences = [
        match.group(0).strip()
        for match in SENTENCE_PATTERN.finditer(answer)
        if match.group(0).strip()
    ]

    for sentence_index, sentence in enumerate(sentences, start=1):
        lowered = sentence.casefold()
        cited_ids = {
            f"E{match.group(1)}"
            for match in EVIDENCE_CITATION_PATTERN.finditer(sentence)
        }
        cited_evidence = " ".join(
            evidence.get(evidence_id, "") for evidence_id in cited_ids
        )

        for label, variants in RISKY_CLAIM_TERMS.items():
            if any(variant in lowered for variant in variants) and not any(
                variant in cited_evidence for variant in variants
            ):
                issues.append({
                    "sentence": sentence_index,
                    "type": "unsupported_risky_claim",
                    "term": label,
                    "cited_ids": sorted(cited_ids),
                })

        for mechanism in SINGLE_SOURCE_MECHANISMS:
            if mechanism not in lowered:
                continue
            supporting_ids = {
                evidence_id
                for evidence_id, text in evidence.items()
                if mechanism in text
            }
            if len(supporting_ids) != 1:
                continue
            if not supporting_ids.issubset(cited_ids):
                issues.append({
                    "sentence": sentence_index,
                    "type": "mechanism_cited_to_wrong_evidence",
                    "term": mechanism,
                    "supporting_ids": sorted(supporting_ids),
                    "cited_ids": sorted(cited_ids),
                })
            if GENERALIZATION_PATTERN.search(sentence):
                issues.append({
                    "sentence": sentence_index,
                    "type": "single_source_mechanism_generalized",
                    "term": mechanism,
                    "supporting_ids": sorted(supporting_ids),
                })

    return {"is_valid": not issues, "issues": issues}


def audit_answer_scope(
    answer: str,
    evidence_items: list[dict[str, Any]],
    required_methods: list[str],
) -> dict[str, Any]:
    """Check sentence completeness and explicit multi-method coverage."""
    sentences = [
        match.group(0).strip()
        for match in SENTENCE_PATTERN.finditer(answer)
        if match.group(0).strip()
    ]
    fragment_sentences = [
        index
        for index, sentence in enumerate(sentences, start=1)
        if re.match(r"^[a-z]", sentence)
        and not re.match(r"^(?:pFedMe|q-FedAvg)\b", sentence)
    ]
    lowered_answer = answer.casefold()
    missing_methods: list[str] = []
    unsupported_method_citations: list[str] = []

    if len(required_methods) > 1:
        for method in required_methods:
            if method.casefold() not in lowered_answer:
                missing_methods.append(method)
                continue

            supporting_ids = {
                f"E{rank}"
                for rank, item in enumerate(evidence_items, start=1)
                if method.casefold() in " ".join([
                    str(item.get("title", "")),
                    str(item.get("text", "")),
                    " ".join(item.get("matched_entities", [])),
                ]).casefold()
            }
            method_is_supported = any(
                method.casefold() in sentence.casefold()
                and any(
                    f"[{evidence_id}]" in sentence
                    for evidence_id in supporting_ids
                )
                for sentence in sentences
            )
            if not method_is_supported:
                unsupported_method_citations.append(method)

    return {
        "is_valid": not fragment_sentences
        and not missing_methods
        and not unsupported_method_citations,
        "fragment_sentences": fragment_sentences,
        "missing_methods": missing_methods,
        "unsupported_method_citations": unsupported_method_citations,
    }


def validate_evidence_citations(
    answer: str,
    allowed_ids: set[str],
) -> dict[str, Any]:
    """Audit inline evidence IDs without attempting semantic judgment."""
    citations = [
        f"E{match.group(1)}"
        for match in EVIDENCE_CITATION_PATTERN.finditer(answer)
    ]
    invalid_ids = sorted({
        citation for citation in citations if citation not in allowed_ids
    })

    invalid_formats = sorted({
        match.group(0)
        for match in BRACKET_REFERENCE_PATTERN.finditer(answer)
        if match.group(0) not in {f"[{item}]" for item in allowed_ids}
    })
    sentences = [
        match.group(0).strip()
        for match in SENTENCE_PATTERN.finditer(answer)
        if match.group(0).strip()
    ]
    uncited_sentences = [
        index
        for index, sentence in enumerate(sentences, start=1)
        if re.search(r"[A-Za-z\u4e00-\u9fff]", sentence)
        and not EVIDENCE_CITATION_PATTERN.search(sentence)
    ]
    misplaced_citations = [
        index
        for index, sentence in enumerate(sentences, start=1)
        if EVIDENCE_CITATION_PATTERN.search(sentence)
        and not CITATION_AT_SENTENCE_END_PATTERN.search(sentence)
    ]
    context_leakage = bool(CONTEXT_HEADER_PATTERN.search(answer))
    references_section = bool(re.search(
        r"(?:^|\n)\s*(?:references|参考文献)\s*:?",
        answer,
        re.IGNORECASE,
    ))

    return {
        "is_valid": bool(citations)
        and not invalid_ids
        and not invalid_formats
        and not uncited_sentences
        and not misplaced_citations
        and not context_leakage
        and not references_section,
        "allowed_ids": sorted(allowed_ids),
        "cited_ids": list(dict.fromkeys(citations)),
        "invalid_ids": invalid_ids,
        "invalid_formats": invalid_formats,
        "uncited_sentences": uncited_sentences,
        "misplaced_citations": misplaced_citations,
        "context_leakage": context_leakage,
        "references_section": references_section,
    }


class GeneratorBackend(ABC):
    """Boundary for evidence-grounded answer generation."""

    @abstractmethod
    def generate(
        self,
        question: str,
        route: str,
        context: str,
        max_new_tokens: int = 320,
    ) -> str:
        """Generate an answer from the supplied evidence context."""

    @abstractmethod
    def revise(
        self,
        question: str,
        route: str,
        context: str,
        previous_answer: str,
        max_new_tokens: int = 320,
    ) -> str:
        """Rewrite a draft that failed evidence-attribution validation."""

    @abstractmethod
    def get_model_info(self) -> dict:
        """Describe the active base model and optional adapter."""


class QwenGeneratorBackend(GeneratorBackend):
    """Current base-Qwen implementation of the generator boundary."""

    def __init__(
        self,
        model_name: str = GENERATOR_MODEL_NAME,
        adapter_path: str | Path | None = None,
        device: str = DEVICE,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.adapter_path_input = (
            str(adapter_path)
            if adapter_path is not None
            else None
        )
        self.adapter_path = self._resolve_adapter_path(adapter_path)

        if self.adapter_path is not None:
            self._validate_adapter_config(self.adapter_path)

        model_source = resolve_model_source(model_name, local_files_only=True)
        print("正在加载回答模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_source,
            local_files_only=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            model_source,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(device)

        if self.adapter_path is None:
            self.model = base_model
        else:
            from peft import PeftModel

            print(f"正在加载 LoRA Adapter：{self.adapter_path}")
            with warnings.catch_warnings(record=True) as load_warnings:
                warnings.simplefilter("always")
                self.model = PeftModel.from_pretrained(
                    base_model,
                    str(self.adapter_path),
                    # The existing debug adapter was saved from a nested
                    # PeftModel and contains one extra PEFT key prefix.
                    key_mapping={r"^base_model\.model\.": ""},
                ).to(device)

            missing_key_warnings = [
                item
                for item in load_warnings
                if "missing adapter keys" in str(item.message).lower()
            ]

            if missing_key_warnings:
                raise RuntimeError(
                    "LoRA adapter loading failed because checkpoint keys "
                    "did not match the model."
                )

            for item in load_warnings:
                warnings.warn(
                    str(item.message),
                    item.category,
                    stacklevel=2,
                )

            self._verify_lora_loaded(PeftModel)

        self.model.eval()

    @staticmethod
    def _resolve_adapter_path(
        adapter_path: str | Path | None,
    ) -> Path | None:
        if adapter_path is None:
            return None

        path = Path(adapter_path).expanduser()

        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path

        path = path.resolve()

        if not path.exists():
            raise FileNotFoundError(
                f"LoRA adapter path does not exist: {path}"
            )

        if not path.is_dir():
            raise NotADirectoryError(
                f"LoRA adapter path is not a directory: {path}"
            )

        return path

    def _validate_adapter_config(self, adapter_path: Path) -> None:
        config_path = adapter_path / "adapter_config.json"

        if not config_path.exists():
            raise FileNotFoundError(
                f"LoRA adapter config does not exist: {config_path}"
            )

        try:
            adapter_config = json.loads(
                config_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                f"LoRA adapter config is not valid JSON: {config_path}"
            ) from error

        peft_type = adapter_config.get("peft_type")

        if peft_type != "LORA":
            raise ValueError(
                "Adapter is not a LoRA adapter: "
                f"peft_type={peft_type!r}, path={config_path}"
            )

        declared_base_model = adapter_config.get(
            "base_model_name_or_path"
        )

        if declared_base_model is None:
            warnings.warn(
                "LoRA adapter config does not declare "
                "base_model_name_or_path; base-model compatibility cannot "
                f"be verified for {adapter_path}.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        if declared_base_model.rstrip("/") != self.model_name.rstrip("/"):
            raise ValueError(
                "LoRA adapter base model mismatch: "
                f"adapter expects {declared_base_model!r}, "
                f"but generator requested {self.model_name!r}."
            )

    def _verify_lora_loaded(self, peft_model_class: type) -> None:
        if not isinstance(self.model, peft_model_class):
            raise RuntimeError(
                "LoRA adapter loading failed: model is not a PeftModel."
            )

        has_lora_parameters = any(
            "lora_A" in name or "lora_B" in name
            for name, _ in self.model.named_parameters()
        )

        if not has_lora_parameters:
            raise RuntimeError(
                "LoRA adapter loading failed: no lora_A/lora_B parameters "
                "were found."
            )

        active_adapters = getattr(self.model, "active_adapters", None)

        if not active_adapters:
            raise RuntimeError(
                "LoRA adapter loading failed: no active adapter was found."
            )

    def get_model_info(self) -> dict:
        return {
            "mode": "lora" if self.adapter_path is not None else "base",
            "base_model": self.model_name,
            "adapter": self.adapter_path_input,
            "resolved_adapter_path": (
                str(self.adapter_path) if self.adapter_path is not None else None
            ),
        }

    @staticmethod
    def build_messages(
        question: str,
        route: str,
        context: str,
    ) -> list[dict[str, str]]:
        """Build the exact two-message Runtime prompt."""
        return [
            {"role": "system", "content": build_system_prompt(route)},
            {
                "role": "user",
                "content": build_user_prompt(question, context),
            },
        ]

    def input_trace(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
    ) -> dict[str, Any]:
        """Return serialization details without running generation."""
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        tokenized = self.tokenizer(prompt_text, return_tensors="pt")
        return {
            "system_message": messages[0]["content"],
            "user_message": messages[1]["content"],
            "prompt_text": prompt_text,
            "input_token_count": int(tokenized.input_ids.shape[1]),
            "model": self.get_model_info(),
            "generation": {
                "max_new_tokens": max_new_tokens,
                "do_sample": GENERATION_DEFAULTS["do_sample"],
                "temperature": GENERATION_DEFAULTS["temperature"],
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "chat_template": "tokenizer.apply_chat_template",
                "add_generation_prompt": True,
            },
        }

    def generate_from_messages(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 320,
    ) -> str:
        """Generate from already-built messages using Runtime parameters."""
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=GENERATION_DEFAULTS["do_sample"],
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = output_ids[:, inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True,
        ).strip()

    def generate(
        self,
        question: str,
        route: str,
        context: str,
        max_new_tokens: int = 320,
    ) -> str:
        draft = self.generate_from_messages(
            self.build_messages(question, route, context),
            max_new_tokens=max_new_tokens,
        )
        allowed_ids = set(EVIDENCE_CITATION_PATTERN.findall(context))
        allowed_ids = {f"E{item}" for item in allowed_ids}
        return normalize_attributed_draft(draft, allowed_ids) or draft

    def revise(
        self,
        question: str,
        route: str,
        context: str,
        previous_answer: str,
        max_new_tokens: int = 320,
    ) -> str:
        messages = self.build_messages(question, route, context)
        messages.extend([
            {"role": "assistant", "content": previous_answer},
            {
                "role": "user",
                "content": (
                    "The draft failed evidence-attribution validation. "
                    "Rewrite it from scratch as 1 to 3 evidence-scoped lines. "
                    "Use exactly the format E1: claim. Each line may use only "
                    "the matching evidence item and must begin with its actual "
                    "paper or method name. Omit every uncertain claim. "
                    "Return only the scoped lines."
                ),
            },
        ])
        draft = self.generate_from_messages(
            messages,
            max_new_tokens=max_new_tokens,
        )
        allowed_ids = set(EVIDENCE_CITATION_PATTERN.findall(context))
        allowed_ids = {f"E{item}" for item in allowed_ids}
        return normalize_attributed_draft(draft, allowed_ids) or draft


class OllamaGeneratorBackend(GeneratorBackend):
    """Ollama-backed generator using the shared evidence prompt."""

    def __init__(
        self,
        model_name: str = OLLAMA_GENERATOR_MODEL_NAME,
        base_url: str = OLLAMA_BASE_URL,
        request_timeout: float = 300.0,
        keep_alive: str = "5m",
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        self.keep_alive = keep_alive

    @staticmethod
    def build_messages(
        question: str,
        route: str,
        context: str,
    ) -> list[dict[str, str]]:
        """Build the same two-message Runtime prompt as Transformers."""
        return QwenGeneratorBackend.build_messages(question, route, context)

    def get_model_info(self) -> dict:
        return {
            "mode": "ollama",
            "base_model": self.model_name,
            "adapter": None,
            "base_url": self.base_url,
            "keep_alive": self.keep_alive,
        }

    def is_available(self) -> bool:
        """Check the local Ollama API without loading a model."""
        try:
            with urllib_request.urlopen(
                f"{self.base_url}/api/version",
                timeout=min(self.request_timeout, 5.0),
            ) as response:
                return response.status == 200
        except (urllib_error.HTTPError, urllib_error.URLError, TimeoutError):
            return False

    def input_trace(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
    ) -> dict[str, Any]:
        return {
            "system_message": messages[0]["content"],
            "user_message": messages[1]["content"],
            "prompt_text": None,
            "input_token_count": None,
            "model": self.get_model_info(),
            "generation": {
                "max_new_tokens": max_new_tokens,
                "do_sample": GENERATION_DEFAULTS["do_sample"],
                "temperature": 0,
                "chat_template": "ollama_model_template",
                "endpoint": "/api/chat",
            },
        }

    def generate_from_messages(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 320,
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": max_new_tokens,
            },
            "keep_alive": self.keep_alive,
        }
        http_request = urllib_request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib_request.urlopen(
                http_request,
                timeout=self.request_timeout,
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib_error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama request failed with HTTP {error.code}: {details}"
            ) from error
        except urllib_error.URLError as error:
            raise GeneratorUnavailableError(
                f"Ollama is unavailable at {self.base_url}: {error.reason}"
            ) from error

        message = result.get("message", {})
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "Ollama returned no assistant content: "
                f"done_reason={result.get('done_reason')!r}"
            )
        return content.strip()

    @staticmethod
    def _allowed_evidence_ids(context: str) -> set[str]:
        return {
            f"E{item}"
            for item in EVIDENCE_CITATION_PATTERN.findall(context)
        }

    def generate(
        self,
        question: str,
        route: str,
        context: str,
        max_new_tokens: int = 320,
    ) -> str:
        draft = self.generate_from_messages(
            self.build_messages(question, route, context),
            max_new_tokens=max_new_tokens,
        )
        return (
            normalize_attributed_draft(
                draft,
                self._allowed_evidence_ids(context),
            )
            or draft
        )

    def revise(
        self,
        question: str,
        route: str,
        context: str,
        previous_answer: str,
        max_new_tokens: int = 320,
    ) -> str:
        messages = self.build_messages(question, route, context)
        messages.extend([
            {"role": "assistant", "content": previous_answer},
            {
                "role": "user",
                "content": (
                    "The draft failed evidence-attribution validation. "
                    "Rewrite it from scratch as 1 to 3 evidence-scoped lines. "
                    "Use exactly the format E1: claim. Each line may use only "
                    "the matching evidence item and must begin with its actual "
                    "paper or method name. Omit every uncertain claim. "
                    "Return only the scoped lines."
                ),
            },
        ])
        draft = self.generate_from_messages(
            messages,
            max_new_tokens=max_new_tokens,
        )
        return (
            normalize_attributed_draft(
                draft,
                self._allowed_evidence_ids(context),
            )
            or draft
        )
