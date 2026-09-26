"""FL-LLM evidence-first research interface."""

from __future__ import annotations

import sys
import traceback

import gradio as gr

from generator_backend import GeneratorUnavailableError, OllamaGeneratorBackend
from rag_agent import FLResearchAgent
from ui_components import (
    APP_CSS,
    APP_JS,
    BACKGROUND_HTML,
    FOOTER_HTML,
    HEADER_HTML,
    HERO_HTML,
    SEARCH_START_JS,
    render_error,
    render_initial,
    render_processing,
    render_result,
)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(errors="replace")


print("Initializing FL-LLM with the current hybrid retriever...")
agent = FLResearchAgent(
    retriever_version="v3_1",
    generator_backend="ollama",
    generator_model_name="qwen2.5:7b-instruct-q4_K_M",
)
ollama_available_at_startup = (
    isinstance(agent.generator, OllamaGeneratorBackend)
    and agent.generator.is_available()
)
print(f"Ollama API available at startup: {ollama_available_at_startup}")


EXAMPLE_QUERIES = (
    ("FedProx vs SCAFFOLD", "Compare FedProx and SCAFFOLD."),
    ("FedBN feature shift", "How does FedBN handle feature shift?"),
    (
        "Model-Heterogeneous FL",
        "What is model-heterogeneous federated learning?",
    ),
    (
        "Knowledge Distillation",
        "How is knowledge distillation used in federated learning?",
    ),
    ("Federated LoRA", "How can LoRA be used in federated learning?"),
    (
        "Personalized FL",
        "How do personalized federated learning methods balance global and local objectives?",
    ),
)


def search_research(question: str, top_k: int):
    """Yield processing and final UI states without changing backend behavior."""
    normalized_question = (question or "").strip()
    if not normalized_question:
        yield (
            render_initial("Enter a research question first."),
            gr.update(value="Search Evidence", interactive=True),
        )
        return

    yield (
        render_processing(),
        gr.update(value="Searching...", interactive=False),
    )

    try:
        prepared = agent.prepare_answer(
            question=normalized_question,
            top_k=int(top_k),
        )
        if prepared["evidence_status"] == "insufficient":
            result = agent.answer_prepared(prepared)
            yield (
                render_result(result),
                gr.update(value="Search Evidence", interactive=True),
            )
            return

        yield (
            render_result(prepared, generation_pending=True),
            gr.update(value="Generating with 7B...", interactive=False),
        )

        try:
            result = agent.answer_prepared(prepared)
            output = render_result(result)
        except GeneratorUnavailableError:
            traceback.print_exc()
            output = render_result(
                prepared,
                generation_error=(
                    "7B local generator is unavailable. "
                    "Please start Ollama and try again."
                ),
            )
    except Exception:
        traceback.print_exc()
        output = render_error()

    yield (
        output,
        gr.update(value="Search Evidence", interactive=True),
    )


def reset_interface():
    return (
        "",
        render_initial(),
        gr.update(value="Search Evidence", interactive=True),
    )


APP_THEME = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="violet",
    neutral_hue="slate",
)


with gr.Blocks(
    title="FL-LLM | Evidence-First Research Assistant",
    fill_width=True,
) as demo:
    gr.HTML(BACKGROUND_HTML, container=False)

    with gr.Column(elem_classes="app-shell"):
        gr.HTML(HEADER_HTML, container=False)

        with gr.Column(elem_classes="main-column"):
            gr.HTML(HERO_HTML, container=False)

            with gr.Group(elem_id="search-shell"):
                with gr.Row(elem_classes="search-inner"):
                    question_input = gr.Textbox(
                        placeholder="Ask a federated learning research question...",
                        lines=2,
                        max_lines=5,
                        show_label=False,
                        container=False,
                        elem_id="research-query",
                    )
                    search_button = gr.Button(
                        "Search Evidence",
                        variant="primary",
                        elem_id="search-button",
                    )

                with gr.Row(elem_classes="search-footer"):
                    top_k_input = gr.Radio(
                        choices=[3, 5],
                        value=3,
                        label="Evidence depth",
                        elem_classes="depth-control",
                    )
                    clear_button = gr.Button(
                        "Clear",
                        variant="secondary",
                        elem_id="clear-button",
                    )

            with gr.Row(elem_classes="try-row"):
                gr.HTML(
                    '<span class="try-label">Try asking</span>',
                    container=False,
                )
                example_buttons = []
                for label, _ in EXAMPLE_QUERIES:
                    example_buttons.append(
                        gr.Button(
                            label,
                            variant="secondary",
                            size="sm",
                            elem_classes="query-chip",
                        )
                    )

            research_output = gr.HTML(
                value=render_initial(),
                elem_id="research-output",
                container=False,
                padding=False,
            )

        gr.HTML(FOOTER_HTML, container=False)

    for button, (_, query) in zip(example_buttons, EXAMPLE_QUERIES):
        button.click(
            fn=lambda value=query: value,
            outputs=question_input,
            queue=False,
            show_progress="hidden",
        )

    search_event = search_button.click(
        fn=search_research,
        inputs=[question_input, top_k_input],
        outputs=[research_output, search_button],
        js=SEARCH_START_JS,
        show_progress="hidden",
        trigger_mode="once",
        concurrency_limit=1,
        concurrency_id="research-search",
    )
    question_input.submit(
        fn=search_research,
        inputs=[question_input, top_k_input],
        outputs=[research_output, search_button],
        js=SEARCH_START_JS,
        show_progress="hidden",
        trigger_mode="once",
        concurrency_limit=1,
        concurrency_id="research-search",
    )
    clear_button.click(
        fn=reset_interface,
        outputs=[question_input, research_output, search_button],
        cancels=[search_event],
        queue=False,
        show_progress="hidden",
    )


if __name__ == "__main__":
    demo.queue(max_size=8, default_concurrency_limit=1).launch(
        inbrowser=True,
        theme=APP_THEME,
        css=APP_CSS,
        js=APP_JS,
    )
