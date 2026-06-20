import gradio as gr

from evidence_cleaning import clean_evidence_preview
from rag_agent import FLResearchAgent


print("正在初始化 FL Research Agent，请稍候...")
agent = FLResearchAgent()


def format_sources(sources: list[dict]) -> str:
    """把检索证据整理为 Markdown。"""
    if not sources:
        return "未检索到可展示的论文证据。"

    lines = ["### 检索来源"]

    for rank, source in enumerate(sources, start=1):
        preview = clean_evidence_preview(source["text"].replace("\n", " "))[:450]

        lines.append(
            f"""
**[{rank}] {source["source_file"]}**  
- 页码：{source["page"]}  
- 相似度：`{source["score"]:.4f}`  
- 选择原因：`{source.get("selection_reason", "semantic")}`  
- 匹配算法：`{source.get("matched_algorithm", "-")}`  
- 证据片段：{preview}...
"""
        )

    return "\n".join(lines)


def answer_question(question: str, top_k: int):
    """Gradio 调用的主函数。"""
    question = (question or "").strip()

    if not question:
        return (
            "请输入一个联邦学习相关问题。",
            "",
            "",
        )

    result = agent.ask(
        question=question,
        top_k=int(top_k),
    )

    status_text = (
        "### Evidence status\n"
        f"- 状态：`{result.get('evidence_status', 'unknown')}`\n"
        f"- 当前索引：`{result.get('index_version', 'unknown')}`\n"
        f"- 当前路由：`{result['route']}`"
    )
    source_text = format_sources(result["sources"])
    summary_text = (
        "### Experimental local summary\n"
        "该回答仅由本地小模型基于检索证据生成，需以论文证据为准。\n\n"
        f"{result['answer']}"
    )

    return (
        status_text,
        source_text,
        summary_text,
    )


with gr.Blocks(
    title="FL-LLM Research Agent",
    theme=gr.themes.Soft(),
) as demo:
    gr.Markdown(
        """
# FL-LLM：联邦学习 Research Agent

基于 **FAISS 检索 + 联邦学习论文知识库 + Qwen** 的研究辅助原型。  
系统会先判断问题类型，再检索相关论文片段，并展示回答依据。
"""
    )

    with gr.Row():
        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="请输入联邦学习问题",
                placeholder="例如：FedProx 为什么能够缓解 Non-IID 数据下的 client drift？",
                lines=4,
            )

            top_k_input = gr.Slider(
                minimum=1,
                maximum=5,
                value=3,
                step=1,
                label="检索论文片段数量 Top-K",
            )

            with gr.Row():
                ask_button = gr.Button(
                    "开始分析",
                    variant="primary",
                )
                clear_button = gr.ClearButton(
                    value="清空",
                )

            gr.Examples(
                examples=[
                    ["FedProx 为什么能够缓解 Non-IID 数据下的 client drift？"],
                    ["FedNova 主要解决什么问题？"],
                    ["FedBN 为什么不聚合 Batch Normalization 参数？"],
                    ["异步联邦学习为什么可能提高吞吐量，却降低优化稳定性？"],
                    ["联邦 LoRA 中为什么基础模型版本必须保持一致？"],
                ],
                inputs=question_input,
            )

        with gr.Column(scale=3):
            route_output = gr.Markdown(
                value="### Evidence status\n等待提问。",
            )

            answer_output = gr.Markdown(
                value="### 检索来源\n等待检索。",
            )

            source_output = gr.Markdown(
                value="### Experimental local summary\n等待输入问题。",
            )

    ask_button.click(
        fn=answer_question,
        inputs=[question_input, top_k_input],
        outputs=[route_output, answer_output, source_output],
    )

    question_input.submit(
        fn=answer_question,
        inputs=[question_input, top_k_input],
        outputs=[route_output, answer_output, source_output],
    )

    clear_button.add(
        [
            question_input,
            route_output,
            answer_output,
            source_output,
        ]
    )


if __name__ == "__main__":
    demo.launch(
        inbrowser=True,
    )
