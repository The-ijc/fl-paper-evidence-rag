import sys

from rag_agent import FLResearchAgent, route_question


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


if __name__ == "__main__":
    question = "FedProx 为什么能够缓解 Non-IID 数据下的 client drift？"

    print("问题：", question)
    print("路由：", route_question(question))
    print()

    agent = FLResearchAgent(load_generator=False)
    results = agent.retrieve(question, top_k=3)

    print("索引版本：", agent.index_version)
    print("索引文件：", agent.index_path)
    print()

    for rank, item in enumerate(results, start=1):
        print("=" * 90)
        print(f"Top {rank} | score = {item['score']:.4f}")
        print(f"来源：{item['source_file']}")
        print(f"页码：{item['page']}")
        print(f"Chunk ID：{item['chunk_id']}")
        print(f"Semantic Rank：{item.get('semantic_rank')}")
        print(f"Selection Reason：{item.get('selection_reason', 'semantic')}")
        print("\n文本片段：")
        print(item["text"][:900])
        print()
