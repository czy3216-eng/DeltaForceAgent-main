"""
RAG 知识查询工具
"""

from langchain_core.tools import tool

from services import RAGService


def build_rag_knowledge_tool(rag_service: RAGService):
    @tool("rag_knowledge_search")
    async def rag_knowledge_search(query: str) -> str:
        """用于三角洲行动知识库的资料查询、知识问答、关系分析。"""
        try:
            result = await rag_service.query_async(question=query, explain_routing=False)
            return str(result.get("answer", "")).strip()
        except Exception as e:
            error_msg = str(e)
            if "502" in error_msg:
                return "查询失败: 知识库访问受限 (502 Gateway Issue)。当前 AI 接口响应繁忙，请稍后重新提问，或检查网络环境。"
            return f"查询失败: 知识库访问异常: {error_msg}"

    return rag_knowledge_search
