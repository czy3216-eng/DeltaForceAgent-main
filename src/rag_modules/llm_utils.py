"""
LLM 调用工具（纯 LangChain v1 Runnable）
"""

import logging

logger = logging.getLogger(__name__)


def extract_text_content(content: Any) -> str:
    """将 LLM 返回内容统一提取为纯文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "".join(parts).strip()
    return str(content)


def invoke_llm_text(
    llm_client: Any,
    prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> str:
    """
    统一调用 LLM 并返回文本。
    仅支持 LangChain v1（bind + invoke）。
    """
    if hasattr(llm_client, "bind") and hasattr(llm_client, "invoke"):
        print(f"DEBUG: 调用 LLM ({getattr(llm_client, 'model_name', 'unknown')})... ")
        try:
            runnable = llm_client.bind(temperature=temperature, max_tokens=max_tokens)
            response = runnable.invoke(prompt)
            text = extract_text_content(getattr(response, "content", response)).strip()
            
            # Log DeepSeek output for analysis calls
            print(f"DEBUG: LLM 响应回包, 长度={len(text)}")
            logger.info(f"DeepSeek 响应内容 (长度: {len(text)}):\n{text}")
            
            return text
        except Exception as e:
            print(f"DEBUG: LLM 调用异常: {e}")
            from langchain_core.exceptions import OutputParserException
            # 捕获 502 等 HTTP 错误并抛出，以便上层处理
            error_msg = str(e)
            if "502" in error_msg:
                raise RuntimeError(f"LLM 服务暂时不可用 (502 Bad Gateway): {error_msg}")
            raise e
    raise TypeError("纯 LangChain 模式下 llm_client 必须支持 bind/invoke")
