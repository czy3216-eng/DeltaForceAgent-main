"""
生成集成模块
"""

import logging
import os
import time
from typing import List

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from .llm_utils import extract_text_content

logger = logging.getLogger(__name__)

class GenerationIntegrationModule:
    """生成集成模块 - 负责答案生成"""

    def __init__(self, model_name: str = "deepseek-v4-flash", temperature: float = 0.1, max_tokens: int = 2048):
        """
        初始化生成集成模块
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # 初始化 LangChain v1 ChatModel（底层走 OpenAI 协议，兼容 DeepSeek）
        api_key = os.getenv("DEEPSEEK_API_KEY", "xxxxxxxxxxxxxxxxxxx").strip()
        api_url = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1").strip()
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            api_key=api_key,
            base_url=api_url,
            timeout=60,
            max_retries=5,
        )

        # 向后兼容：其余模块通过 llm_client 注入
        self.client = self.llm

        logger.info(f"生成模块初始化完成，模型: {model_name}")

    def generate_adaptive_answer(self, question: str, documents: List[Document]) -> str:
        """
        智能统一答案生成
        自动适应不同类型的查询，无需预先分类
        """
        # 构建上下文
        context_parts = []
        
        for doc in documents:
            content = doc.page_content.strip()
            if content:
                # 添加检索层级信息和来源标签
                level = doc.metadata.get('retrieval_level', '')
                source = doc.metadata.get('data_source_label', '未知来源')
                
                header = f"[{source}"
                if level:
                    header += f" | {level.upper()}"
                header += "]"
                
                context_parts.append(f"{header}\n{content}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""
        你是三角洲行动知识助手，请基于以下检索到的相关信息回答用户问题。
        注意：检索信息可能来自多个源（向量库、知识图谱），请务必综合所有信息，不要遗漏任何来源提供的细节。

        检索到的相关信息：
        {context}

        用户问题：{question}

        回答要求：
        - 给出明确结论与关键依据
        - 综合所有来源的信息，不要只引用单一来源（如果多个来源都有数据）
        - 必须在回答的末尾或相关段落明确注明答案出处（如：[出处：知识图谱] 或 [出处：向量库]）
        - 如果某些信息仅在向量库或仅在图谱中出现，请如实说明
        - 如涉及列表，使用清晰条目
        - 如涉及关系/路径，说明关联关系

        回答：
        """
        
        try:
            response = self.llm.invoke(prompt)
            answer = extract_text_content(getattr(response, "content", response)).strip()
            
            # Log the final DeepSeek answer
            logger.info(f"DeepSeek 最终生成答案 (长度: {len(answer)}):\n{answer}")
            
            return answer
            
        except Exception as e:
            logger.error(f"LightRAG答案生成失败: {e}")
            return f"抱歉，生成回答时出现错误：{str(e)}"
    
    def generate_adaptive_answer_stream(self, question: str, documents: List[Document], max_retries: int = 3):
        """
        LightRAG风格的流式答案生成（带重试机制）
        """
        # 构建上下文
        context_parts = []
        
        for doc in documents:
            content = doc.page_content.strip()
            if content:
                level = doc.metadata.get('retrieval_level', '')
                source = doc.metadata.get('data_source_label', '未知来源')
                
                header = f"[{source}"
                if level:
                    header += f" | {level.upper()}"
                header += "]"
                
                context_parts.append(f"{header}\n{content}")
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""
        你是三角洲行动知识助手，请基于以下检索到的相关信息回答用户问题。
        注意：检索信息可能来自多个源（向量库、知识图谱），请务必综合所有信息，不要遗漏任何来源提供的细节。

        检索到的相关信息：
        {context}

        用户问题：{question}

        回答要求：
        - 给出明确结论与关键依据
        - 综合所有来源的信息，不要只引用单一来源（如果多个来源都有数据）
        - 必须在回答的末尾或相关段落明确注明答案出处（如：[出处：知识图谱] 或 [出处：向量库]）
        - 如果某些信息仅在向量库或仅在图谱中出现，请如实说明
        - 如涉及列表，使用清晰条目
        - 如涉及关系/路径，说明关联关系

        回答：
        """
        
        for attempt in range(max_retries):
            try:
                if attempt == 0:
                    print("开始流式生成回答...\n")
                else:
                    print(f"第{attempt + 1}次尝试流式生成...\n")
                
                full_response = ""
                runnable = self.llm.bind(
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                for chunk in runnable.stream(prompt):
                    content = extract_text_content(getattr(chunk, "content", chunk))
                    if not content:
                        continue
                    full_response += content
                    yield content  # 使用yield返回流式内容
                
                # Log the final DeepSeek stream answer
                logger.info(f"DeepSeek 流式生成完成 (总长度: {len(full_response)}):\n{full_response}")
                
                # 如果成功完成，退出重试循环
                return
                
            except Exception as e:
                logger.warning(f"流式生成第{attempt + 1}次尝试失败: {e}")
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2  # 递增等待时间
                    print(f"⚠️ 连接中断，{wait_time}秒后重试...")
                    time.sleep(wait_time)
                    continue
                else:
                    # 所有重试都失败，使用非流式作为后备
                    logger.error(f"流式生成完全失败，尝试非流式后备方案")
                    print("⚠️ 流式生成失败，切换到标准模式...")
                    
                    try:
                        fallback_response = self.generate_adaptive_answer(question, documents)
                        yield fallback_response
                        return
                    except Exception as fallback_error:
                        logger.error(f"后备生成也失败: {fallback_error}")
                        error_msg = f"抱歉，生成回答时出现网络错误，请稍后重试。错误信息：{str(e)}"
                        yield error_msg
                        return 
