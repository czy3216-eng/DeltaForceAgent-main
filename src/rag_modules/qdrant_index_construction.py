"""
Qdrant 索引构建模块
"""

import logging
import time
import uuid
import os
from typing import List, Dict, Any, Optional
from tenacity import retry, stop_after_attempt, wait_exponential

from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_QDRANT_HOST = "localhost"
DEFAULT_QDRANT_PORT = 6333
DEFAULT_COLLECTION_NAME = "deltaforce_knowledge"
DEFAULT_VECTOR_DIMENSION = 512
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_INSERT_BATCH_SIZE = 100
DEFAULT_SEARCH_K = 5

class QdrantIndexConstructionModule:
    """Qdrant 索引构建模块 - 负责向量化和 Qdrant 索引构建"""

    def __init__(self, 
                 host: str = DEFAULT_QDRANT_HOST, 
                 port: int = DEFAULT_QDRANT_PORT, 
                 collection_name: str = DEFAULT_COLLECTION_NAME, 
                 dimension: int = DEFAULT_VECTOR_DIMENSION, 
                 model_name: str = DEFAULT_EMBEDDING_MODEL, 
                 device: str = "cpu"):
        """
        初始化 Qdrant 索引构建模块

        Args:
            host: Qdrant 服务器地址
            port: Qdrant 服务器端口
            collection_name: 集合名称
            dimension: 向量维度
            model_name: 嵌入模型名称
            device: 推理设备
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dimension = dimension
        self.model_name = model_name
        self.device = device
        
        self.client = None
        self.embeddings = None
        self.collection_created = False
        
        self._setup_client()
        self._setup_embeddings()

    def _setup_client(self):
        """初始化 Qdrant 客户端"""
        # 强制不对本地地址使用代理，防止 502 Bad Gateway
        if self.host in ["127.0.0.1", "localhost", "0.0.0.0"]:
            os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "") + f",{self.host}"

        try:
            self.client = QdrantClient(
                host=self.host, 
                port=self.port,
                check_compatibility=False,
                timeout=30 # 增加超时时间
            )
            logger.info(f"已连接到 Qdrant 服务器: {self.host}:{self.port} (已禁用兼容性检查)")
            
            # 测试连接
            self.client.get_collections()
            logger.info("Qdrant 连接成功")
            
        except Exception as e:
            logger.error(f"连接 Qdrant 失败: {e}")
            raise

    def _setup_embeddings(self):
        """初始化嵌入模型"""
        logger.info(f"正在初始化嵌入模型: {self.model_name} on {self.device}")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': self.device},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        logger.info("嵌入模型初始化完成")

    def create_collection(self, force_recreate: bool = False) -> bool:
        """
        创建 Qdrant 集合
        
        Args:
            force_recreate: 是否强制重新创建集合
        
        Returns:
            是否创建成功
        """
        try:
            # 检查集合是否存在
            exists = self.client.collection_exists(self.collection_name)
            if exists:
                if force_recreate:
                    logger.info(f"删除已存在的集合: {self.collection_name}")
                    self.client.delete_collection(self.collection_name)
                else:
                    logger.info(f"集合 {self.collection_name} 已存在")
                    self.collection_created = True
                    return True
            
            # 创建集合
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimension,
                    distance=models.Distance.COSINE
                )
            )
            
            logger.info(f"成功创建集合: {self.collection_name}")
            self.collection_created = True
            return True
            
        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            return False

    def build_vector_index(
        self,
        chunks: List[Document],
        force_recreate: bool = False,
        load_after_build: bool = True
    ) -> bool:
        """
        构建向量索引
        
        Args:
            chunks: 文档块列表
            force_recreate: 是否强制重新创建
            load_after_build: 构建后是否加载（Qdrant 默认加载）
            
        Returns:
            是否构建成功
        """
        logger.info(f"正在构建 Qdrant 向量索引，文档数量: {len(chunks)}...")
        
        if not chunks:
            raise ValueError("文档块列表不能为空")
        
        try:
            # 1. 创建集合
            if not self.create_collection(force_recreate=force_recreate):
                return False
            
            # 2. 准备数据
            logger.info("正在生成向量 embeddings...")
            texts = [chunk.page_content for chunk in chunks]
            vectors = self.embeddings.embed_documents(texts)
            
            # 3. 准备插入数据
            points = []
            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
                chunk_id_str = chunk.metadata.get("chunk_id", f"chunk_{i}")
                # 使用 uuid5 生成确定性 UUID
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id_str))
                
                payload = {
                    "text": chunk.page_content,
                    "node_id": chunk.metadata.get("node_id", ""),
                    "entity_name": chunk.metadata.get("entity_name", chunk.metadata.get("recipe_name", "")),
                    "node_type": chunk.metadata.get("node_type", ""),
                    "doc_type": chunk.metadata.get("doc_type", ""),
                    "chunk_id": chunk_id_str,
                    "parent_id": chunk.metadata.get("parent_id", "")
                }
                
                points.append(models.PointStruct(
                    id=point_id, 
                    vector=vector,
                    payload=payload
                ))
            
            # 4. 批量插入数据
            logger.info("正在插入向量数据...")
            batch_size = DEFAULT_INSERT_BATCH_SIZE
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch
                )
                logger.info(f"已插入 {min(i + batch_size, len(points))}/{len(points)} 条数据")

            logger.info(f"向量索引构建完成，包含 {len(chunks)} 个向量")
            return True
            
        except Exception as e:
            logger.error(f"构建向量索引失败: {e}")
            return False

    def add_documents(self, new_chunks: List[Document]) -> bool:
        """
        向现有索引添加新文档
        
        Args:
            new_chunks: 新的文档块列表
            
        Returns:
            是否添加成功
        """
        if not self.collection_created and not self.has_collection():
            raise ValueError("请先构建向量索引")
        
        logger.info(f"正在添加 {len(new_chunks)} 个新文档到索引...")
        
        try:
            # 生成向量
            texts = [chunk.page_content for chunk in new_chunks]
            vectors = self.embeddings.embed_documents(texts)
            
            # 准备插入数据
            points = []
            for i, (chunk, vector) in enumerate(zip(new_chunks, vectors)):
                chunk_id_str = chunk.metadata.get("chunk_id", f"new_chunk_{i}_{int(time.time())}")
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id_str))
                
                payload = {
                    "text": chunk.page_content,
                    "node_id": chunk.metadata.get("node_id", ""),
                    "entity_name": chunk.metadata.get("entity_name", chunk.metadata.get("recipe_name", "")),
                    "node_type": chunk.metadata.get("node_type", ""),
                    "doc_type": chunk.metadata.get("doc_type", ""),
                    "chunk_id": chunk_id_str,
                    "parent_id": chunk.metadata.get("parent_id", "")
                }
                
                points.append(models.PointStruct(
                    id=point_id, 
                    vector=vector,
                    payload=payload
                ))
            
            # 插入数据
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info("新文档添加完成")
            return True
            
        except Exception as e:
            logger.error(f"添加新文档失败: {e}")
            return False

    def similarity_search(
        self,
        query: str,
        k: int = DEFAULT_SEARCH_K,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        相似度搜索
        """
        print(f"DEBUG: 进入 Qdrant similarity_search, query='{query}', client={self.client is not None}")
        logger.info(f"Qdrant 开始相似度搜索: query='{query}', k={k}")
        if not self.collection_created:
            if self.has_collection():
                self.collection_created = True
            else:
                print("DEBUG: Qdrant 集合不存在，跳过搜索")
                logger.warning(f"Qdrant 集合 '{self.collection_name}' 不存在，无法进行搜索")
                return []
        
        try:
            # 生成查询向量
            print("DEBUG: 正在生成查询向量...")
            query_vector = self.embeddings.embed_query(query)
            print(f"DEBUG: 查询向量生成完成，维度={len(query_vector)}")
            
            # 构建过滤条件
            qdrant_filter = None
            if filters:
                must_conditions = []
                for key, value in filters.items():
                    if isinstance(value, list):
                        must_conditions.append(models.FieldCondition(
                            key=key,
                            match=models.MatchAny(any=value)
                        ))
                    else:
                        must_conditions.append(models.FieldCondition(
                            key=key,
                            match=models.MatchValue(value=value)
                        ))
                if must_conditions:
                    qdrant_filter = models.Filter(must=must_conditions)
            
            # 执行搜索 (兼容新版 API)
            try:
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    query_filter=qdrant_filter,
                    limit=k,
                    with_payload=True
                )
            except AttributeError:
                # 备选方案：尝试使用 query_points (针对某些特定版本)
                logger.info("QdrantClient.search 不可用，尝试使用 query_points")
                search_result = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    query_filter=qdrant_filter,
                    limit=k,
                    with_payload=True
                ).points
            
            # 处理结果
            formatted_results = []
            logger.info(f"Qdrant 检索完成，找到 {len(search_result)} 个结果")
            
            for i, hit in enumerate(search_result):
                payload = hit.payload or {}
                
                # 提取新闻类字段
                title = payload.get("title", "")
                category = payload.get("category", "")
                date = payload.get("date", "")
                summary = payload.get("summary", "")
                content = payload.get("content", "")
                detail_url = payload.get("detail_url", "")
                
                # 构建展示文本：如果 text 为空，则根据新闻字段合成
                text = payload.get("text", "").strip()
                if not text:
                    parts = []
                    if title: parts.append(f"标题: {title}")
                    if category: parts.append(f"分类: {category}")
                    if date: parts.append(f"日期: {date}")
                    if summary: parts.append(f"摘要: {summary}")
                    if content: parts.append(f"内容: {content}")
                    text = "\n".join(parts)
                
                # 确定实体名称优先级：新闻标题 > 实体名 > 摘要
                entity_name = title or payload.get("entity_name") or payload.get("recipe_name") or summary[:20] or "未知内容"
                
                result = {
                    "id": hit.id,
                    "score": hit.score,
                    "text": text,
                    "metadata": {
                        "node_id": payload.get("node_id"),
                        "entity_name": entity_name,
                        "recipe_name": entity_name,
                        "node_type": payload.get("node_type", "news" if title else ""),
                        "doc_type": payload.get("doc_type", "news" if title else ""),
                        "chunk_id": payload.get("chunk_id"),
                        "parent_id": payload.get("parent_id"),
                        # 新增新闻元数据
                        "title": title,
                        "category": category,
                        "date": date,
                        "detail_url": detail_url,
                        "source_table": payload.get("source_table"),
                        "source_collection": payload.get("source_collection")
                    }
                }
                formatted_results.append(result)
                
                # 输出单个结果日志
                text_preview = text[:100].replace('\n', ' ')
                logger.info(f"  [{i+1}] Score: {hit.score:.4f} | Title/Entity: {entity_name} | Text: {text_preview}...")
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"相似度搜索失败: {e}")
            return []

    def has_collection(self) -> bool:
        """检查集合是否存在"""
        try:
            return self.client.collection_exists(self.collection_name)
        except Exception as e:
            logger.error(f"检查集合存在性失败: {e}")
            return False

    def load_collection(self) -> bool:
        """Qdrant 集合默认在线，返回是否存在"""
        exists = self.has_collection()
        if exists:
            self.collection_created = True
        return exists

    def delete_collection(self) -> bool:
        """删除集合"""
        try:
            if self.has_collection():
                self.client.delete_collection(self.collection_name)
                logger.info(f"集合 {self.collection_name} 已删除")
                self.collection_created = False
            return True
        except Exception as e:
            logger.error(f"删除集合失败: {e}")
            return False

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "row_count": collection_info.points_count,
                "status": collection_info.status,
                "config": collection_info.config
            }
        except Exception as e:
            logger.error(f"获取集合统计信息失败: {e}")
            return {"error": str(e)}

    def close(self):
        """关闭连接"""
        pass
