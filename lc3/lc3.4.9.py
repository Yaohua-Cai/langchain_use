#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import jieba
import numpy as np
import re
import jieba.posseg as pseg
from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi
from langchain_community.embeddings import OllamaEmbeddings


class OptimizedHybridRetriever:
    def __init__(self, model_name: str = "deepseek-r1:1.5b"):
        self.embedding_model = OllamaEmbeddings(
            model=model_name,
            temperature=0.1,
            num_ctx=2048
        )
        self.documents = []
        self.doc_embeddings = None
        self.bm25 = None
        self.config = {
            "chunk_size": 384,  # 减小块大小提高精度
            "chunk_overlap": 64,
            "top_k": 7,  # 扩大候选集
            "final_top_k": 3,  # 最终返回数量
            "semantic_weight": 0.7,
            "context_boost": 1.2,  # 上下文相关片段增强
            "keyword_threshold": 0.4,
            "min_semantic_score": 0.35
        }
        jieba.initialize()
        self.query_history = []

    def load_documents(self, file_paths: List[str]):
        processed_docs = []
        for file_path in file_paths:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                text = self._clean_text(text)
                chunks = self._context_aware_chunking(text, os.path.basename(file_path))
                processed_docs.extend(chunks)
        self._build_optimized_index(processed_docs)

    def _clean_text(self, text: str) -> str:
        """清除特殊字符和冗余空格"""
        text = re.sub(r'\s+', ' ', text)  # 合并多个空格
        text = re.sub(r'[^\w\s\u4e00-\u9fff，。？！：；“”‘’、]', '', text)  # 保留中英文和常用标点
        return text.strip()

    def _context_aware_chunking(self, text: str, source: str) -> List[Dict]:
        """上下文感知分块策略"""
        # 按语义段落分割（段落间距大于2个换行）
        paragraphs = re.split(r'\n{2,}', text)

        chunks = []
        current_chunk = ""
        current_length = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_words = list(jieba.cut(para))
            para_word_count = len(para_words)

            # 如果段落长度合适
            if current_length + para_word_count <= self.config["chunk_size"]:
                current_chunk += para + "\n\n"
                current_length += para_word_count
            else:
                # 处理超长段落
                if para_word_count > self.config["chunk_size"]:
                    # 按句子分割长段落
                    sentences = []
                    buffer = ""
                    for char in para:
                        buffer += char
                        if char in {'。', '！', '？', ';', ';', '\n'}:
                            sentences.append(buffer.strip())
                            buffer = ""
                    if buffer: sentences.append(buffer.strip())

                    # 合并句子形成块
                    sent_buffer = ""
                    sent_count = 0
                    for sent in sentences:
                        sent_words = list(jieba.cut(sent))
                        sent_word_count = len(sent_words)

                        if current_length + sent_word_count <= self.config["chunk_size"]:
                            sent_buffer += sent + " "
                            current_length += sent_word_count
                        else:
                            if sent_buffer:
                                chunks.append({
                                    "text": sent_buffer.strip(),
                                    "metadata": {"source": source, "type": "paragraph"}
                                })
                            sent_buffer = sent + " "
                            current_length = sent_word_count

                    if sent_buffer:
                        chunks.append({
                            "text": sent_buffer.strip(),
                            "metadata": {"source": source, "type": "sentence_group"}
                        })
                        current_chunk = ""
                        current_length = 0
                else:
                    # 提交当前块并从新段落开始
                    if current_chunk:
                        chunks.append({
                            "text": current_chunk.strip(),
                            "metadata": {"source": source, "type": "paragraph_group"}
                        })
                    current_chunk = para + "\n\n"
                    current_length = para_word_count

        if current_chunk:
            chunks.append({
                "text": current_chunk.strip(),
                "metadata": {"source": source, "type": "paragraph_group"}
            })

        return chunks

    def _build_optimized_index(self, documents: List[Dict]):
        self.documents = documents
        corpus = [doc["text"] for doc in documents]

        # 增强BM25（带停用词过滤和词性筛选）
        tokenized_corpus = []
        for doc in corpus:
            words = []
            for word, flag in jieba.posseg.cut(doc):
                # 保留名词、动词、形容词和长度>1的词
                if len(word) > 1 and flag[0] in ('n', 'v', 'a'):
                    words.append(word)
            tokenized_corpus.append(words)

        self.bm25 = BM25Okapi(tokenized_corpus)

        # 生成嵌入向量（带错误处理）
        self.doc_embeddings = []
        for i, text in enumerate(corpus):
            try:
                emb = self.embedding_model.embed_query(text)
                self.doc_embeddings.append(emb)
            except:
                # 生成占位向量防止索引错位
                self.doc_embeddings.append(np.zeros(4096))
                print(f"警告: 文档 {i} 嵌入生成失败，使用零向量")

        self.doc_embeddings = np.array(self.doc_embeddings)

    def _expand_query(self, query: str) -> Tuple[str, List[str]]:
        """查询扩展策略"""
        # 保留原始查询
        original_query = query

        # 添加历史查询上下文
        if self.query_history:
            context = " ".join(self.query_history[-3:])
            contextual_query = f"{context} {query}"
        else:
            contextual_query = query

        # 提取关键词扩展
        keywords = [word for word, flag in jieba.posseg.cut(query)
                    if len(word) > 1 and flag[0] in ('n', 'v')]

        expanded_query = f"{contextual_query} {' '.join(keywords)}"
        return expanded_query, keywords

    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        top_k = top_k or self.config["top_k"]
        final_top_k = self.config["final_top_k"]

        # 保存查询历史（最多保留10条）
        self.query_history.append(query)
        if len(self.query_history) > 10:
            self.query_history.pop(0)

        # 查询扩展
        expanded_query, keywords = self._expand_query(query)

        # 双路检索
        tokenized_query = [word for word, _ in jieba.posseg.cut(expanded_query)
                           if len(word) > 1]
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_indices = np.argsort(bm25_scores)[-top_k * 3:][::-1]

        query_embedding = self.embedding_model.embed_query(expanded_query)
        semantic_scores = np.dot(self.doc_embeddings, query_embedding)
        semantic_indices = np.argsort(semantic_scores)[-top_k * 5:][::-1]

        # 关键词命中检测
        keyword_hits = {}
        for idx in range(len(self.documents)):
            text = self.documents[idx]["text"].lower()
            hits = sum(1 for kw in keywords if kw in text)
            keyword_hits[idx] = hits

        # 上下文相关性增强
        context_boost = {}
        for idx in set(bm25_indices) | set(semantic_indices):
            doc_text = self.documents[idx]["text"]

            # 检查是否包含完整查询
            if query in doc_text:
                context_boost[idx] = self.config["context_boost"]
            # 检查是否包含大部分关键词
            elif keyword_hits[idx] >= len(keywords) * 0.7:
                context_boost[idx] = 1.1
            else:
                context_boost[idx] = 1.0

        # 归一化评分
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
        max_semantic = max(semantic_scores) if max(semantic_scores) > 0 else 1
        norm_bm25 = bm25_scores / max_bm25
        norm_semantic = semantic_scores / max_semantic

        # 融合评分（带上下文增强）
        combined_scores = {}
        for idx in set(bm25_indices) | set(semantic_indices):
            # 基础融合
            base_score = (
                    norm_semantic[idx] * self.config["semantic_weight"] +
                    norm_bm25[idx] * (1 - self.config["semantic_weight"])
            )

            # 应用上下文增强
            combined_scores[idx] = base_score * context_boost[idx]

            # 关键词命中奖励
            if keyword_hits[idx] > 0:
                combined_scores[idx] *= (1 + 0.1 * keyword_hits[idx])

            # 语义得分不足惩罚
            if semantic_scores[idx] < self.config["min_semantic_score"]:
                combined_scores[idx] *= 0.7

        # 严格筛选候选结果
        candidate_indices = [
            idx for idx in combined_scores
            if (combined_scores[idx] > self.config["keyword_threshold"] or
                semantic_scores[idx] > self.config["min_semantic_score"])
        ]

        # 按综合得分排序
        sorted_indices = sorted(
            candidate_indices,
            key=lambda x: combined_scores[x],
            reverse=True
        )[:top_k]

        # 二次重排序 - 基于关键词密度
        reranked_indices = self._rerank_by_keyword_density(
            sorted_indices, keywords, combined_scores
        )[:final_top_k]

        return self._format_optimized_results(reranked_indices, semantic_scores, bm25_scores, combined_scores)

    def _rerank_by_keyword_density(self, indices, keywords, combined_scores):
        """基于关键词密度进行结果重排序"""
        if not keywords:
            return indices

        reranked = []
        for idx in indices:
            text = self.documents[idx]["text"].lower()
            total_chars = len(text)
            keyword_chars = sum(len(kw) for kw in keywords if kw in text)

            # 计算关键词密度（关键词占文本长度比例）
            density = keyword_chars / total_chars if total_chars > 0 else 0

            # 创建包含密度得分的排序元组
            reranked.append((
                idx,
                combined_scores[idx] * (1 + density)  # 密度越高分数越高
            ))

        # 按新得分排序
        reranked.sort(key=lambda x: x[1], reverse=True)
        return [item[0] for item in reranked]

    def _format_optimized_results(self, indices, semantic_scores, bm25_scores, combined_scores):
        results = []
        for idx in indices:
            doc = self.documents[idx]
            results.append({
                "text": doc["text"],
                "source": doc["metadata"]["source"],
                "chunk_type": doc["metadata"].get("type", "text"),
                "scores": {
                    "semantic": float(semantic_scores[idx]),
                    "bm25": float(bm25_scores[idx]),
                    "combined": float(combined_scores[idx])
                }
            })
        return results


if __name__ == "__main__":
    retriever = OptimizedHybridRetriever()

    # 加载文档
    retriever.load_documents([
        "data/31.txt",
        "data/32.txt"
    ])

    print("文档加载完成，开始检索...")

    # 示例查询
    test_queries = [
        "工作时间是？",
        "可以迟到吗？",
        "穿仓是指什么？"
    ]

    for query in test_queries:
        print(f"\n{' 查询测试 ':-^60}")
        print(f"查询: {query}")
        results = retriever.retrieve(query)

        if not results:
            print("未找到相关结果")
            continue

        print(f"找到 {len(results)} 条最相关结果:")
        for i, res in enumerate(results, 1):
            print(f"\n#{i} [{res['source']}] ({res['chunk_type']})")
            print(f"综合得分: {res['scores']['combined']:.4f}")
            print(f"语义得分: {res['scores']['semantic']:.4f} | 关键词得分: {res['scores']['bm25']:.4f}")
            print("-" * 60)
            print(res["text"][:350] + ("..." if len(res["text"]) > 350 else ""))
            print("-" * 60)

    # 交互式查询
    print("\n进入交互模式...")
    while True:
        query = input("\n请输入查询问题(q退出): ")
        if query.lower() == 'q':
            break

        results = retriever.retrieve(query)
        if not results:
            print("未找到相关文档")
            continue

        print(f"\n找到 {len(results)} 条最相关结果:")
        for i, res in enumerate(results, 1):
            print(f"\n#{i} [{res['source']}] ({res['chunk_type']})")
            print(f"综合得分: {res['scores']['combined']:.4f}")
            print("-" * 60)
            print(res["text"])
            print("-" * 60)
