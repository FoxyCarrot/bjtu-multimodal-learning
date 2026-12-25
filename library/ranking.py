"""Dense retrieval with bilingual technical terms and a first-page prior."""
import re
import unicodedata
import numpy as np

from .encoders import embed_text

# Extend the query vocabulary, never map a term to a particular paper or path.
TERMS = {
    "残差": "residual", "跳跃连接": "skip connection", "图像分类": "image classification",
    "目标检测": "object detection", "目标识别": "object recognition", "图像分割": "segmentation",
    "实时": "real-time", "架构": "architecture", "自注意力": "self-attention",
    "注意力": "attention", "编码器": "encoder", "解码器": "decoder",
    "机器翻译": "machine translation", "自然语言": "natural language",
    "语言模型": "language model", "语义检索": "semantic search", "检索增强": "retrieval-augmented",
    "句向量": "sentence embeddings", "强化学习": "reinforcement learning",
    "策略优化": "policy optimization", "游戏": "game", "检测": "detection", "奖励": "reward", "机器人": "robot",
    "扩散模型": "diffusion", "生成对抗": "generative adversarial",
    "视频生成": "video generation", "多模态": "multimodal", "对比学习": "contrastive",
    "视觉语言": "vision-language", "图像": "image", "文本": "text",
    "自监督": "self-supervised", "预训练": "pre-training", "大模型": "large language model",
}


def keywords(query):
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9+-]*", query.lower())
             if len(w) >= 2 and w not in "the a an what is of how on and to for in are does with".split()]
    for phrase, term in TERMS.items():
        if phrase in query:
            words.append(term)
            query = query.replace(phrase, " ")
    return list(dict.fromkeys(words))


def paper_scores(query, rows, vectors):
    words = keywords(query)
    queries = [query]
    if words and re.search(r"[\u4e00-\u9fff]", query):
        queries.append(" ".join(words))
    q = embed_text(queries, query=True).mean(axis=0)
    q /= np.linalg.norm(q)
    dense = vectors @ q
    boosts = []
    front = {}
    for i, (path, page, text, _) in enumerate(rows):
        body = unicodedata.normalize("NFKC", text).lower()
        coverage = sum(min(3, len(re.findall(r"\b" + re.escape(word) + r"\b", body))) for word in words) / (3 * max(1, len(words)))
        # A list of citations can contain many matching titles but little useful prose.
        citations = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", body))
        reference_list = (citations >= 5 or body.count("arxiv:") >= 3
                          or body.count("in proceedings") >= 2
                          or len(re.findall(r"\[\d+\]\s+[A-Z]", text)) >= 4)
        numeric = sum(ch.isdigit() for ch in text) > len(text) * 0.23
        penalty = 0.055 if reference_list or numeric else 0.
        boosts.append(0.065 * coverage - penalty)
        front.setdefault(path, i)
    local = dense + np.array(boosts)
    return 0.80 * local + 0.20 * local[[front[r[0]] for r in rows]]


def snippet(text, query, width=340):
    text = unicodedata.normalize("NFKC", text).strip()
    terms = keywords(query)
    match = re.search(r"\babstract\b\s*[:.—-]?|摘\s*要", text, flags=re.I)
    if match and match.start() < 650:
        text = text[match.end():].strip() or text
    sentences = list(re.finditer(r".+?(?:[.!?。！？](?:\s|$)|$)", text))
    def relevance(m):
        s = m.group().lower()
        return sum(w in s for w in terms) - (len(s) > 500) - (len(s) < 35)
    anchor = max(sentences, key=relevance)
    offset = anchor.start()
    if len(anchor.group()) > width:
        first = min((text.lower().find(t, offset) for t in terms
                     if t in anchor.group().lower()), default=offset)
        offset = max(offset, first - 80)
    return ("…" if offset else "") + text[offset:offset+width] + ("…" if offset+width < len(text) else "")
