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


# Expand technical vocabulary, keeping the initial set for the ablation.
EXTRA_TERMS = {
    "生成器": "generator", "判别器": "discriminator", "对抗训练": "adversarial training",
    "潜空间": "latent space", "流匹配": "flow matching", "自编码器": "autoencoder",
    "掩码": "masked", "重建": "reconstruction", "像素": "pixel",
    "最大熵": "maximum entropy", "离策略": "off-policy", "同策略": "on-policy",
    "演员评论家": "actor-critic", "价值函数": "value function", "智能体": "agent",
    "微调": "fine-tuning", "少样本": "few-shot", "零样本": "zero-shot",
    "开放域": "open-domain", "问答": "question answering", "分割": "segmentation",
    "动作控制": "control", "连续动作": "continuous actions", "骨干网络": "backbone",
}
FULL_TERMS = dict(sorted((TERMS | EXTRA_TERMS).items(), key=lambda pair: -len(pair[0])))


def keywords(query, terms=FULL_TERMS):
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9+-]*", query.lower())
             if len(w) >= 2 and w not in "the a an what is of how on and to for in are does with".split()]
    for phrase, term in terms.items():
        if phrase in query:
            words.append(term)
            query = query.replace(phrase, " ")
    return list(dict.fromkeys(words))


def prepare_passage(text):
    """Compute query-independent signals only when a passage enters the index."""
    body = unicodedata.normalize("NFKC", text).lower()
    citations = len(re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", body))
    references = (citations >= 5 or body.count("arxiv:") >= 3
                  or body.count("in proceedings") >= 2
                  or len(re.findall(r"\[\d+\]\s+[A-Z]", text)) >= 4)
    numeric = sum(ch.isdigit() for ch in text) > len(text) * 0.23
    return body, 0.055 if references or numeric else 0.0


def prepare_query(query, terms=FULL_TERMS):
    words = keywords(query, terms)
    queries = [query]
    if words and re.search(r"[\u4e00-\u9fff]", query):
        queries.append(" ".join(words))
    q = embed_text(queries, query=True).mean(axis=0)
    patterns = [(word, re.compile(r"\b" + re.escape(word) + r"\b")) for word in words]
    return q / np.linalg.norm(q), patterns


def term_bonus(body, patterns):
    if not patterns:
        return 0.0
    # Most passages have no match. Avoid running a regex over all of them.
    matches = sum(min(3, len(regex.findall(body)))
                  for word, regex in patterns if word in body)
    return 0.065 * (matches / (3 * len(patterns)))


def snippet(text, query, width=340, *, terms=FULL_TERMS):
    text = unicodedata.normalize("NFKC", text).strip()
    terms = keywords(query, terms)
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
