"""Local feature extraction. Import the neural backends only when needed."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np

E5 = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
CLIP = ("OFA-Sys/chinese-clip-vit-base-patch16", "36e679e65c2a2fead755ae21162091293ad37834")


def snapshot(model, files):
    from huggingface_hub import hf_hub_download
    for name in files:
        path = hf_hub_download(model[0], name, revision=model[1])
    return Path(path).parent


def device():
    import torch
    return os.getenv("MML_DEVICE") or ("cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu")


@lru_cache(maxsize=1)
def text_backend():
    from transformers import AutoTokenizer, AutoModel
    path = snapshot(E5, ["config.json", "tokenizer.json", "tokenizer_config.json",
                         "special_tokens_map.json", "sentencepiece.bpe.model", "model.safetensors"])
    return (AutoTokenizer.from_pretrained(path, local_files_only=True),
            AutoModel.from_pretrained(path, local_files_only=True).eval().to(device()))


def embed_text(texts, query=False):
    import torch
    tokenizer, model = text_backend()
    prefix = "query: " if query else "passage: "
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            inputs = tokenizer([prefix + t for t in texts[start:start + 16]],
                               padding=True, truncation=True, max_length=512,
                               return_tensors="pt").to(model.device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled).cpu().numpy())
    return np.vstack(vectors)


@lru_cache(maxsize=1)
def image_backend():
    import torch
    from transformers import (BertTokenizerFast, ChineseCLIPConfig, ChineseCLIPModel,
                              ChineseCLIPImageProcessor)
    path = snapshot(CLIP, ["config.json", "preprocessor_config.json", "vocab.txt", "pytorch_model.bin"])
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    processor = ChineseCLIPImageProcessor.from_pretrained(path, local_files_only=True)
    model = ChineseCLIPModel(ChineseCLIPConfig.from_pretrained(path, local_files_only=True))
    weights = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    # Older checkpoints persist generated position IDs.
    for key in list(weights):
        if key.endswith(".position_ids"):
            del weights[key]
    model.load_state_dict(weights)
    return tokenizer, processor, model.eval().to(device())


def embed_images(images=None, query=None):
    import torch
    tokenizer, processor, model = image_backend()
    with torch.inference_mode():
        if query is not None:
            batch = tokenizer([query], truncation=True, max_length=52, return_tensors="pt")
            features = model.get_text_features(**batch.to(model.device))
        else:
            batch = processor(images=images, return_tensors="pt")
            features = model.get_image_features(**batch.to(model.device))
        return torch.nn.functional.normalize(features).cpu().numpy()
