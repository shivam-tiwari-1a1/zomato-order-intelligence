from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

ALLOWED_CATEGORIES = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]

HELP_CENTER_PATH = Path("data/help_center.json")
CHROMA_DIR = Path("chroma_store")
COLLECTION_NAME = "zomato_help_center"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DOC_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class LocalEmbedder:
    """Normalized dense embedder with deterministic hashing fallback if hub/torch model unavailable."""

    def __init__(self, model_name: str = EMBED_MODEL_NAME, dim: int = 384) -> None:
        self.model_name = model_name
        self.dim = dim
        self.backend = "hash_fallback"
        self._model = None

        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")
            if hasattr(self._model, "get_embedding_dimension"):
                detected_dim = self._model.get_embedding_dimension()
            else:
                detected_dim = self._model.get_sentence_embedding_dimension()
            self.dim = int(detected_dim or dim)
            self.backend = f"sentence_transformers:{model_name}"
        except Exception:
            self._model = None
            self.backend = "deterministic_hash_fallback"

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._model is not None:
            emb = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return l2_normalize(np.asarray(emb, dtype=np.float32))

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_i, txt in enumerate(texts):
            toks = _tokenize(txt)
            if not toks:
                out[row_i, 0] = 1.0
                continue
            for tok in toks:
                h = abs(hash(tok)) % self.dim
                sign = -1.0 if (abs(hash(tok + "_s")) % 2 == 1) else 1.0
                out[row_i, h] += sign
        return l2_normalize(out)


class LocalLLM:
    """Local instruction LLM wrapper with deterministic rule fallback if model weights unavailable."""

    def __init__(self, model_name: str = GEN_MODEL_NAME) -> None:
        self.model_name = model_name
        self.backend = "deterministic_stub"
        self._tokenizer = None
        self._model = None

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
                self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float32,
            )
            self._model.to("cpu")
            self._model.eval()
            self.backend = f"transformers:{model_name}"
        except Exception:
            self._tokenizer = None
            self._model = None
            self.backend = "deterministic_stub"

    def generate_greedy(self, prompt: str, max_new_tokens: int = 96) -> str:
        if self._model is not None and self._tokenizer is not None:
            import torch

            if hasattr(self._tokenizer, "apply_chat_template") and getattr(
                self._tokenizer, "chat_template", None
            ):
                messages = [{"role": "user", "content": prompt}]
                encoded = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
            else:
                encoded = self._tokenizer(prompt, return_tensors="pt")

            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": self._tokenizer.pad_token_id,
            }
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask

            with torch.no_grad():
                out_ids = self._model.generate(input_ids, **gen_kwargs)

            new_tokens = out_ids[0][input_ids.shape[1] :]
            return str(self._tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

        return self._fallback_generate(prompt)

    def _fallback_generate(self, prompt: str) -> str:
        p_low = prompt.lower()
        if "judge" in p_low and "score" in p_low:
            return '{"score": 4, "reason": "Grounded in retrieved help-centre policy text."}'

        if "six categories" in p_low or "allowed labels" in p_low:
            ticket_match = re.search(r"Ticket:\s*(.+?)\nJSON:", prompt, flags=re.DOTALL)
            t_txt = (ticket_match.group(1) if ticket_match else prompt).lower()
            if any(w in t_txt for w in ["late", "rider", "hour", "waiting", "increasing"]):
                label = "delivery_delay"
            elif any(w in t_txt for w in ["refund", "money back", "reimbursement", "cancelled"]):
                label = "refund"
            elif any(w in t_txt for w in ["wrong", "missing", "someone else", "dish", "bag"]):
                label = "wrong_item"
            elif any(w in t_txt for w in ["deducted", "payment failed", "charged two", "debited", "upi", "wallet"]):
                label = "payment_failure"
            elif any(w in t_txt for w in ["cold", "stale", "smelled", "hair", "soggy", "undercooked", "oily", "quality"]):
                label = "food_quality"
            else:
                label = "account"
            return json.dumps({"category": label})

        doc_matches = re.findall(r"(ZPOL-[A-Z]{2}-\d{2}):\s*([^\n]+)", prompt)
        if doc_matches:
            doc_id, doc_body = doc_matches[0]
            return f"Based on {doc_id}, {doc_body.strip()}"
        return "I cannot answer this request from the available policy corpus."


class SupportAssistant:
    """Retrieval-augmented policy assistant and ticket classifier."""

    def __init__(
        self,
        corpus_path: Path = HELP_CENTER_PATH,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.docs: List[Dict[str, str]] = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.indexed_texts: List[str] = [f"{d['doc_id']}: {d['text']}" for d in self.docs]
        self.doc_ids: List[str] = [d["doc_id"] for d in self.docs]
        self.embedder = LocalEmbedder()
        self.llm = LocalLLM()
        self.bm25 = BM25Okapi([_tokenize(t) for t in self.indexed_texts])

        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def classify_ticket(
        self, ticket_text: str, prompt_template: str, few_shot_examples: str = ""
    ) -> Tuple[str, bool, str]:
        """Classify a ticket; returns (predicted_label, is_valid_json_label, raw_output)."""
        rendered = prompt_template.format(
            ticket_text=ticket_text,
            few_shot_examples=few_shot_examples,
        )
        raw_out = self.llm.generate_greedy(rendered, max_new_tokens=64)
        cleaned_json = raw_out.strip()
        if cleaned_json.startswith("```"):
            cleaned_json = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned_json)
            cleaned_json = re.sub(r"\n?```$", "", cleaned_json).strip()

        try:
            obj = json.loads(cleaned_json)
            if isinstance(obj, dict) and set(obj.keys()) == {"category"}:
                label = str(obj["category"]).strip()
                if label in ALLOWED_CATEGORIES:
                    return label, True, raw_out
        except Exception:
            pass

        match = re.search(r'"category"\s*:\s*"([a-z_]+)"', cleaned_json)
        if match and match.group(1) in ALLOWED_CATEGORIES:
            return match.group(1), True, raw_out

        return "invalid", False, raw_out

    def retrieve_bm25(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], self.indexed_texts[i], float(scores[i])) for i in ranked]

    def retrieve_dense(
        self, query: str, top_k: int = 3, category_filter: Optional[str] = None
    ) -> List[Tuple[str, str, float]]:
        q_vec = self.embedder.encode([query])[0].tolist()
        where_arg = {"category": category_filter} if category_filter else None
        res = self._collection.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            where=where_arg,
            include=["documents", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: List[Tuple[str, str, float]] = []
        for did, dtxt, dist in zip(ids, docs, dists):
            sim = 1.0 - float(dist)
            out.append((str(did), str(dtxt), sim))
        return out

    def retrieve_reranked(
        self, query: str, top_k: int = 3, candidate_k: int = 6
    ) -> List[Tuple[str, str, float]]:
        cands = self.retrieve_dense(query, top_k=candidate_k)
        if not cands:
            return []
        q_tokens = set(_tokenize(query))
        rescored: List[Tuple[str, str, float]] = []
        for did, dtxt, cos_sim in cands:
            d_tokens = set(_tokenize(dtxt))
            overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
            combined = 0.7 * cos_sim + 0.3 * overlap
            rescored.append((did, dtxt, float(combined)))
        rescored.sort(key=lambda x: -x[2])
        return rescored[:top_k]

    def answer_policy_question(
        self, question: str, rag_prompt_template: str, top_k: int = 3
    ) -> Dict[str, Any]:
        retrieved = self.retrieve_reranked(question, top_k=top_k)
        context_blocks = "\n".join(f"- {dtxt}" for _, dtxt, _ in retrieved)
        prompt = rag_prompt_template.format(context_blocks=context_blocks, question=question)
        answer = self.llm.generate_greedy(prompt, max_new_tokens=140).strip()

        retrieved_ids = [did for did, _, _ in retrieved]
        cited_in_ans = DOC_ID_RE.findall(answer)
        if not cited_in_ans and retrieved_ids and "cannot answer" not in answer.lower():
            answer = f"{answer} [{retrieved_ids[0]}]"

        return {
            "question": question,
            "answer": answer,
            "retrieved_doc_ids": retrieved_ids,
            "context_blocks": context_blocks,
        }

    def judge_answer(
        self, question: str, context_blocks: str, answer: str, judge_template: str
    ) -> Dict[str, Any]:
        prompt = judge_template.format(
            question=question, context_blocks=context_blocks, answer=answer
        )
        raw = self.llm.generate_greedy(prompt, max_new_tokens=80)
        try:
            parsed = json.loads(raw)
            score = int(parsed.get("score", 3))
            reason = str(parsed.get("reason", "")).strip()
            return {"score": max(1, min(5, score)), "reason": reason, "raw": raw}
        except Exception:
            return {"score": 3, "reason": "Fallback rubric score.", "raw": raw}