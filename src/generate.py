import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from utils import model_path, fingerprint, write_json


def build_prompt(query, dataset, method, target_words):
    if dataset not in ("scifact", "fiqa"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    label = "Claim" if dataset == "scifact" else "Question"
    if method == "hyde":
        if dataset == "scifact":
            instruction = "Write a scientific paper passage to support or refute the claim."
        else:
            instruction = "Write a financial article passage to answer the question."
        instruction += f" Use about {target_words} words. Return only the passage."
    elif method == "neutral":
        topic = ("a scientific paper passage describing a study designed to test the claim"
                 if dataset == "scifact" else "a financial article passage examining the question")
        instruction = (
            f"Write {topic}. Use connected prose and declarative sentences. "
            "Describe the objective and what would be measured to determine whether "
            "the relationship holds. Preserve the entities and relationship without "
            "assuming it holds. Do not include results, predictions, answers, or conclusions. "
            f"Use about {target_words} words. Return only the passage."
        )
    elif method == "expansion":
        instruction = (
            "Write a semicolon-separated list of search phrases for the information need. "
            "Include synonyms, related terminology, and alternative query phrasings. "
            "Do not answer the question, support or refute the claim, invent findings, "
            "or write declarative sentences. Preserve the entities and relationships "
            "being searched for. "
            f"Use about {target_words} words. Return only the search phrases."
        )
    else:
        raise ValueError(f"Unknown generation method: {method}")
    return f"{instruction}\n{label}: {query}"


class Generator:
    def __init__(self, settings):
        self.settings = settings
        source = model_path(settings)
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, revision=settings["revision"], local_files_only=settings["offline"])
        self.model = AutoModelForCausalLM.from_pretrained(
            source, revision=settings["revision"],
            local_files_only=settings["offline"],
            torch_dtype=getattr(torch, settings["dtype"]), attn_implementation="eager",
        ).to(settings["device"]).eval()

    def __call__(self, prompt, seed):
        set_seed(seed)
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.settings["device"])
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=True, temperature=self.settings["temperature"],
                top_p=self.settings["top_p"], top_k=0,
                max_new_tokens=self.settings["max_new_tokens"],
                pad_token_id=self.tokenizer.eos_token_id,
            )
        tokens = output[0, inputs["input_ids"].shape[1]:]
        generated = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        if not generated:
            raise ValueError("Generator returned empty text")
        eos = self.model.generation_config.eos_token_id
        if not isinstance(eos, list):
            eos = [eos]
        at_limit = len(tokens) == self.settings["max_new_tokens"]
        ended = int(tokens[-1]) in eos
        return {
            "text": generated,
            "generator_tokens": len(tokens),
            "hit_token_limit": at_limit and not ended,
        }


def generate_queries(queries, dataset, methods, settings, cache_dir, factory=Generator):
    cache_dir = Path(cache_dir)
    generator = None
    records = []
    cached = 0
    for method in methods:
        if method == "query":
            continue
        for qid, query in queries.items():
            prompt = build_prompt(query, dataset, method, settings["target_words"])
            for sample in range(settings["samples"]):
                seed = int(fingerprint([settings["seed"], qid, method, sample])[:8], 16)
                identity = {k: v for k, v in settings.items() if k != "offline"}
                identity.update(prompt=prompt, qid=qid, method=method, sample=sample,
                                sample_seed=seed)
                path = cache_dir / f"{fingerprint(identity)}.json"
                if path.exists():
                    record = json.loads(path.read_text())
                    if record["identity"] != identity or not record["text"].strip():
                        raise ValueError(f"Invalid generation cache: {path}")
                    cached += 1
                else:
                    if generator is None:
                        generator = factory(settings)
                    record = {"identity": identity, **generator(prompt, seed)}
                    write_json(path, record)
                    print(f"Generated {method}: {qid}, sample {sample + 1}", flush=True)
                records.append(record)
    return records
