import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from utils import model_path


class MlxGenerator:
    def __init__(self, settings):
        self.model, self.tokenizer = load(model_path(settings), revision=settings["revision"])
        self.sampler = make_sampler(temp=settings["temperature"], top_p=settings["top_p"])
        self.max_tokens = settings["max_new_tokens"]

    def __call__(self, prompt, seed):
        mx.random.seed(seed)
        tokens = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
        pieces = []
        for response in stream_generate(self.model, self.tokenizer, prompt=tokens,
                                        sampler=self.sampler, max_tokens=self.max_tokens):
            pieces.append(response.text)
        text = "".join(pieces).strip()
        if not text:
            raise ValueError("Generator returned empty text")
        return {"text": text, "generator_tokens": response.generation_tokens,
                "hit_token_limit": response.finish_reason == "length"}
