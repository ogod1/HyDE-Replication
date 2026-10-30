import torch
import numpy as np
import faiss
from transformers import AutoTokenizer, AutoModel
from typing import List

class HyDERetriever:
    """
    A standalone implementation of Hypothetical Document Embeddings (HyDE).
    Demonstrates zero-shot dense retrieval using Contriever and a generative LLM prompt.
    """
    def __init__(self, encoder_name: str = "facebook/contriever"):
        print(f"Loading dense encoder: {encoder_name}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_pretrained(encoder_name).to(self.device)
        self.encoder.eval()
        self.index = None
        self.corpus = []

    def mean_pooling(self, model_output, attention_mask):
        """Pools token embeddings into a single normalized document vector."""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        embeddings = sum_embeddings / sum_mask
        # L2 normalize
        return torch.nn.functional.normalize(embeddings, p=2, dim=1)

    @torch.no_grad()
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encodes a list of texts into dense vectors using Contriever."""
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        outputs = self.encoder(**inputs)
        embeddings = self.mean_pooling(outputs, inputs['attention_mask'])
        return embeddings.cpu().numpy()

    def build_index(self, corpus_documents: List[str]):
        """Indexes candidate documents into a FAISS vector database."""
        self.corpus = corpus_documents
        embeddings = self.encode(corpus_documents)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype('float32'))
        print(f"Indexed {len(corpus_documents)} documents (Dimension: {dimension}).")

    def generate_hypothetical_document(self, query: str) -> str:
        """
        Simulates hypothetical document generation.
        In practice, call LLM API (OpenAI) or local HuggingFace Instruct LLM (e.g., Llama-3-8B-Instruct).
        """
        # Example prompt template as defined in Appendix A.1 of the paper
        prompt = f"Please write a passage to answer the question.\nQuestion: {query}\nPassage:"
        
        # Mocking LLM output for verification script
        mock_generated_doc = (
            f"Wisdom tooth extraction is a common surgical procedure. "
            f"Recovery generally takes between 3 to 7 days, depending on the complexity of the extraction."
        )
        return mock_generated_doc

    def search(self, query: str, top_k: int = 2, use_hyde: bool = True):
        """Retrieves top_k documents using standard Query-Doc search or HyDE."""
        if use_hyde:
            hypothetical_doc = self.generate_hypothetical_document(query)
            print(f"\n[HyDE] Generated Hypothetical Document:\n  \"{hypothetical_doc}\"")
            search_vector = self.encode([hypothetical_doc])
        else:
            search_vector = self.encode([query])

        distances, indices = self.index.search(search_vector.astype('float32'), top_k)
        
        results = []
        for rank, idx in enumerate(indices[0]):
            results.append({
                "rank": rank + 1,
                "score": float(distances[0][rank]),
                "document": self.corpus[idx]
            })
        return results

if __name__ == "__main__":
    # Sample corpus
    documents = [
        "Wisdom teeth removal usually takes between 45 minutes to 2 hours. Full healing takes about one to two weeks.",
        "The COVID-19 pandemic significantly impacted global supply chains and disrupted primary education worldwide.",
        "Dental surgery recovery involves resting, applying ice packs, and eating soft foods for the first few days.",
        "Bluetooth is a short-range wireless technology standard used for exchanging data between fixed and mobile devices."
    ]

    # Initialize HyDE Retriever
    hyde = HyDERetriever(encoder_name="facebook/contriever")
    hyde.build_index(documents)

    test_query = "how long does it take to recover from wisdom tooth removal?"

    print("\n" + "="*50)
    print(f"Query: '{test_query}'")
    print("="*50)

    # 1. Standard Contriever Search
    print("\n--- Standard Contriever Search (Query -> Doc) ---")
    std_results = hyde.search(test_query, top_k=2, use_hyde=False)
    for res in std_results:
        print(f"Rank {res['rank']} [Score: {res['score']:.4f}]: {res['document']}")

    # 2. HyDE Search
    print("\n--- HyDE Search (Query -> Fake Doc -> Real Doc) ---")
    hyde_results = hyde.search(test_query, top_k=2, use_hyde=True)
    for res in hyde_results:
        print(f"Rank {res['rank']} [Score: {res['score']:.4f}]: {res['document']}")
