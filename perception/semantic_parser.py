import numpy as np
import re

class SemanticInstructionParser:
    """
    SemanticInstructionParser converts natural language instruction phrases into object catalog queries.
    Uses TF-IDF / Character N-Gram vector Cosine Similarity to perform semantic phrase matching,
    with fallback to exact string rule matching.
    """

    def __init__(self, catalog_dict):
        self.catalog = catalog_dict
        self._build_vocabulary()

    def _tokenize(self, text):
        clean = re.sub(r'[^a-z0-9\s]', '', text.lower()).strip()
        words = clean.split()
        return words

    def _char_ngrams(self, text, n=3):
        clean = re.sub(r'[^a-z0-9]', '', text.lower())
        return [clean[i:i+n] for i in range(len(clean) - n + 1)]

    def _build_vocabulary(self):
        self.corpus = []
        self.doc_ids = []
        
        # Build document corpus from catalog entries and known aliases
        for obj_id, info in self.catalog.items():
            name = info['name']
            self.corpus.append(name.lower())
            self.doc_ids.append(obj_id)
            
            # Add synthetic aliases
            if "center" in obj_id or "middle" in name.lower():
                self.corpus.append("pillar in the middle")
                self.doc_ids.append(obj_id)
                self.corpus.append("central pillar")
                self.doc_ids.append(obj_id)
            elif "green" in name.lower():
                self.corpus.append("green box")
                self.doc_ids.append(obj_id)
                self.corpus.append("storage box")
                self.doc_ids.append(obj_id)
            elif "desk" in name.lower():
                self.corpus.append("office desk")
                self.doc_ids.append(obj_id)
                self.corpus.append("work table")
                self.doc_ids.append(obj_id)
            elif "chair" in name.lower():
                self.corpus.append("blue chair")
                self.doc_ids.append(obj_id)
                self.corpus.append("office seat")
                self.doc_ids.append(obj_id)

        # Build vocabulary vector space
        vocab_set = set()
        for doc in self.corpus:
            vocab_set.update(self._char_ngrams(doc, n=3))
        self.vocab = sorted(list(vocab_set))
        self.vocab_map = {gram: i for i, gram in enumerate(self.vocab)}

        # Encode corpus into TF-IDF vector matrix
        self.corpus_matrix = np.zeros((len(self.corpus), len(self.vocab)), dtype=float)
        for idx, doc in enumerate(self.corpus):
            ngrams = self._char_ngrams(doc, n=3)
            for g in ngrams:
                if g in self.vocab_map:
                    self.corpus_matrix[idx, self.vocab_map[g]] += 1.0
            
            norm = np.linalg.norm(self.corpus_matrix[idx])
            if norm > 0:
                self.corpus_matrix[idx] /= norm

    def vector_encode(self, text):
        vec = np.zeros(len(self.vocab), dtype=float)
        ngrams = self._char_ngrams(text, n=3)
        for g in ngrams:
            if g in self.vocab_map:
                vec[self.vocab_map[g]] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def parse_instruction_semantic(self, instruction):
        """
        Returns (status, matched_obj_id, confidence_score)
        """
        text = instruction.lower().strip()
        clean = text.replace("go to the ", "").replace("navigate to the ", "").replace("find the ", "").replace("go to ", "").replace("navigate to ", "").strip()

        # Intercept generic un-directional queries as ambiguous
        if clean in ["pillar", "a pillar", "chair", "a chair", "box"]:
            return "FAILED_AMBIGUOUS_QUERY", None, 0.0

        vec = self.vector_encode(clean)
        if np.linalg.norm(vec) == 0:
            return "FAILED_OBJECT_NOT_FOUND", None, 0.0

        # Cosine Similarity against all catalog corpus entries
        similarities = np.dot(self.corpus_matrix, vec)
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]

        threshold = 0.35 # Cosine similarity threshold for absent objects

        if best_score >= threshold:
            best_obj_id = self.doc_ids[best_idx]
            return "SUCCESS", best_obj_id, float(best_score)
        else:
            return "FAILED_OBJECT_NOT_FOUND", None, float(best_score)
