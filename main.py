import os
import math
import re
from collections import defaultdict, Counter

STOPWORDS = {
    "the", "is", "of", "and", "to", "in", "for", "on", "with",
    "a", "an", "by", "this", "that", "are", "as", "at", "be",
    "from", "or", "it", "was", "were", "has", "have", "had"
}


def stem(word):
    suffixes = ["ing", "edly", "edly", "ed", "ly", "es", "s", "ment"]
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[:-len(suffix)]
    return word


class InformationRetrievalSystem:
    def __init__(self, docs_path):
        self.docs_path = docs_path
        self.documents = {}
        self.doc_names = {}
        self.inverted_index = defaultdict(dict)
        self.biword_index = defaultdict(set)
        self.permuterm_index = defaultdict(set)
        self.doc_lengths = defaultdict(float)

        self._load_documents()
        self.N = len(self.documents)
        self._build_indexes()

    def _load_documents(self):
        doc_id = 1
        for filename in sorted(os.listdir(self.docs_path)):
            if filename.endswith(".txt"):
                with open(os.path.join(self.docs_path, filename), "r", encoding="utf-8") as f:
                    self.documents[doc_id] = f.read()
                    self.doc_names[doc_id] = filename
                doc_id += 1

    @staticmethod
    def tokenize(text):
        words = re.findall(r"[a-zA-Z]+", text.lower())
        tokens = []
        for word in words:
            if word not in STOPWORDS:
                tokens.append(stem(word))
        return tokens

    def _build_indexes(self):
        for doc_id, text in self.documents.items():
            tokens = self.tokenize(text)
            tf = Counter(tokens)

            for term, freq in tf.items():
                self.inverted_index[term][doc_id] = freq

            for i in range(len(tokens) - 1):
                biword = tokens[i] + " " + tokens[i + 1]
                self.biword_index[biword].add(doc_id)

        for term in self.inverted_index:
            term_dollar = term + "$"
            for i in range(len(term_dollar)):
                rotation = term_dollar[i:] + term_dollar[:i]
                self.permuterm_index[rotation].add(term)

        for doc_id in self.documents:
            length = 0
            for term, posting in self.inverted_index.items():
                if doc_id in posting:
                    tf = posting[doc_id]
                    df = len(posting)
                    idf = math.log((self.N + 1) / (df + 1)) + 1
                    length += (tf * idf) ** 2
            self.doc_lengths[doc_id] = math.sqrt(length)

    def ranked_retrieval(self, terms):
        scores = defaultdict(float)
        qtf = Counter(terms)

        for term, qfreq in qtf.items():
            if term not in self.inverted_index:
                continue

            df = len(self.inverted_index[term])
            idf = math.log((self.N + 1) / (df + 1)) + 1

            for doc_id, tf in self.inverted_index[term].items():
                scores[doc_id] += (qfreq * idf) * (tf * idf)

        for doc_id in scores:
            if self.doc_lengths[doc_id] != 0:
                scores[doc_id] /= self.doc_lengths[doc_id]

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def biword_query(self, phrase):
        return self.biword_index.get(phrase.lower(), set())

    def wildcard_query(self, wildcard):
        wildcard = wildcard.lower()
        rotated = wildcard + "$"

        while not rotated.endswith("*"):
            rotated = rotated[1:] + rotated[0]

        rotated = rotated.replace("*", "")
        matched_terms = set()

        for key in self.permuterm_index:
            if key.startswith(rotated):
                matched_terms.update(self.permuterm_index[key])

        return self.ranked_retrieval(matched_terms)


def run_console(IR):
    print("\n--- Information Retrieval System ---")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Query> ").strip()

        if query.lower() == "exit":
            break

        if query.startswith('"') and query.endswith('"'):
            phrase = query.strip('"')
            results = IR.biword_query(phrase)
            if results:
                for doc_id in results:
                    print(IR.doc_names[doc_id])
            else:
                print("No matching documents.")

        elif "*" in query:
            results = IR.wildcard_query(query)
            if results:
                for doc_id, score in results:
                    print(f"{IR.doc_names[doc_id]}  Score: {score:.4f}")
            else:
                print("No matching documents.")

        else:
            terms = IR.tokenize(query)
            results = IR.ranked_retrieval(terms)
            if results:
                for doc_id, score in results:
                    print(f"{IR.doc_names[doc_id]}  Score: {score:.4f}")
            else:
                print("No matching documents.")


if __name__ == "__main__":
    ir = InformationRetrievalSystem("docs")
    run_console(ir)
