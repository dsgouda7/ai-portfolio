from pathlib import Path
from abc import abstractmethod

class CorpusLoader:
    def load_files(self, path:str) -> list[str]:
        corpus = []
        for file_path in Path(path).glob("*.txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                corpus.append(f.read())
        return corpus

    @abstractmethod
    def download_corpus(self)-> str:
        raise NotImplementedError("Corpus loaders must implement download_corpus().")

    def load_corpus(self)-> list[str]:
        return self.load_files(self.download_corpus())

