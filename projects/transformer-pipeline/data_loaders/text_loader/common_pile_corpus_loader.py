from data_loaders.text_loader.corpus_loader import CorpusLoader
from typing_extensions import override
from datasets import load_dataset
from pathlib import Path

class CommonPileCorpusLoader(CorpusLoader):
    def __init__(
        self,
        dataset_name: str = "common-pile/comma_v0.1_training_dataset",
        corpus_dir: str = "./data/commonscorpus",
        max_files: int = 20,
        min_char_length: int = 1000,
    ):
        self.dataset_name = dataset_name
        self.corpus_dir = corpus_dir
        self.max_files = max_files
        self.min_char_length = min_char_length

    @override
    def download_corpus(self) -> str:
        output_path = Path(self.corpus_dir)
        # a folder that already holds .txt files is used as it is, so your own files skip the download
        if any(output_path.glob("*.txt")):
            return self.corpus_dir
        if not self.dataset_name:
            raise FileNotFoundError(
                f"No .txt files in {self.corpus_dir}. Add some, or set dataset_name to download a corpus."
            )
        output_path.mkdir(parents=True, exist_ok=True)

        print("Downloading corpus...")

        dataset = load_dataset(self.dataset_name, split='train', streaming=True)

        downloaded_files = 0
        for idx, row in enumerate(dataset):
            text = row['text']
            if len(text) < self.min_char_length:
                continue

            file_path = output_path / f"{idx}.txt"
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)

            downloaded_files += 1
            if downloaded_files >= self.max_files:
                break

        if downloaded_files == 0:
            raise RuntimeError(
                f"No corpus documents met the minimum length of {self.min_char_length} characters."
            )

        return self.corpus_dir
