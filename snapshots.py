"""Fetch the named immutable Hugging Face model snapshots into work/."""
import argparse
from pathlib import Path
from urllib.request import urlretrieve

CACHED = Path(__file__).resolve().parent / "work"
ENCODERS = {
    "mbert": ("google-bert/bert-base-multilingual-cased","3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
              "config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors"),
    "router": ("papluca/xlm-roberta-base-language-detection","9865598389ca9d95637462f743f683b51d75b87b",
               "config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors"),
    "EN": ("google-bert/bert-base-uncased","86b5e0934494bd15c9632b12f734a8a67f723594",
           "config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors"),
    "ES": ("bertin-project/bertin-roberta-base-spanish","72b7e584ff8552880b39045a8bb80d86dcc27672",
           "config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors"),
    "PT": ("neuralmind/bert-base-portuguese-cased","94d69c95f98f7d5b2a8700c420230ae10def0baa",
           "config.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.txt pytorch_model.bin"),
}


def download(name):
    model,revision,files = ENCODERS[name]
    folder = CACHED / name
    folder.mkdir(parents=True,exist_ok=True)
    for filename in files.split():
        target = folder / filename
        if not target.exists():
            temp = target.with_suffix(target.suffix + ".part")
            urlretrieve(f"https://huggingface.co/{model}/resolve/{revision}/{filename}",temp)
            temp.replace(target)
            print(f"{name}/{filename}",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", nargs="+", choices=tuple(ENCODERS))
    for model in cli.parse_args().models:
        download(model)
