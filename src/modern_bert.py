from numpy import ndarray
from sentence_transformers import models, SentenceTransformer
from sentence_transformers.util import cos_sim
from datasets import load_dataset

MODEL_CACHE = "models/"


def encode(texts: list[str]) -> ndarray:
    model = SentenceTransformer(
        "Alibaba-NLP/gte-modernbert-base",
        cache_folder=MODEL_CACHE,
        local_files_only=True,
    )
    return model.encode(texts)


def _train():  # TODO
    train_dataset, dev_dataset = _load_datasets()

    print(train_dataset)
    print(dev_dataset)

    # Uses `Transformer` and `Pooling` modules under the hood
    # model = SentenceTransformer(
    #     "Alibaba-NLP/gte-modernbert-base",
    #     cache_folder=MODEL_CACHE,
    #     local_files_only=True,
    # )

    # loss = CoSENTLoss(model)


def _load_datasets():
    train_dataset = load_dataset("napsternxg/wands", split="train")
    dev_dataset = load_dataset("napsternxg/wands", split="dev")

    return train_dataset, dev_dataset


if __name__ == "__main__":
    _train()
    # embeddings = encode([
    #     "what is the capital of China?",
    #     "how to implement quick sort in python?",
    #     "Beijing",
    #     "sorting algorithms",
    # ])
    # similarities = cos_sim(embeddings[0], embeddings[1:])
    # print(similarities)
