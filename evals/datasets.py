"""Load fixed, disjoint GSM8K samples for search and final evaluation."""

from datasets import load_dataset
from pathlib import Path


_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"


def load_gsm8k_samples(validation_size: int = 40, test_size: int = 50, seed: int = 42):
    """Return reproducible validation and held-out test rows.

    GSM8K publishes train and test splits. We take validation examples from
    train and leave the published test split untouched during search.
    """
    dataset = load_dataset("openai/gsm8k", "main", cache_dir=str(_CACHE_DIR))
    train = dataset["train"]
    test = dataset["test"]
    if not 1 <= validation_size <= len(train):
        raise ValueError("validation_size must fit the GSM8K train split")
    if not 1 <= test_size <= len(test):
        raise ValueError("test_size must fit the GSM8K test split")
    validation_rows = train.shuffle(seed=seed).select(range(validation_size))
    test_rows = test.shuffle(seed=seed).select(range(test_size))
    return validation_rows, test_rows
