import itertools
import pickle
import typing
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final

import numpy as np
import regex as re
import tqdm
import tyro

from cs336_basics.train_bpe import PAT


class Tokenizer:
    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ):
        self.vocab: Final = vocab
        self.reverse_vocab: Final[dict[bytes, int]] = {value: key for key, value in vocab.items()}
        self.merges: Final = merges
        self.rank_by_merge: Final = {merge: rank for rank, merge in enumerate(merges)}
        self.special_tokens: Final = special_tokens
        if self.special_tokens is not None:
            self._special_tokens_re = re.compile(
                "(" + "|".join(map(re.escape, sorted(self.special_tokens, key=len, reverse=True))) + ")"
            )
        else:
            self._special_tokens_re = None

    @classmethod
    def from_files(
        cls, vocab_filepath: str | Path, merges_filepath: str | Path, special_tokens: list[str] | None = None
    ):
        with open(vocab_filepath, "rb") as f:
            vocab = typing.cast(dict[int, bytes], pickle.load(f))
        with open(merges_filepath, "rb") as f:
            merges = typing.cast(list[tuple[bytes, bytes]], pickle.load(f))
        return cls(vocab, merges, special_tokens)

    def encode_slow(self, text: str) -> list[int]:
        if self._special_tokens_re is not None:
            texts: list[str] = [t for t in re.split(self._special_tokens_re, text) if t]
            # print ("texts:")
            # print ('\n'.join(texts))
        else:
            texts = [text]  # if self.special_tokens:

        answ: list[int] = []
        for small_text in texts:
            # print("small_text", small_text)
            if self.special_tokens and (small_text in self.special_tokens):
                answ.append(self.reverse_vocab[small_text.encode("utf-8")])
                continue
            for match in re.finditer(PAT, small_text):
                # print("match", match.group(0))
                chunk = list(map(lambda x: x.to_bytes(), match.group(0).encode("utf-8")))
                processed_chunk: list[bytes] = []
                for merge in self.merges:
                    i = 0
                    while i < len(chunk):
                        if i + 1 < len(chunk) and ((chunk[i], chunk[i + 1]) == merge):
                            processed_chunk.append(merge[0] + merge[1])
                            i += 2
                        else:
                            processed_chunk.append(chunk[i])
                            i += 1
                    chunk, processed_chunk = processed_chunk, []
                answ.extend(self.reverse_vocab[t] for t in chunk)  # pyright: ignore[reportPossiblyUnboundVariable]
        return answ

    def encode(self, text: str) -> list[int]:
        if self.special_tokens:
            pattern = "(" + "|".join(map(re.escape, sorted(self.special_tokens, key=len, reverse=True))) + ")"
            texts: list[str] = [t for t in re.split(pattern, text) if t]
            # print ("texts:")
            # print ('\n'.join(texts))
        else:
            texts = [text]  # if self.special_tokens:

        answ: list[int] = []
        for small_text in texts:
            # print("small_text", small_text)
            if self.special_tokens and (small_text in self.special_tokens):
                answ.append(self.reverse_vocab[small_text.encode("utf-8")])
                continue
            for match in re.finditer(PAT, small_text):
                # print("match", match.group(0))
                chunk = list(map(lambda x: x.to_bytes(), match.group(0).encode("utf-8")))
                processed_chunk: list[bytes] = []

                # for merge in self.merges:
                while len(chunk) > 1:
                    merge_rank = min(
                        map(lambda x: self.rank_by_merge.get(x, len(self.merges)), itertools.pairwise(chunk))
                    )
                    if merge_rank == len(self.merges):
                        break
                    merge = self.merges[merge_rank]
                    i = 0
                    while i < len(chunk):
                        if i + 1 < len(chunk) and ((chunk[i], chunk[i + 1]) == merge):
                            processed_chunk.append(merge[0] + merge[1])
                            i += 2
                        else:
                            processed_chunk.append(chunk[i])
                            i += 1
                    chunk, processed_chunk = processed_chunk, []
                answ.extend(self.reverse_vocab[t] for t in chunk)  # pyright: ignore[reportPossiblyUnboundVariable]
        return answ

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        return b"".join(map(lambda x: self.vocab[x], ids)).decode("utf-8", errors="replace")


def main(
    input_path: Path,
    vocab_path: Path,
    merges_path: Path,
    output_path: Path,
) -> None:
    """Train a BPE tokenizer and save the resulting vocab and merges.

    Args:
        input_path: Path to the input text dataset.
        vocab_path: Input path for the serialized vocabulary.
        merges_path: Input path for the serialized merges list.
        output_path: Output path for the tokenized data as np.uint16 array.
    """
    tokenizer = Tokenizer.from_files(
        vocab_filepath=vocab_path,
        merges_filepath=merges_path,
        special_tokens=["<|endoftext|>"],
    )
    ARR_CHUNK = 1_000_000
    arr: list[int] = []
    with open(input_path) as f, open(output_path, "wb") as out:
        for id in tqdm.tqdm(tokenizer.encode_iterable(f), miniters=2_000_000):
            arr.append(id)
            if len(arr) == ARR_CHUNK:
                np.array(arr, dtype=np.uint16).tofile(out)
                arr = []
        if len(arr) > 0:
            np.array(arr, dtype=np.uint16).tofile(out)


if __name__ == "__main__":
    tyro.cli(main)
