import functools
import heapq
import itertools
import os
import pickle
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal, Protocol, Self

import regex as re
import tyro

from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# print(list(re.finditer(PAT, "some text that i'll pre-tokenize")))


def _pretokenize(text: str) -> Counter[str]:
    dic: Counter[str] = Counter()
    for match in re.finditer(PAT, text):
        dic[match.group(0)] += 1
    return dic


def preprocess_chunk(text: str, special_tokens: Sequence[str]) -> Counter[str]:
    texts = re.split("|".join(map(re.escape, special_tokens)), text) if special_tokens else [text]
    counter: Counter[str] = Counter()
    for small_chunk in texts:
        counter.update(_pretokenize(small_chunk))
    return counter


def preprocess_chunk_from_file(
    start: int, end: int, *, filename: str | os.PathLike[str], special_tokens: Sequence[str]
) -> Counter[str]:
    with open(filename, "rb") as f:
        _ = f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    return preprocess_chunk(chunk, special_tokens)


def preprocess_file(
    filename: str | os.PathLike[str],
    desired_num_chunks: int,
    special_tokens: Sequence[str],
    split_special_token: bytes | None = b"<|endoftext|>",
    num_processes: int = 12,
) -> Counter[tuple[bytes, ...]]:

    if split_special_token is None:
        with open(filename, "rb") as f:
            text = f.read().decode("utf-8", errors="ignore")
            counter_str = preprocess_chunk(text, special_tokens)
    else:
        counter_str: Counter[str] = Counter()
        with open(filename, "rb") as f:
            boundaries = find_chunk_boundaries(f, desired_num_chunks, split_special_token)
        preprocess_chunk_fn = functools.partial(
            preprocess_chunk_from_file, filename=filename, special_tokens=special_tokens
        )
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            for dic in executor.map(preprocess_chunk_fn, boundaries[:-1], boundaries[1:]):
                counter_str.update(dic)

    counter_bytes: Counter[tuple[bytes, ...]] = Counter(
        {tuple(map(lambda x: x.to_bytes(), string.encode("utf-8"))): num for string, num in counter_str.items()}
    )
    return counter_bytes


class SupportsGT(Protocol):
    def __gt__(self, other: Self, /) -> bool: ...


class _ReverseComparable[T: SupportsGT]:
    __slots__: tuple[Literal["arg"]] = ("arg",)

    def __init__(self, arg: T) -> None:
        self.arg: T = arg

    def __lt__(self, other: Self, /) -> bool:
        return self.arg > other.arg


def train_tokenizer(
    filename: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: Sequence[str] = ("<|endoftext|>",),
    split_special_token: bytes | None = b"<|endoftext|>",
    num_processes: int = 12,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    count_by_pretoken = preprocess_file(
        filename, 128, sorted(special_tokens, key=len, reverse=True), split_special_token, num_processes
    )
    pretokens = list(count_by_pretoken.keys())
    counts = list(count_by_pretoken.values())

    freq_by_pair: defaultdict[tuple[bytes, bytes], int] = defaultdict(int)
    pretoken_idxs_by_pair: defaultdict[tuple[bytes, bytes], set[int]] = defaultdict(set)
    for idx, pretoken in enumerate(pretokens):
        for a, b in itertools.pairwise(pretoken):
            pretoken_idxs_by_pair[(a, b)].add(idx)
            freq_by_pair[(a, b)] += counts[idx]

    maxfreq = 0
    pairs_by_freq: defaultdict[int, list[_ReverseComparable[tuple[bytes, bytes]]]] = defaultdict(list)
    for pair, freq in freq_by_pair.items():
        maxfreq = max(maxfreq, freq)
        pairs_by_freq[freq].append(_ReverseComparable(pair))

    for _freq, pairs in pairs_by_freq.items():
        heapq.heapify(pairs)

    vocab = {i: i.to_bytes() for i in range(256)} | {
        i + 256: token.encode("utf-8") for i, token in enumerate(special_tokens)
    }
    merges: list[tuple[bytes, bytes]] = []

    while (len(vocab) < vocab_size) and maxfreq:
        if not pairs_by_freq.get(maxfreq):
            maxfreq -= 1
            continue
        best_pair = heapq.heappop(pairs_by_freq[maxfreq]).arg
        actual_freq = freq_by_pair[best_pair]
        if actual_freq != maxfreq:
            # Lazy deletion from heap, the actual freq is lower because of the earlier merges
            # We already popped. Just push the actual frequency back into the heap
            heapq.heappush(pairs_by_freq[actual_freq], _ReverseComparable(best_pair))
            continue

        merged_token = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        vocab[len(vocab)] = merged_token
        updates: defaultdict[tuple[bytes, bytes], int] = defaultdict(int)

        for idx in pretoken_idxs_by_pair[best_pair]:
            pretoken = pretokens[idx]
            multiplier = counts[idx]
            new_pretoken: list[bytes] = []
            i = 0
            while i < len(pretoken):
                if i + 1 < len(pretoken) and pretoken[i] == best_pair[0] and pretoken[i + 1] == best_pair[1]:
                    if new_pretoken:
                        updates[(new_pretoken[-1], best_pair[0])] -= multiplier
                        updates[(new_pretoken[-1], merged_token)] += multiplier
                        pretoken_idxs_by_pair[(new_pretoken[-1], merged_token)].add(idx)
                    if (i + 2) < len(pretoken):
                        updates[(best_pair[1], pretoken[i + 2])] -= multiplier
                        updates[(merged_token, pretoken[i + 2])] += multiplier
                        pretoken_idxs_by_pair[(merged_token, pretoken[i + 2])].add(idx)
                    new_pretoken.append(merged_token)
                    i += 2
                else:
                    new_pretoken.append(pretoken[i])
                    i += 1
            pretokens[idx] = tuple(new_pretoken)

        # Updating pretoken_idxs_by_pair for old tokens is too complicated
        # I'll leave it to have some false positives for pairs that no longer there

        for update_key, update_freq in updates.items():
            if update_freq != 0:
                freq_by_pair[update_key] += update_freq
                if merged_token in update_key:
                    heapq.heappush(pairs_by_freq[update_freq], _ReverseComparable(update_key))
        _ = freq_by_pair.pop(best_pair)
        if len(vocab) % 250 == 0:
            print(f"Vocabulary size: {len(vocab)}")

    return vocab, merges


def main(
    input_path: Path,
    vocab_path: Path,
    merges_path: Path,
    vocab_size: int = 10_000,
    num_processes: int = 12,
) -> None:
    """Train a BPE tokenizer and save the resulting vocab and merges.

    Args:
        input_path: Path to the input text dataset.
        vocab_path: Output path for the serialized vocabulary.
        merges_path: Output path for the serialized merges list.
        vocab_size: Target vocabulary size.
        num_processes: Number of worker processes for pretokenization.
    """
    special_token = b"<|endoftext|>"
    vocab, merges = train_tokenizer(
        filename=input_path,
        vocab_size=vocab_size,
        special_tokens=(special_token.decode("utf-8"),),
        split_special_token=special_token,
        num_processes=num_processes,
    )

    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    merges_path.parent.mkdir(parents=True, exist_ok=True)

    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)


if __name__ == "__main__":
    tyro.cli(main)
