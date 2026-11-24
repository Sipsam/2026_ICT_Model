"""Shared grouping and image similarity for V2 and historical datasets."""

import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from io import BytesIO
from typing import TYPE_CHECKING

from .model import Progress

if TYPE_CHECKING:
    from PIL import Image


class Components:
    """Track transitive evidence across the entire cohort."""

    def __init__(self, count: int) -> None:
        self.parent = list(range(count))
        self.size = [1] * count

    def root(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, left: int, right: int) -> None:
        left, right = self.root(left), self.root(right)
        if left != right:
            if self.size[left] < self.size[right]:
                left, right = right, left
            self.parent[right] = left
            self.size[left] += self.size[right]

    def groups(self, members: Iterable[int]) -> list[list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for member in members:
            groups[self.root(member)].append(member)
        return list(groups.values())


def image_signature(raw: bytes) -> tuple[int, bytes]:
    from PIL import Image

    with Image.open(BytesIO(raw)) as image:
        return decoded_signature(image)


def decoded_signature(image: "Image.Image") -> tuple[int, bytes]:
    from PIL import Image

    reduced = image.convert("RGB")
    thumb = reduced.resize((16, 16), Image.Resampling.LANCZOS).tobytes()
    pixels = reduced.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    signature = 0
    for y in range(8):
        for x in range(8):
            offset = 9 * y + x
            signature = (signature << 1) | (pixels[offset] > pixels[offset + 1])
    return signature, thumb


def image_pairs(
    items: Sequence[tuple[str, tuple[int, bytes]] | None],
    hamming: int, max_mae: float, progress: Progress | None = None,
) -> Iterator[tuple[int, int, dict]]:
    # With d + 1 disjoint blocks, any hashes within distance d share at least one block.
    block_count = hamming + 1
    blocks = [(64 * index // block_count, 64 * (index + 1) // block_count) for index in range(block_count)]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    if progress:
        progress(0, len(items))
    for index, item in enumerate(items):
        if item is None:
            if progress:
                progress(index + 1, len(items))
            continue
        sha, (hashes, thumb) = item
        possible: set[int] = set()
        for start, stop in blocks:
            bucket = buckets[start, (hashes >> start) & ((1 << (stop - start)) - 1)]
            possible.update(bucket)
            bucket.append(index)
        for other in sorted(possible):
            previous = items[other]
            assert previous is not None
            other_sha, (other_hash, other_thumb) = previous
            distance = (hashes ^ other_hash).bit_count()
            if distance > hamming or sha == other_sha:
                continue
            mae = sum(abs(a - b) for a, b in zip(thumb, other_thumb)) / len(thumb)
            if mae <= max_mae:
                yield other, index, {"hamming_distance": distance, "thumbnail_mae": round(mae, 6)}
        if progress:
            progress(index + 1, len(items))


def allocate_groups(
    sizes: list[int], profiles: list[Counter[int]], fractions: list[float], seed: int, *, priority_labels: int,
) -> list[int]:
    """Try seeded greedy assignments, ranking coverage ahead of the distribution objective."""
    total = sum(sizes)
    counts: Counter[int] = sum(profiles, Counter())
    support = Counter(label for profile in profiles for label in profile)
    targets = [fraction * total for fraction in fractions]
    active = len(fractions)
    rng = random.Random(seed)
    best = None
    chosen: list[int] = []

    def distribution_cost(delta: float, target: float) -> float:
        return delta * delta / max(1.0, target)

    for _ in range(8):
        order = list(range(len(sizes)))
        rng.shuffle(order)
        order.sort(key=lambda i: (min((support[label] for label in profiles[i]), default=total + 1), -sizes[i]))
        assigned_sizes = [0] * active
        assigned_labels: list[Counter[int]] = [Counter() for _ in fractions]
        assigned = [-1] * len(sizes)
        for position, group in enumerate(order):
            size, profile = sizes[group], profiles[group]

            def rank(split: int) -> tuple[float, float]:
                gain = sum(1 / support[label] for label in profile if not assigned_labels[split][label])
                before = assigned_sizes[split] - targets[split]
                delta = distribution_cost(before + size, targets[split]) - distribution_cost(before, targets[split])
                for label, amount in profile.items():
                    target = counts[label] * fractions[split]
                    before = assigned_labels[split][label] - target
                    delta += distribution_cost(before + amount, target) - distribution_cost(before, target)
                return -gain, delta

            empty_splits = [split for split in range(active) if assigned_sizes[split] == 0]
            eligible = empty_splits if len(order) - position <= len(empty_splits) else range(active)
            split = min(eligible, key=rank)
            assigned_sizes[split] += size
            assigned_labels[split].update(profile)
            assigned[group] = split
        missing = sum(not counter[label] for counter in assigned_labels for label in counts if label < priority_labels)
        empty = assigned_sizes.count(0)
        imbalance = sum(
            distribution_cost(size - target, target) for size, target in zip(assigned_sizes, targets, strict=True)
        ) + sum(
            distribution_cost(counter[label] - counts[label] * fractions[split], counts[label] * fractions[split])
            for split, counter in enumerate(assigned_labels) for label in counts
        )
        score = (empty, missing, imbalance)
        if best is None or score < best:
            best, chosen = score, assigned
    return chosen
