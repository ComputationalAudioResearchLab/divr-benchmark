"""
Generates the task sets shipped in divr_benchmark/tasks.

Usage: python scripts/generate_shipped_tasks.py <data_store_path> <output_path> [cross_test_db ...]

Ported from acm_transactions_2025/src/tasks_generator.py (removed in b9bcf5f),
which generated tasks/v1. Only the SVD metadata (svd/data.json) is needed for the
SVD tasks; the cross-database tests need the other databases.
"""

import asyncio
import sys
from pathlib import Path
from typing import Dict, List
from divr_diagnosis import diagnosis_maps

from divr_benchmark.task_generator.GeneratorV1 import GeneratorV1
from divr_benchmark.task_generator.generator import DatabaseFunc, Dataset
from divr_benchmark.task_generator.task import Task
from divr_benchmark.task_generator.databases import SVD

SUFFIXES = {
    "phrase": ["-phrase.wav"],
    "a_n": ["-a_n.wav"],
    "i_n": ["-i_n.wav"],
    "u_n": ["-u_n.wav"],
    "all": ["-phrase.wav", "-a_n.wav", "-i_n.wav", "-u_n.wav"],
}
CROSS_TEST_DATABASES = [
    "avfad",
    "meei",
    "torgo",
    "uaspeech",
    "uncommon_voice",
    "voiced",
]
MIN_TEST_SPEAKERS_PER_LABEL = 5


async def generate_shipped_tasks(
    source_path: Path, tasks_path: Path, cross_test_databases: List[str]
) -> None:
    generator = GeneratorV1()
    coros = []

    def add(filter_func, name: str, diagnosis_map, allow_incomplete: bool):
        task_path = Path(f"{tasks_path}/{name}")
        task_path.mkdir(parents=True, exist_ok=True)
        coros.append(
            generator.generate_task(
                source_path=source_path,
                filter_func=filter_func,
                task_path=task_path,
                diagnosis_map=diagnosis_map,
                allow_incomplete_classification=allow_incomplete,
            )
        )

    usvac = diagnosis_maps.USVAC_2025()
    for key, suffixes in SUFFIXES.items():
        add(svd_filter(suffixes, usvac.max_diag_level), key, usvac, False)

    other_maps = [
        diagnosis_maps.Compton_2022,
        diagnosis_maps.daSilvaMoura_2024,
        diagnosis_maps.Sztaho_2018,
        diagnosis_maps.Zaim_2023,
    ]
    for map_cls in other_maps:
        for key, suffixes in SUFFIXES.items():
            diagnosis_map = map_cls()
            add(
                svd_filter(suffixes, diagnosis_map.max_diag_level, True),
                f"{diagnosis_map.name}-{key}",
                diagnosis_map,
                True,
            )
        diagnosis_map = map_cls()
        add(
            svd_filter(SUFFIXES["phrase"], diagnosis_map.max_diag_level, False),
            f"{diagnosis_map.name}-phrase-with-unclassified",
            diagnosis_map,
            True,
        )

    for db in cross_test_databases:
        if db not in CROSS_TEST_DATABASES:
            raise ValueError(f"{db} not in {CROSS_TEST_DATABASES}")
        add(
            cross_test_filter(db, usvac.max_diag_level),
            f"cross_test_{db}",
            usvac,
            False,
        )

    await asyncio.gather(*coros)


def cross_test_filter(database_name: str, diag_level: int):
    async def filter_func(database_func: DatabaseFunc) -> Dataset:
        db = await database_func(name=database_name)
        return Dataset(train=[], val=[], test=db.all(level=diag_level))

    return filter_func


def svd_filter(
    allowed_suffixes: List[str], diag_level: int, remove_unclassified: bool = False
):
    async def filter_func(database_func: DatabaseFunc) -> Dataset:
        db = await database_func(name="svd", min_tasks=SVD.max_tasks)
        splits = [
            collate_by_speaker(db.all_train(level=diag_level)),
            collate_by_speaker(db.all_val(level=diag_level)),
            collate_by_speaker(db.all_test(level=diag_level)),
        ]
        test_counts = count_per_label(splits[2])
        allowed = {
            label
            for label, count in test_counts.items()
            if count >= MIN_TEST_SPEAKERS_PER_LABEL
        }
        splits = [[t for t in s if t.label.name in allowed] for s in splits]
        if remove_unclassified:
            splits = [
                [t for t in s if not t.label.incompletely_classified] for s in splits
            ]
        for tasks in splits:
            for task in tasks:
                task.audio_keys = [
                    k
                    for k in task.audio_keys
                    if any(k.endswith(suffix) for suffix in allowed_suffixes)
                ]
        return Dataset(train=splits[0], val=splits[1], test=splits[2])

    return filter_func


def collate_by_speaker(tasks: List[Task]) -> List[Task]:
    speakers: Dict[str, Task] = {}
    for task in tasks:
        if task.speaker_id not in speakers:
            speakers[task.speaker_id] = task
        else:
            speakers[task.speaker_id].audio_keys += task.audio_keys
    return list(speakers.values())


def count_per_label(tasks: List[Task]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for task in tasks:
        counts[task.label.name] = counts.get(task.label.name, 0) + 1
    return counts


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    asyncio.run(
        generate_shipped_tasks(
            source_path=Path(sys.argv[1]),
            tasks_path=Path(sys.argv[2]),
            cross_test_databases=sys.argv[3:],
        )
    )
