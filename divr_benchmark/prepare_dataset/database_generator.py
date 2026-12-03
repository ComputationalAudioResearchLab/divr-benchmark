from __future__ import annotations
import random
from typing import Dict, List, Tuple
from divr_diagnosis import Diagnosis

from .processed import ProcessedSession, ProcessedDataset
from .database_plan import BucketCollection, Cup


class DatabaseGenerator:
    """
    This class takes a best effort approach to put a proportional amount
    of diagnosis, age and gender in the three different datasets i.e. train, val and test.
    While also making sure that any given pathology appears in each train, test and val sets
    at least once.

    First priority goes to diagnosis, then gender and then age.
    Age is considered in buckets of 10 i.e. 0-10, 11-20, 21-30, ...

    As we don't have a lot of diagnosis at every level of diagnosis, if a diagnosis can not
    be distributed equitably at a given level it would be resolved later at a parent level
    along with other unresolved diagnosis.

    Since a diagnosis can have multiple parents, the parent that it gets grouped with for
    distribution is decided with majority vote across the parent weight. In case of a tie
    classes are chosen in the order of pathological, normal and then unclassified.

    Since a session can have multiple diagnosis, and we don't have a diagnostic confidence
    metric as of now, the diagnosis that best balances out the dataset is chosen. This is
    achieved by chosing the diagnosis with most occurences in the input sessions so that
    it can appear in all train, test and val sets.

    We only consider balance of the dataset in terms of sessions and not in terms of files,
    this can result in slight imbalances in data if more sessions are recorded for a given
    pathology.

    Splits are speaker-disjoint: all sessions of a speaker end up in the same split
    (see __make_speaker_disjoint).
    """

    def __init__(
        self,
        train_split: float,
        test_split: float,
        random_seed: float,
    ) -> None:
        self.train_split = train_split
        self.test_split = test_split
        self.val_split = 1 - train_split - test_split
        self.random_seed = random_seed

    def generate(
        self,
        db_name: str,
        sessions: List[ProcessedSession],
    ) -> ProcessedDataset:
        random.Random(self.random_seed).shuffle(sessions)

        all_levels = []
        for session in sessions:
            for diag in session.diagnosis:
                all_levels.append(diag.level)
        max_level = max(all_levels)
        sorted_diag_counts = self.__sort_at_level(sessions, max_level)
        total_count = sum([v["count"] for v in sorted_diag_counts.values()])
        total_train_len = int(self.train_split * total_count)
        total_val_len = int(self.val_split * total_count)
        total_test_len = total_count - total_train_len - total_val_len
        level_diag_counts = self.__to_specific_level(
            sorted_diag_counts=sorted_diag_counts,
            level=0,
        )
        bucket_values = [
            (v["diag"].name, v["count"]) for v in level_diag_counts.values()
        ]
        weighted_buckets = BucketCollection().setup(
            total_train_len=total_train_len,
            total_test_len=total_test_len,
            total_val_len=total_val_len,
            train_split=self.train_split,
            test_split=self.test_split,
            val_split=self.val_split,
            values=bucket_values,
        )
        for level in range(1, max_level + 1):
            level_diag_counts = self.__to_specific_level(
                sorted_diag_counts=sorted_diag_counts,
                level=level,
            )
            new_buckets = BucketCollection()
            for key, bucket in weighted_buckets.items():
                filtered_counts = filter(
                    lambda x: x["diag"].satisfies(key), level_diag_counts.values()
                )
                bucket_values = [(v["diag"].name, v["count"]) for v in filtered_counts]
                new_bucket = BucketCollection().setup(
                    total_train_len=bucket.train.occupancy,
                    total_test_len=bucket.test.occupancy,
                    total_val_len=bucket.val.occupancy,
                    train_split=self.train_split,
                    test_split=self.test_split,
                    val_split=self.val_split,
                    values=bucket_values,
                )
                new_buckets.update(new_bucket)
            weighted_buckets = new_buckets

        while len(sorted_diag_counts) > 0:
            for diag_name, diag in sorted_diag_counts.items():
                selected_sessions = self.__select_gender_and_age(diag["sessions"])
                bucket = weighted_buckets[diag_name]
                sessions_added = bucket.allocate_sessions(selected_sessions[:3])
                for session_id in sessions_added:
                    del diag["sessions"][session_id]
                    diag["count"] -= 1
            for diag_name, max_diag in list(sorted_diag_counts.items()):
                if max_diag["count"] == 0:
                    del sorted_diag_counts[diag_name]

        self.__make_speaker_disjoint(weighted_buckets)
        return weighted_buckets.to_dataset(db_name)

    def __make_speaker_disjoint(self, buckets: BucketCollection) -> None:
        """
        Sessions are allocated independently, so sessions of one speaker can land in
        different splits. Each such speaker is moved to the split that holds most of
        their sessions (ties: train, test, val). A moved session is swapped with a
        single-session speaker from the same bucket and target split, preferring one
        of the same gender and age bracket, so split sizes are kept. If no such
        speaker exists the session is moved without a swap.
        """
        splits = ["train", "test", "val"]
        cups: Dict[Tuple[str, str], Cup] = {
            (key, split): getattr(bucket, split)
            for key, bucket in buckets.items()
            for split in splits
        }

        def speaker_locations() -> Dict[str, List[Tuple[str, str]]]:
            locations: Dict[str, List[Tuple[str, str]]] = {}
            for (key, split), cup in cups.items():
                for session in cup.sessions:
                    locations.setdefault(session.speaker_id, []).append((key, split))
            return locations

        locations = speaker_locations()
        for speaker_id in list(locations):
            speaker_splits = [split for _, split in locations[speaker_id]]
            if len(set(speaker_splits)) < 2:
                continue
            target = max(splits, key=speaker_splits.count)
            for key, split in list(dict.fromkeys(locations[speaker_id])):
                if split == target:
                    continue
                source_cup = cups[(key, split)]
                target_cup = cups[(key, target)]
                for session in [
                    s for s in source_cup.sessions if s.speaker_id == speaker_id
                ]:
                    partner = self.__swap_partner(session, target_cup, locations)
                    source_cup.sessions.remove(session)
                    target_cup.sessions.append(session)
                    if partner is None:
                        source_cup.occupancy -= 1
                        target_cup.occupancy += 1
                    else:
                        target_cup.sessions.remove(partner)
                        source_cup.sessions.append(partner)
                        locations[partner.speaker_id] = [(key, split)]
            locations[speaker_id] = [(key, target) for key, _ in locations[speaker_id]]

    def __swap_partner(
        self,
        session: ProcessedSession,
        cup: Cup,
        locations: Dict[str, List[Tuple[str, str]]],
    ) -> ProcessedSession | None:
        candidates = [
            s
            for s in cup.sessions
            if s.speaker_id != session.speaker_id and len(locations[s.speaker_id]) == 1
        ]
        for candidate in candidates:
            if candidate.gender == session.gender and self.__age_to_bracket(
                candidate.age
            ) == self.__age_to_bracket(session.age):
                return candidate
        return candidates[0] if candidates else None

    def __to_specific_level(self, sorted_diag_counts: Dict, level: int):
        counts: Dict = {}
        for val in sorted_diag_counts.values():
            count = val["count"]
            diag = val["diag"].at_level(level)
            if diag.name not in counts:
                counts[diag.name] = {
                    "count": count,
                    "diag": diag,
                }
            else:
                counts[diag.name]["count"] += count
        sorted_counts = dict(
            sorted(
                counts.items(),
                key=lambda x: x[1]["count"],
                reverse=True,
            )
        )
        return sorted_counts

    def __sort_at_level(self, sessions: List[ProcessedSession], level: int):
        working_sessions = sessions.copy()
        counts = {}
        while len(working_sessions) > 0:
            best_diag = self.__most_popular_diag(working_sessions, level)
            if best_diag.name not in counts:
                counts[best_diag.name] = {"diag": best_diag, "count": 0, "sessions": {}}
            for session in working_sessions:
                if best_diag.name in session.diagnosis_names_at_level(level):
                    counts[best_diag.name]["count"] += 1
                    counts[best_diag.name]["sessions"][session.id] = session
                    working_sessions.remove(session)
        sorted_counts = dict(
            sorted(
                counts.items(),
                key=lambda x: x[1]["count"],
                reverse=True,
            )
        )
        return sorted_counts

    def __most_popular_diag(
        self, sessions: List[ProcessedSession], level: int
    ) -> Diagnosis:
        best_diag = {}
        for session in sessions:
            for diag in session.diagnosis_at_level(level):
                if diag.name not in best_diag:
                    best_diag[diag.name] = {"diag": diag, "count": 1}
                else:
                    best_diag[diag.name]["count"] += 1
        return max(best_diag.items(), key=lambda x: x[1]["count"])[1]["diag"]

    def __select_gender_and_age(
        self, sessions: Dict[str, ProcessedSession]
    ) -> List[ProcessedSession]:
        grouped_sessions = {}
        for session in sessions.values():
            gender = session.gender
            age_bracket = self.__age_to_bracket(session.age)
            key = (gender, age_bracket)
            if key not in grouped_sessions:
                grouped_sessions[key] = []
            grouped_sessions[key].append(session)

        sorted_sessions_by_count = sorted(
            grouped_sessions.values(), key=lambda x: len(x), reverse=True
        )

        selected_sessions = []
        for sorted_sessions in sorted_sessions_by_count:
            selected_sessions += sorted_sessions
            if len(selected_sessions) > 2:
                return selected_sessions
        return selected_sessions

    def __age_to_bracket(self, age: int | None) -> Tuple[int, int]:
        if age is None:
            return (-1, 0)
        lower = (age // 10) * 10
        upper = lower + 10
        return (lower, upper)
