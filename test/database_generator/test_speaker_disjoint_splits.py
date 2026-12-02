import random
from uuid import uuid4
from divr_diagnosis import diagnosis_maps
from divr_benchmark.prepare_dataset.database_generator import DatabaseGenerator
from divr_benchmark.prepare_dataset.processed import ProcessedSession
from test.database_generator.assert_all_sessions_allocated import (
    assert_all_sessions_allocated,
)

diagnosis_map = diagnosis_maps.USVAC_2025()
database_generator = DatabaseGenerator(
    train_split=0.7,
    test_split=0.2,
    random_seed=42,
)


def make_session(speaker_id: str, diagnosis_key: str) -> ProcessedSession:
    return ProcessedSession(
        id=str(uuid4()),
        speaker_id=speaker_id,
        age=None,
        gender="",
        diagnosis=[diagnosis_map.get(diagnosis_key)],
        files=[],
        num_files=0,
    )


def split_of_speakers(dataset):
    splits = {}
    for name, sessions in [
        ("train", dataset.train_sessions),
        ("test", dataset.test_sessions),
        ("val", dataset.val_sessions),
    ]:
        for session in sessions:
            splits.setdefault(session.speaker_id, set()).add(name)
    return splits


def assert_speaker_disjoint(dataset):
    for speaker_id, splits in split_of_speakers(dataset).items():
        assert len(splits) == 1, f"speaker {speaker_id} in {splits}"


def test_repeat_sessions_same_diagnosis():
    """many speakers with several sessions, as in SVD"""
    sessions = []
    for i in range(40):
        for _ in range(1 + i % 3):
            sessions.append(make_session(f"organic_{i}", "organic"))
    for i in range(40):
        sessions.append(make_session(f"healthy_{i}", "healthy"))
    dataset = database_generator.generate(db_name=str(uuid4()), sessions=sessions)
    assert_all_sessions_allocated(sessions, dataset)
    assert_speaker_disjoint(dataset)


def test_repeat_sessions_different_diagnosis():
    """a speaker diagnosed differently across sessions"""
    sessions = []
    for i in range(30):
        sessions.append(make_session(f"speaker_{i}", "organic"))
        sessions.append(make_session(f"speaker_{i}", "muscle_tension"))
    for i in range(30):
        sessions.append(make_session(f"healthy_{i}", "healthy"))
    dataset = database_generator.generate(db_name=str(uuid4()), sessions=sessions)
    assert_all_sessions_allocated(sessions, dataset)
    assert_speaker_disjoint(dataset)


def test_split_sizes_kept_when_swaps_available():
    """with enough single-session speakers, split sizes match the speaker-unaware split"""
    rng = random.Random(0)
    single = [make_session(f"single_{i}", "organic") for i in range(100)]
    repeat = []
    for i in range(10):
        repeat += [make_session(f"repeat_{i}", "organic") for _ in range(2)]
    sessions = single + repeat
    rng.shuffle(sessions)
    dataset = database_generator.generate(db_name=str(uuid4()), sessions=sessions)
    assert_all_sessions_allocated(sessions, dataset)
    assert_speaker_disjoint(dataset)
    assert len(dataset.train_sessions) == 84
    assert len(dataset.test_sessions) == 24
    assert len(dataset.val_sessions) == 12


def test_single_session_speakers_unchanged():
    """splits of databases with one session per speaker are not affected"""
    sessions = [make_session(str(uuid4()), "organic") for _ in range(50)]
    sessions += [make_session(str(uuid4()), "healthy") for _ in range(50)]
    dataset = database_generator.generate(db_name=str(uuid4()), sessions=sessions)
    assert_all_sessions_allocated(sessions, dataset)
    assert_speaker_disjoint(dataset)
    assert len(dataset.train_sessions) == 70
    assert len(dataset.test_sessions) == 20
    assert len(dataset.val_sessions) == 10
