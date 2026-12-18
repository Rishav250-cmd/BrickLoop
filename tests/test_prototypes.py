"""Prototype memory behavior checks."""

import numpy as np

from core.prototypes import PrototypeMemory


def test_add_query_ignore_remove_and_save_load(tmp_path):
    memory = PrototypeMemory(dimension=4)
    a = np.asarray([1, 0, 0, 0], dtype=np.float32)
    b = np.asarray([0, 1, 0, 0], dtype=np.float32)
    memory.add(a, 10)
    memory.add([0.99, 0.01, 0, 0], 10)
    memory.add(b, 20)
    assert memory.query(a, k=3)[0] == 10
    assert memory.max_similarity_to_known(a) > 0.99
    memory.add_ignore(b)
    assert memory.is_ignored(b, thr=0.99)
    assert not memory.is_ignored(a, thr=0.99)
    memory.remove_class(20)
    assert memory.query(b, k=3)[0] == 10
    memory.save(tmp_path / "prototypes")
    loaded = PrototypeMemory.load(tmp_path / "prototypes")
    assert len(loaded.class_ids) == 2
    assert loaded.class_ids == [10, 10]
    assert loaded.is_ignored(b, thr=0.99)
