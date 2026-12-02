from lakehouse.topics import SEGMENT_STRIDE, CheckpointStore, FileTopic, Position


def test_read_across_segments_and_resume(tmp_path):
    topic = FileTopic(tmp_path, "t")
    topic.append(["a", "b", "c"])
    topic.append(["d", "e"])
    first, pos = topic.read(Position(), 2)
    assert [v for _, _, v in first] == ["a", "b"]
    second, pos = topic.read(pos, 10)
    assert [v for _, _, v in second] == ["c", "d", "e"]
    assert second[1][1] == 2 * SEGMENT_STRIDE  # first line of segment 2
    nothing, same = topic.read(pos, 10)
    assert nothing == [] and same == pos


def test_checkpoint_roundtrip(tmp_path):
    store = CheckpointStore(tmp_path)
    assert store.load("t") == Position()
    store.commit("t", Position(3, 7))
    assert store.load("t") == Position(3, 7)
