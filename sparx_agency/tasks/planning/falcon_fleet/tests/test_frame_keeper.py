import os

from sparx_agency.tasks.planning.falcon_fleet.frame_keeper import keep


def test_the_newest_frame_is_kept_once_under_its_file_time(tmp_path):
    src, dst = tmp_path / "frames", tmp_path / "kept"
    src.mkdir()
    for name, mtime in (("frame_1.jpg", 100.0), ("frame_2.jpg", 102.5), ("notes.txt", 200.0)):
        (src / name).write_bytes(b"x")
        os.utime(src / name, (mtime, mtime))
    ticks = iter([True, True, False])
    assert keep(str(src), str(dst), "R1", 0.0, lambda: next(ticks)) == 1
    assert sorted(os.listdir(dst)) == ["R1_102.50.jpg"]


def test_a_missing_source_keeps_nothing(tmp_path):
    ticks = iter([True, False])
    assert keep(str(tmp_path / "absent"), str(tmp_path / "kept"), "R2", 0.0, lambda: next(ticks)) == 0
