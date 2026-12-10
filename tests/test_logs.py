import shutil
from pdfi.utils import doc_logger, close_logger


def test_shared_logger_survives_inner_close_and_releases_file(tmp_path):
    d = tmp_path / "doc"
    outer = doc_logger(d)
    inner = doc_logger(d)                      # e.g. a stage opened while a service holds the log
    assert inner is outer
    inner.info("from inner")
    close_logger(inner)                        # inner stage finishes
    outer.info("still alive")                  # the holder can still write
    close_logger(outer)                        # last holder releases the file
    text = (d / "processing.log").read_text()
    assert "from inner" in text and "still alive" in text
    shutil.rmtree(d)                           # would fail on Windows if the handle were still open
    assert not d.exists()
