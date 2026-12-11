import subprocess
import sys

from astropype.logger import log_to_file, logger


def test_import_and_logging_create_no_logfile(tmp_path):
    """Merely using astropype must not leave logfiles in the working directory."""
    code = "from astropype.logger import logger; logger.info('hello'); import astropype"
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, capture_output=True)
    assert list(tmp_path.iterdir()) == []


def test_log_to_file_writes_only_inside_block(tmp_path):
    path = tmp_path / "run" / "pipeline.log"
    path.parent.mkdir()
    logger.info("before")
    assert not path.exists()
    with log_to_file(path):
        logger.debug("during-debug")
        logger.info("during-info")
    logger.info("after")
    text = path.read_text()
    assert "during-debug" in text and "during-info" in text
    assert "before" not in text and "after" not in text
    assert not any(h.__class__.__name__ == "FileHandler" for h in logger.handlers)
