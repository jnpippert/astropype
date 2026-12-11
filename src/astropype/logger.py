import logging
import multiprocessing
from contextlib import contextmanager
from logging.handlers import QueueHandler
from pathlib import Path


class LevelFormatter(logging.Formatter):
    def format(self, record):
        record.levelname = f"{record.levelname:<7}"  # 7 - For longest level WARNING
        return super().format(record)


def _formatter() -> logging.Formatter:
    return LevelFormatter(fmt="[%(levelname)s] %(asctime)s : %(message)s", datefmt="%m/%d/%Y %H:%M:%S")


class Logger:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(Logger, cls).__new__(cls, *args, **kwargs)
            cls.logger = None
            cls._instance._setup()
        return cls._instance

    def _setup(self):
        self.logger = logging.getLogger("pipeline")
        self.logger.setLevel(logging.DEBUG)

        if multiprocessing.parent_process() is not None:
            # Running inside a multiprocessing worker: don't open our own
            # console/file handlers here. init_pool()'s worker initializer
            # calls configure_worker_logging() instead, which attaches a
            # QueueHandler so records get forwarded to the main process and
            # land in the one logfile it already opened.
            return

        # Console only. No logfile is opened at import: a run opens its own
        # with log_to_file() (e.g. one logfile per reduction run),
        # so merely importing astropype never litters the cwd with logs.
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(_formatter())
        self.logger.addHandler(console_handler)

    @staticmethod
    def get_logger():
        return Logger()._instance.logger

    @staticmethod
    def get_handlers():
        return list(Logger()._instance.logger.handlers)


def configure_worker_logging(queue):
    """
    Reconfigures the shared 'pipeline' logger inside a multiprocessing
    worker process to forward every record to ``queue`` instead of writing
    directly. Used as the ``initializer`` for ``multiprocessing.Pool`` in
    ``pool.py`` so every worker ends up logging to the same console/file
    the main process already opened, instead of each worker opening its
    own separate logfile.
    """
    worker_logger = Logger().logger
    for handler in list(worker_logger.handlers):
        worker_logger.removeHandler(handler)
    worker_logger.addHandler(QueueHandler(queue))


@contextmanager
def log_to_file(path):
    """Also write every record (DEBUG and up) to ``path`` while the block runs.

    Records from multiprocessing pool workers reach the file too, since
    init_pool() relays them to whatever handlers are attached when it starts.
    The file is only created once the block is entered.

    >>> with log_to_file(pipeline_dir / "pipeline.log"):
    ...     run(config)
    """
    handler = logging.FileHandler(Path(path), encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_formatter())
    target = Logger().logger
    target.addHandler(handler)
    try:
        yield handler
    finally:
        target.removeHandler(handler)
        handler.close()


logger_instance = Logger()
logger = logger_instance.get_logger()
