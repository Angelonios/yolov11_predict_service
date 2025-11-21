import logging
import sys

from core.config import cfg


def setup_logging():
    console_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    log_level = getattr(logging, cfg.log_level.upper(), logging.INFO)
    root_logger.setLevel(log_level)
    root_logger.addHandler(console_handler)
    root_logger.info("Logging initialized.")
