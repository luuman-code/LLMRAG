# utils/helpers.py
import logging
import os


def setup_logging(log_dir: str = "logs", level: int = logging.INFO):
    """Setup logging configuration.

    Args:
        log_dir: Directory for log files.
        level: Logging level.
    """
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, "llmrag.log")),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)
