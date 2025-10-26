import logging
import os
import sys

# Determine the log level from an environment variable, defaulting to INFO
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

# Create a logger
logger = logging.getLogger("KG_RAG_Attack")
logger.setLevel(LOG_LEVEL)

# Create a handler and formatter
# We check if the logger already has handlers to avoid adding them multiple times,
# which can happen in some execution environments (like interactive notebooks).
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
