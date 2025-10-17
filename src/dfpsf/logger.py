import logging


def setup_logger(logfile="app.log", level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=logfile,  # Save logs here
        filemode="a",  # Append to log file
    )
    # Optionally, also output to console:
    console = logging.StreamHandler()
    console.setLevel(level)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    console.setFormatter(formatter)
    logging.getLogger("").addHandler(console)
