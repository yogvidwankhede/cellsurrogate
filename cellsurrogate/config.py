"""Every experiment reads one JSON config: sizes, seeds, epochs and where to write results."""
import argparse
import json
import os
import platform
from importlib.metadata import version

import torch

DEFAULT = "configs/default.json"


def load(path=DEFAULT):
    with open(path) as f:
        return json.load(f)


def from_command_line(description):
    """Parse ``--config``, pin torch to one thread (fastest for these small networks) and make
    the output folders."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=DEFAULT)
    config = load(parser.parse_args().config)
    torch.set_num_threads(1)
    os.makedirs(os.path.join(config["output"], "raw"), exist_ok=True)
    return config


def environment():
    return {"python": platform.python_version(), "machine": platform.machine(),
            **{name: version(name) for name in ("numpy", "torch", "pybamm")}}


def write(config, name, results):
    results = {**results, "config": config, "environment": environment()}
    with open(os.path.join(config["output"], f"{name}.json"), "w") as f:
        json.dump(results, f, indent=1)
