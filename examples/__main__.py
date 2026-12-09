import argparse
import json
from . import scenarios

WORKFLOWS = {
    "train": scenarios.train,
    "weighted": scenarios.weighted,
    "tie": scenarios.tie,
    "boundary": scenarios.boundary,
    "unicode": scenarios.unicode,
    "reserved": scenarios.reserved,
    "artifact": scenarios.artifact,
    "truncate": scenarios.truncate,
    "batch": scenarios.batch,
    "compare": scenarios.compare,
    "nfc_unify": scenarios.nfc_unify,
    "nfc_trace": scenarios.nfc_trace,
}


def main():
    parser = argparse.ArgumentParser(description="Run a production API example")
    parser.add_argument("workflow", nargs="?", choices=WORKFLOWS)
    name = parser.parse_args().workflow
    if name is None:
        result = {key: example() for key, example in WORKFLOWS.items()}
    else:
        result = WORKFLOWS[name]()
    print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
