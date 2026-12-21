from .engine import Engine
from .wire import cli


def main():
    return cli(Engine())


if __name__ == "__main__":
    raise SystemExit(main())
