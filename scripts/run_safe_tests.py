
"""EcoTwin Windows-compatible test launcher."""

import sys


def main():
    # Preserve the verified DLL loading order.
    import pandas
    import pyarrow
    import libsumo
    import pytest

    print("Pandas:", pandas.__version__)
    print("PyArrow:", pyarrow.__version__)
    print("SUMO libraries loaded successfully.")
    print("Starting EcoTwin automated tests...")

    args = sys.argv[1:] or ["-q"]
    return pytest.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
