"""Train GeoRel-KD on HazyDet."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from georel_kd.trainer import main


if __name__ == "__main__":
    main("hazydet")
