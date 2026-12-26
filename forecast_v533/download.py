"""Retrieve CENC files from the author's mirror. Check the original Zenodo hashes."""
from pathlib import Path
import subprocess
import sys

from .china import _checked, FILES, SMALL

URL = "https://raw.githubusercontent.com/Weixi-tian/EarthquakeNPP-China-public/508aa2d576f59e10bf0caf140ee50aac289368a3/"
OUT = "Experiment/ETAS/output_data_CENC/CSEP_COLLECTION_REGION/30/"
PATHS = {"preprocessed.csv":"Datasets/CENC/data/Preprocessed_catalog/CSEP_CN_catalog.csv",
         "region.npy":"Datasets/CENC/data/CSEP_COLLECTION_REGION.npy",
         "cfg.json":"Experiment/ETAS/config/CSEP_COLLECTION_REGION/CENC30.json",
         "p30.json":OUT+"parameters_0.json","joined.csv":OUT+"augmented_catalog.csv"}


def fetch(dest):
    dest = dest.resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use an external directory")
    dest.mkdir(parents=True,exist_ok=True)
    for name,digest in dict(FILES, **{"preprocessed.csv":SMALL}).items():
        path = dest/name
        if not path.exists():
            with path.open("xb") as f:
                subprocess.run(["curl","-fsSL","--max-time","180","--retry","2","--proto","=https",
                                URL+PATHS[name]],stdout=f,check=True)
        _checked(path,digest)


if __name__=="__main__":
    fetch(Path(sys.argv[1]))
