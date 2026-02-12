from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict


@dataclass
class DatasetInfo:
    name: str
    homepage: str
    license: str
    downloadable: bool
    notes: str
    local_dir: Optional[Path] = None


DATASETS: Dict[str, DatasetInfo] = {
    "COUGHVID": DatasetInfo(
        name="COUGHVID",
        homepage="https://zenodo.org/record/4048312",
        license="CC BY-NC 4.0",
        downloadable=False,
        notes="Requires manual access or Kaggle mirror; metadata has labels.",
    ),
    "Coswara": DatasetInfo(
        name="Coswara",
        homepage="https://coswara.iisc.ac.in",
        license="Research use",
        downloadable=True,
        notes="Public links; includes cough, breath, voice with metadata.",
    ),
    "COVID19-Sounds": DatasetInfo(
        name="COVID19-Sounds",
        homepage="https://www.covid-19-sounds.org/",
        license="Research use",
        downloadable=False,
        notes="Signup needed; we attempt mirrors if available.",
    ),
}
