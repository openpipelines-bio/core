from pathlib import Path

from anndata import AnnData
from mudata import MuData

AnnotationObject = MuData | AnnData
AnnotationObjectOrPathLike = AnnotationObject | str | Path
