"""A collection of classes for reading in different data formats.

- Classes:
    - CrH5Reader: A class to read in CellRanger (Cr) data, in the form of an H5 file.
    - CrDirReader: A class to read in CellRanger (Cr) data, in the form of a directory.
    - CrReader: A class to read in CellRanger (Cr) data.
    - H5adReader: A class to read in data in the form of a H5ad file (h5 file with AnnData information).
    - TapestriReader: A class to read in Mission Bio Tapestri single-cell DNA and protein data.
- Functions:
    - read_receptors: Read the T and B cell receptor chains of a set of cells from their contig files.
"""

from typing import TYPE_CHECKING

from .._facade import lazy_facade as _lazy_facade

if TYPE_CHECKING:
    from .cellranger import CrH5Reader, CrReader
    from .csv import CSVReader
    from .h5ad import H5adInspectResult, H5adReader, inspect_h5ad
    from .mtx import CrDirReader, MtxCandidate, MtxReader, inspect_mtx
    from .receptors import read_receptors
    from .seurat import SeuratInspectResult, SeuratReader, inspect_seurat
    from .tapestri import TapestriReader

__all__ = [
    "CrH5Reader",
    "CrDirReader",
    "CrReader",
    "H5adInspectResult",
    "H5adReader",
    "inspect_h5ad",
    "MtxCandidate",
    "MtxReader",
    "inspect_mtx",
    "SeuratInspectResult",
    "SeuratReader",
    "inspect_seurat",
    "CSVReader",
    "TapestriReader",
    "read_receptors",
]

__getattr__, __dir__ = _lazy_facade(
    __name__,
    {
        "CrDirReader": ".mtx",
        "CrH5Reader": ".cellranger",
        "CrReader": ".cellranger",
        "CSVReader": ".csv",
        "H5adInspectResult": ".h5ad",
        "H5adReader": ".h5ad",
        "inspect_h5ad": ".h5ad",
        "MtxCandidate": ".mtx",
        "MtxReader": ".mtx",
        "inspect_mtx": ".mtx",
        "read_receptors": ".receptors",
        "SeuratInspectResult": ".seurat",
        "SeuratReader": ".seurat",
        "inspect_seurat": ".seurat",
        "TapestriReader": ".tapestri",
    },
    set_module=True,
)
