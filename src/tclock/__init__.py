"""tclock: donor-level inference for shifts in transcriptional timing.

The estimator places each transcriptome on a reference trajectory built from
held-out samples and returns two scale-free numbers:

    position  how far along the trajectory the sample sits, in the units of the
              reference timepoints (hours, days, whatever the reference uses)
    residual  how far off the trajectory it sits, sqrt(1 - r_max**2), the sine
              of the angle between the sample and the nearest point of the path

Neither number is interpretable on its own, because both depend on the
reference. Only differences between matched samples are reportable, and the
unit of replication for those differences is the donor.

Author: Ariana Rahman
"""
from .path import ReferencePath, make_path, place
from .estimate import (paired_shift, signflip_p, bootstrap_ci, bca_ci,
                       t_ci, permutation_ci, estimate, CI_METHODS)
from .calibrate import PooledCalibration
from .departure import (deviation_vectors, in_all_genes, path_basis,
                        alignment, alignment_p, test_departure, decompose,
                        DepartureResult)

__all__ = [
    "ReferencePath", "make_path", "place",
    "paired_shift", "signflip_p", "bootstrap_ci", "bca_ci", "t_ci",
    "permutation_ci", "estimate", "CI_METHODS",
    "PooledCalibration",
    "deviation_vectors", "in_all_genes", "path_basis", "alignment",
    "alignment_p", "test_departure", "decompose",
    "DepartureResult",
]
__version__ = "0.2.1"
