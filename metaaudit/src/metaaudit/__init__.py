"""metaaudit: auditing recorded metadata and explanation-stable variable selection for multi-campaign chemometric data."""
from .audit import ConformalAudit, conformal_threshold, linear_design, residual_permutation_test
from .calibration import CalibrationAudit, conformal_flags, robust_pooled_scores
from .pls import PLS, PRM
from .stability import SubsetProblem
from .front import exact_front, igd, knee, mask_to_indices

__all__ = ["ConformalAudit", "conformal_threshold", "linear_design", "residual_permutation_test",
           "CalibrationAudit", "conformal_flags", "robust_pooled_scores", "PLS", "PRM", "SubsetProblem", "exact_front", "igd", "knee", "mask_to_indices"]
__version__ = "0.3.0"
