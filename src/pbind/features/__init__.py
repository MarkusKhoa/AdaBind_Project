# Importing the feature modules registers their @feature_group functions (standard blocks first, then task blocks).
from . import base_structure, coordination, esm, mechanistic, metal_sites  # noqa: F401
from . import geometry, nuclear, small
from .api import FEATURE_GROUPS, Protein, feature_group, list_features, resolve_blocks
from .registry import FEATURE_FAMILIES, FeatureFamily, ensure_family, load_or_build_protein
