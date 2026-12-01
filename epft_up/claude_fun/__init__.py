"""Claude Fun public surface. Each stage adds its own functions (cf_design.md, A5)."""
# Stage 1
from epft_up.claude_fun.contract import check_contract
from epft_up.claude_fun.io import read_afc, fit_quantisation_step
from epft_up.claude_fun.pipeline import DEFAULT_PIPELINE, afc_surface_labels
