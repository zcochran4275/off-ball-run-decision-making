# Run viewer

Local viewer for the pre-run models: step through runs and see, for every run type, Model A's predicted path
(final and baseline), Model B's probability, Model C's retention and xthreat, and the combined value.

    python scripts/export_viewer_data.py --traj gpu/f2_early      # writes viewer/data (once per model, ~20 min on CPU)
    python viewer/serve.py                                        # opens http://localhost:8000

Controls: left/right arrows or Prev/Next, `r` random, `c` constant-velocity line. Click a row of the table (or
use "all types" / "default types" / "none") to choose which run types' paths are drawn. Filters: split, match,
true type, Model B hit/miss, scorer disagreement, shot/goal; sort by hardest-for-B, xthreat, scorer gain or ADE.
Only the standard library is needed to serve; no internet access is required.

Values for run types other than the one that was made are counterfactual and not validated by the data.
