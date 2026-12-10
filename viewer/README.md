# Viewers

Serve with `python viewer/serve.py` (standard library only, no internet needed); it opens the common-moments viewer.

## Common moments (`moments.html`, default)

Pick a run type and a player, then step through the moments that are common for that type (the top 5% of
P(type starts in the next 1 s)). Each moment shows everyone's position with a 1 s trail, the outcome (made this
type / made another type / no run), the actual run if one was made, Model A's route for every plausible type,
and per type: Model B probability, retention, xThreat, value, predicted duration. The player card on the left
sums the filtered player's common moments (made, expected, made another type, no run, mean value gap).

Controls: left/right arrows or Prev/Next, `r` random. Click a row of the type table to show or hide its route.
Filters: run type, player, outcome, match; sort by match order, P(type) or value gap.

Data: `viewer/moments_data/`, from `python scripts/export_moment_viewer.py` (committed for the 3 test matches;
`--scope all` exports all 20 matches, ~150 MB).

## Run viewer (`index.html`)

Step through actual runs and compare Model A/B/C outputs for every run type. Needs
`python scripts/export_viewer_data.py --traj f2_early` first (writes `viewer/data`, ~20 min on CPU), then
`python viewer/serve.py --page index.html`.

Values for run types other than the one that was made are counterfactual and not validated by the data.
