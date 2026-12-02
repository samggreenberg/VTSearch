# #5731: the Dashboard's name, readers and verdict text give way instead of widening the table

The Dashboard grids size those cells by a clamped block rather than a `nowrap` run,
so their auto-layout column widths can move by a few pixels; an AutoFind verdict
too long for its row now ends in "…".

- `dashboard-loaded` — the Datasets and Detectors grids' column widths
- `dashboard-manage` — the same grids
- `autofind-tab` — the verdict line under each AutoFind detector's name
- `autofind-menu` — the AutoFind grid behind the menu
- `slides:steps` — the dashboard pages
- `slides:make-detector` — the dashboard pages
