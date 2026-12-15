# F5 column 2 stays the `R_min` read-off (2026-12-14)

The middle column of `F5_process_chain.png` draws one minimum-reflux line per
method, extended to the y axis, with `R_min = x_D / b - 1` in the corner. A
full McCabe–Thiele construction was built in its place and then **reverted by
the user: it made the plot too complicated.** The figure is unchanged;
this records what the attempt established, because one part of it is a fact
about the method and not about the drawing.

**The panel was never drawing a tangent pinch** (the user's reading of it, and
a fair one). The scored `R_min` is the q-line construction — the rectifying
line through `(x_D, x_D)` and the curve read at the feed — which is what
BioSTEAM computes and what makes a reference designed here commensurable with
a method designed there (`src/thermotfm/process/mccabe.py`,
`minimum_reflux`). The tangent-pinch minimum is computed alongside it and
**reported, never substituted**. `reference_designs.csv` flags
`ref_tangent_pinched` on 10 of its 165 references, and **neither mixture F5
draws is one of them**, so the line on the page is the line that produced the
number beside it. What invited the other reading is the extension to the
intercept, which is a way of reading a slope and not a search for a tangency.

**What the attempt showed about drawing the construction instead.** The design
handed to the simulator — stage count, feed stage, `R = 1.5 R_min` — does not
appear in F5 at all, and drawing it does not fit: on m-xylene + styrene the
curve, both operating lines and 46 steps lie inside a sliver along the
diagonal, so the construction needs a zoom inset, the inset needs a corner,
the numbers need another, and the shared legend grows from five entries to
ten. The figure already carries the chain and the ladder in one page. **S6
(`report_mccabe_demo.py`) is where the construction is drawn in full**, on
benzene + toluene, chosen because 16 stages are legible; the main text points
at it for method detail.

**What stands from the attempt**, because it is library work and changes no
figure: `mccabe.staircase`, `mccabe.operating_lines` and
`mccabe.check_staircase` moved out of `report_mccabe_demo.py` into
`src/thermotfm/process/mccabe.py`, with three tests. The stripping line is now
written in the same intercept form `design_column` uses — algebraically the
same line, and in floating point the one that was actually stepped. S6's stage
table is bit-identical after the move; its PNG differs in 126 pixels of
anti-aliasing from that last-bit change.

**What the panel did gain** (user, 2026-12-14): its marks are now named in
the shared legend instead of only in prose — the `q`-line at `z_F`, `y*` at
the feed, the `R_min` line and its intercept `b`, and the distillate spec
`(x_D, x_D)`. Two marks were restyled to make that legend honest. The spec
diamond was the reference wine `#A03050`, a neighbour of TabICL's red and
UNIFAC's brown in the same panel, and is now blue, a hue no method uses here.
`y*` was drawn in each method's own colour at `ms = 5` and was invisible: at
the feed the curves all but coincide, and a curve drawn later painted over
the dot. It is now one neutral white-filled circle at `zorder` above the
curves, matching its legend handle exactly.

**Four more legibility changes** (user, 2026-12-14). The rung leaves the row
title unless a figure needs it — F5's rows are all `k = 1` and its caption
says so, while S5 asks for it explicitly (`show_rung`) because the rung is
its subject. The legend entry is `R_min line`, without its intercept. An
absent design is marked `N/A` rather than `no design`, upright instead of
rotated. And in the ladder row the panel letter moved out of the title row to
just left of the axes, so each panel's label and formula are centred over the
axes they describe instead of stacked against four different left edges.

**And the page breathes differently** (user, 2026-12-14). One `hspace` over
all three rows made the gap between the two chains as wide as the gap that
has to hold the chain legend, so the chains read as two figures; the grid is
now nested, with a narrow inner gap between (a) and (b) and a wide outer one
carrying the legend. The ladder's titles gained padding, and the panel
letters moved up to the height of the title's upper line — the same height in
every panel — rather than sitting on the axes' top spine beside the formula.
Three labels moved down with them: the chain legend, which sat against the
lower chain's axis label; the ladder's shared `Number of measurements, k`,
which sat on the tick numbers under (d) and (e); and the ladder legend, to
keep its clearance under that label.

**The columns were swapped** (user, 2026-12-14): the predicted $x$--$y$
curve is now column 1 and the relative volatility column 2. The construction
in column 2 used to be run on a curve the reader met only after its
derivative quantity, and the chain reads left to right. The row legend keeps
methods first by drawing its handles from the curve panel before the
construction panel. Column separation was then checked rather than eyeballed:
a scratch script walks every drawn artist of every panel --- frame, visible
tick labels, axis labels, titles --- and reports any pair of boxes from
different panels that intersect. It found the relative-volatility panel's
y label 9 px inside its neighbour's frame on both rows, which `wspace` 1.5 ->
2.15 clears. F5 and S5 both report no intersecting pair.

The reverted construction panel is kept as a patch outside the repository
(`f5-option-a.patch`, this session's scratchpad). Tag `f5-pinch-readoff`
(commit `523ee00`) marks the figure before the legend entries.
