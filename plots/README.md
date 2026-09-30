# Figures

`plots/paper/` holds the scripts for the paper's measured figures. They read
`results/` and write PDF, PNG and the plotted data (CSV) into
`figures/paper/`. `plots/figstyle.py` sets the shared style: one color and
marker per implementation, text set by LaTeX in Linux Libertine, and the
printed column and text widths.

| Script | Outputs | Paper |
|---|---|---|
| `generate_e8_inline.py` | `fig_e8_inline` | Fig. 3 |
| `generate_trim_figs.py` | `fig08_quiet_tax`, `fig02_clock_stretch_ramp` (and the `fig02_clock_stretch`, `_metric` variants), `fig_proxy_capacity` | Figs. 4, 5, 7 |
| `generate_proxy_mechanisms.py` | `fig_proxy_queues` (and the one-column `fig_proxy_queues_column`), `fig_proxy_payload_goodput`, `fig_proxy_payload_latency` (and the two-panel `fig_proxy_payload`), `fig_proxy_capacity.csv` | Figs. 6, 8, 11 |
| `generate_kernelcost.py` | `fig19_kernelcost` | Fig. 9 |
| `generate_niccost.py` | `fig14_icm_knee` | Fig. 10 |
| `summarize_sec41.py` | `sec41_measurements.csv` | numbers in §4.1 and Table 3 |

Run from the repository root. `generate_trim_figs.py` reads
`fig_proxy_capacity.csv`, so run `generate_proxy_mechanisms.py` first:

```sh
for s in generate_niccost generate_proxy_mechanisms generate_trim_figs \
         generate_kernelcost generate_e8_inline summarize_sec41; do
  PYTHONPATH=plots/paper python plots/paper/$s.py
done
```

The scripts need matplotlib, numpy and pandas (`../requirements.txt`) and
`pdflatex` with the `libertine` and `mathastext` packages (the Nix shell in
`../flake.nix` provides both). Set `FONT = "times"` in `figstyle.py` for a
Times-based paper template.
