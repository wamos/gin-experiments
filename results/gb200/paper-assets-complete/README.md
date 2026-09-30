# GB200 paper assets

Reviewable exports only; no manuscript text was changed. Values are medians of per-run metrics; plot ranges span independent runs. No raw samples or campaigns are pooled.

Default eligibility requires exactly three planned, distinct valid repetitions, a complete group, and no invalid/incomplete runs. The source summaries supply per-run validity decisions; invalid and incomplete cells remain visible there.

Tables: [one operation](oneop.csv), [capacity](capacity.csv), [loaded rates and scope](load_rates.csv), [payload](payload.csv). Matching `.tex` files are plain tabular fragments. CSVs link exact group IDs and result paths; [manifest](manifest.json) records input hashes and every selected group.

Tuned mini-proxy host-acknowledgment and GDRCopy GPU-counter rows retain distinct labels and campaign identities. Native completion and RTT protocols differ across stacks. Worker, queue, thread and discipline fields report the measured configurations.

Load plots use CTA count as a stress parameter. Both endpoint achieved rates are tabulated separately: shared mini-proxy counts include probe completions; reserved-ring mini-proxy, GIN and NVSHMEM count background completions. Batch/CQE publication quantizes these windows. Equal CTA counts do not establish equal traffic.

Payload plots report completed payload GB/s, not counter bytes divided by kernel time. CTAs and contexts change with size; GDAKI uses 32 rather than 256 threads and eight times as many iterations in the planned matrix. Four coarse sizes cannot identify an exact saturation threshold.

Export notes:

- Capacity primary table prefers paper-default GIN Proxy discipline 0 over 2 discipline variants; variants remain in all_valid_groups.csv.

![oneop](oneop.png)

![capacity](capacity.png)

![load](load.png)

![payload](payload.png)
