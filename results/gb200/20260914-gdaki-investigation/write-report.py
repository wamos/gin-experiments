import csv,json,statistics,shutil
from pathlib import Path
ROOT=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
OUT=ROOT/'results/gb200/20260914-gdaki-investigation'
groups=list(csv.DictReader((OUT/'groups.csv').open()))
def group(phase,**kw):
    matches=[r for r in groups if r['phase']==phase and all(r[k]==str(v) for k,v in kw.items())]
    assert len(matches)==1,(phase,kw,matches)
    return matches[0]
def rate(g):return f"{float(g['median_mmsg_s']):.3f} [{float(g['min_mmsg_s']):.3f}, {float(g['max_mmsg_s']):.3f}]"
factor=[]
for n in [1000,10000]:
    for w in [100,1000]:
        a=group('phase1-environment',measured_iters=n,warmup=w,ras=0)
        b=group('phase1-environment',measured_iters=n,warmup=w,ras=1)
        factor.append(f'| {n:,} | {w:,} | {rate(a)} | {rate(b)} |')
warm=[]
for w in [0,16,100,128,255,256,257,512,1000,1024]:
    g=group('phase1-environment',measured_iters=10000,warmup=w,ras=0) if w in [100,1000] else group('phase2-warmup-threshold',warmup=w)
    warm.append(f'| {w:,} | {rate(g)} |')
batch=[]
for d,label in [(0,'Per-put doorbell, bounded flush'),(1,'Per-put doorbell, final flush'),(2,'Doorbell aggregation every 16 puts')]:
    batch.append(f"| {d}: {label} | {rate(group('phase5-batching',discipline=d,warmup=100))} | {rate(group('phase5-batching',discipline=d,warmup=1000))} |")
sync=[]
for w in [100,1000]:
    g=group('phase1-environment',measured_iters=10000,warmup=w,ras=0)
    h=group('phase8-warp-sync',warmup=w)
    sync.append(f"| {w:,} | {rate(g)} | {rate(h)} | {float(h['median_mmsg_s'])/float(g['median_mmsg_s']):.2f}× |")
st=list(csv.DictReader((OUT/'stages.csv').open()))
st={int(r['warmup']):r for r in st if r['phase']=='phase7-stages'}
strows=[]
for key,label in [('reserve_ns','Reserve a slot and check credits'),('ready_ns','Publish entries in sequence'),('lock_ns','Acquire doorbell lock'),('submit_ns','Doorbell critical section')]:
    strows.append(f"| {label} | {float(st[100][key])/512/1e6:.3f} | {float(st[1000][key])/512/1e6:.3f} |")
clk=list(csv.DictReader((OUT/'clocks.csv').open()))
clockrows=[]
for endpoint in ['local','peer']:
    rs=[r for r in clk if r['endpoint']==endpoint]
    clockrows.append(f"| {endpoint} | {sum(int(r['active_samples']) for r in rs):,} | {min(float(r['sm_min_mhz']) for r in rs):.0f}–{max(float(r['sm_max_mhz']) for r in rs):.0f} | {sum(int(r['active_samples_with_event_flags']) for r in rs)} | {max(float(r['max_temperature_c']) for r in rs):.0f} | {max(float(r['max_power_w']) for r in rs):.2f} / 1,200 |")
verification=json.loads((OUT/'verification.json').read_text())
text=f'''# GB200 GDAKI drop: ordered queue publication and producer coordination

## Finding

The 58 → 16.6 Mmsg/s drop is explained by **warmup-sensitive contention in
GDAKI's ordered queue-publication path**. GPU clocks, RAS configuration, packet
loss, unfinished warmup traffic, and final completion waits do not explain it.

With the original binary and 10,000 measured iterations, changing warmup from
100 to 1,000 changes throughput from **67.100 to 16.606 Mmsg/s**. An isolated
one-line producer synchronization control removes the collapse: **82.201 and
82.115 Mmsg/s**, respectively, across three independent runs per setting.

![Controlled throughput and queue-stage timing](gdaki-investigation.png)

The hardware story is therefore clearer: the low GDAKI number is a producer
coordination bottleneck in this harness/transport combination, rather than a
fundamental GB200 network ceiling. The earlier mini-proxy scaling and queue
isolation results stand; comparisons should show the GDAKI scheduling control
explicitly rather than using the 16.6 Mmsg/s case as an architectural limit.

## Separate warmup, measurement length, and RAS

Original frozen executable, 16 CTAs × 32 threads, 16 private contexts,
8-byte pointer puts, discipline 2, one GPU/NIC per node. All values are median
Mmsg/s [minimum, maximum] of three fresh process launches. Only the listed
variables change; both RAS settings run in the same installed environment.

| Measured iterations | Warmup | RAS disabled | RAS enabled |
|---:|---:|---:|---:|
{chr(10).join(factor)}

Increasing measured work alone raises 58.0 to 67.1 Mmsg/s. Increasing warmup
causes the large fall at either measurement length. RAS has little effect.
Both the original fast rate and later slow rate reproduce with GDRCopy 2.5.2
installed, using the original executable and staged libraries. The earlier
“later environment differs” explanation is superseded by this controlled test.

The broader warmup sweep is nonmonotonic; picking a favorable warmup would
hide the problem:

| Warmup iterations | Rate at 10,000 measured iterations |
|---:|---:|
{chr(10).join(warm)}

## Clocks and network are healthy

Both endpoints were monitored every 100 ms through the campaigns. Active means
reported GPU utilization above zero. Every active sample is at **2,062 MHz SM**
and **3,996 MHz memory**, with zero active clock-event/throttling flags.
The benchmark also measures its own effective SM clock during each timed kernel;
those per-run values are in [runs.csv](runs.csv). Idle low clocks are normal.

| Endpoint | Active samples | SM MHz min–max | Active samples with event flags | Maximum °C | Maximum / limit W |
|---|---:|---:|---:|---:|---:|
{chr(10).join(clockrows)}

All {verification['valid_diagnostic_runs']} completed diagnostic runs pass payload validation and the saved
two-endpoint occupancy audits. Sender TX and receiver RX packet counts exactly
match **512 × (measured iterations + warmup) + 176 setup packets** in every run.
The measured numerator is separately checked as 512 × measured iterations.
No sampled NIC error, discard, or link-down counter increases. The selected
InfiniBand ports remain 400 Gb/s, 4X NDR.

[Clock summary](clocks.csv) · [Physical counters](network-counters.csv) ·
[Validation and hash checks](verification.json)

## Locate the extra time

Queue-state snapshots confirm 8,192-entry SQs/CQs and the normal 64-byte CQ mode.
After warmup, every context has equal reserved, ready, posted, and completed
indices: **3,200** after 100 iterations or **32,000** after 1,000. Warmup is fully
drained. Reading this state outside the timed kernel leaves the fast/slow
split intact; the control with state reads disabled agrees.

Per-CTA timelines show all 16 producer CTAs slow through the posting loop.
Their final completion waits are only **21–45 µs**. The SM assignment is the
same in both timeline runs, and the slowdown is visible throughout the loop.

The existing batching modes isolate the sensitivity:

| Discipline | Warmup 100 | Warmup 1,000 |
|---|---:|---:|
{chr(10).join(batch)}

Counting the real submission path disproves a simple excess-doorbells theory.
Both runs make 320,000 doorbell attempts; the fast run performs **300,361**
successful submissions and the slow run **313,385**. Each successful submission
uses two MMIO writes in the released valid-doorbell-record protocol. A 4.3%
count difference does not explain a fourfold throughput difference. The counting
build retains the split at 65.919 versus 16.494 Mmsg/s.

Timing the queue stages identifies ordered publication as the bottleneck.
The following values are **mean cumulative milliseconds per producer thread**:
sum of thread-local stage times divided by 512. They overlap across threads and
are not additive wall-clock phases. The instrumented kernels take **80.173 ms**
and **321.022 ms**, with rates 63.862 and 15.949 Mmsg/s.

| Stage | Warmup 100, mean ms/thread | Warmup 1,000, mean ms/thread |
|---|---:|---:|
{chr(10).join(strows)}

Average ordered-publication waiting rises **10.134 → 246.336 ms**, nearly the
whole 240.849 ms kernel-time increase. The released CTA-sharing implementation
advances `sq_ready_index` using an ordered `atomicCAS_block` loop: a producer
must wait until earlier reserved entries have been published. The stage timing
and synchronization intervention identify coordination among the producer
lanes at this step as the source of the collapse.

The timeline, doorbell-counting, and stage-timing builds each use one run per
warmup setting as mechanism probes. They reproduce the large split seen across
the repeated original-binary experiments. Full diagnostic sources, patches,
commands, and hashes are in [builds/](builds/README.md).

[Per-CTA timeline](cta-timeline.csv) · [Doorbell counts](doorbells.csv) ·
[Queue-stage timings](stages.csv)

## Working synchronization control

The control adds one statement after each put in `k_msgrate`:

```cpp
__syncwarp();  // Keep the 32 producer lanes together.
```

It uses the original benchmark source and released headers, with no stage
timing or doorbell instrumentation. The useful operations, 16-put doorbell
aggregation, queue sizes, completion checks, compiler options, and runtime
libraries are preserved. Tested geometry is exactly 32 threads per CTA.

| Warmup | Original harness Mmsg/s [min, max] | Synchronization control Mmsg/s [min, max] | Ratio |
|---:|---:|---:|---:|
{chr(10).join(sync)}

All six synchronization runs pass the same payload, occupancy, exact-packet,
and input-hash checks. Keeping producer lanes together is sufficient to remove
the warmup-induced collapse in this configuration. The next benchmark revision
can adopt this explicit producer discipline and label it in the paper.

The tested one-line patch is retained in
[source.diff](builds/gdaki-sync-20260914/source.diff), with its
[full source](builds/gdaki-sync-20260914/gin_bench.cu) and
[build command](builds/gdaki-sync-20260914/command.txt).
The canonical source and original paper exports remain unchanged so the
historical 58.0/16.6 measurements remain reproducible. The 82.2 Mmsg/s result is
a new, clearly labeled producer-synchronization treatment.

## Evidence and reproduction

This investigation has **{verification['valid_diagnostic_runs']} valid diagnostic runs**: 28 three-repeat groups
plus six single-run mechanism probes. These are separate from the completed
519-run paper reproduction. Every completed cell is retained. One first
diagnostic compilation failed before execution; one timeline preflight failed
because the SSH socket path was too long and then succeeded with the identical
binary at a shorter path. Both failures are retained in the archive.

Each phase contains its plan, exact driver, archived harness, launch commands,
raw logs, endpoint snapshots, results, audits, and continuous clock logs.
`analyze.py` regenerates the compact CSVs and verifies every audit input hash,
payload check, useful-work count, physical packet count, and NIC error delta.
`builds/archive.py` records the diagnostic build chain and verifies all 67
original NCCL headers against the released 2.31.2 aarch64 wheel. The modified
header copies are isolated and their patches retained.

[All diagnostic runs](runs.csv) · [Grouped rates](groups.csv) ·
[Analysis script](analyze.py) · [Figure PDF](gdaki-investigation.pdf) ·
[Figure source](plot.py) · [Final endpoint state](final-state.json)
'''
(OUT/'README.md').write_text(text)
main=ROOT/'GB200-RESULTS.md'
s=main.read_text()
old='''but three approximately 29 ms finite runs do not establish long-duration stability or a
universal capacity ceiling. The planned 10× iteration check is still pending because
the peer became occupied. Batch limits are requested limits; achieved chain-length
histograms were not measured in this completed campaign.'''
new='''and the completed 10× iteration check gives **137.484 Mmsg/s** at T8/B16, within
2% of the original median; see the longer-capacity section below. Batch limits
are requested limits; achieved chain-length histograms were not measured.'''
if old in s:
    assert s.count(old)==1
    s=s.replace(old,new)
else:
    assert new in s
start=s.index('GDAKI instead falls from **58.009 to 16.598 Mmsg/s**')
end=s.index('[Longer summary]',start)
s=s[:start]+'''GDAKI instead falls from **58.009 to 16.598 Mmsg/s** (0.286×), with all three
longer runs tightly grouped at 16.582–16.620 Mmsg/s. Both cohorts use 16
contexts, 16 CTAs of 32 threads, discipline 2 and the same binary. All longer
rows pass payload and physical-counter bounds.

**The follow-up investigation identifies warmup-sensitive producer contention
at GDAKI's ordered queue-publication step.** With the original binary and
10,000 measured iterations, 100 warmup iterations give **67.100 Mmsg/s** and
1,000 give **16.606 Mmsg/s**. Keeping warmup fixed while extending measurement
does not produce the collapse. RAS on/off has little effect; both regimes
reproduce with GDRCopy installed. Both GPUs run at 2,062 MHz with no active
throttling, and packet counts match the exact expected work.

Instrumented timing places nearly all the extra time in advancing
`sq_ready_index` in order among the producer lanes. Warmup fully drains,
final completion waits are only tens of microseconds, and doorbell counts
differ by only about 4%. An isolated one-line `__syncwarp()` after each put
removes the collapse: **82.201 Mmsg/s at warmup 100 and 82.115 at warmup 1,000**,
three valid runs per setting. This is a producer-synchronization treatment;
its source and patch are archived separately from the canonical benchmark.

The main capacity plot retains the original measurements. The original slow
GDAKI result should be interpreted as a scheduling/queue-publication bottleneck
in this configuration, rather than a GB200 network-capacity ceiling. The
original slower valid T4/B16 proxy repetition is also retained.

[Controlled investigation, clocks, and tested patch](results/gb200/20260914-gdaki-investigation/README.md).
The 90 diagnostic runs are additional to the original 519-run reproduction.

'''+s[end:]
note='''The GDAKI throughput drop is now explained by producer contention at ordered
queue publication. A separately tested synchronization control removes it,
giving **82.1–82.2 Mmsg/s** with either warmup setting. See the
[controlled investigation](results/gb200/20260914-gdaki-investigation/README.md).

'''
if note not in s:
    s=s.replace('The planned matrix is **510/510 complete (1.0)**.',note+'The planned matrix is **510/510 complete (1.0)**.')
(main).write_text(s)
shutil.copy2(__file__,OUT/'write-report.py')
print('Wrote investigation report and updated GB200-RESULTS.md')
