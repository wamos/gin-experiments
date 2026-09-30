import hashlib,json,shlex,shutil,subprocess
from pathlib import Path
root=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
previous=root/'build/gb200/gdaki-state-20260914-v2'
out=root/'build/gb200/gdaki-timeline-20260914'
out.mkdir(exist_ok=False)
s=(previous/'gin_bench.cu').read_text()
anchor='__global__ void k_msgrate(struct ncclDevComm dc'
assert s.count(anchor)==1
s=s.replace(anchor,'__device__ unsigned long long gb200_cta_timeline[128][25];\n'+anchor)
start=s.index(anchor);end=s.index('/* v3: background load',start)
kernel=s[start:end]
anchor='    if (!gtid) clk_begin(clk);'
assert kernel.count(anchor)==1
kernel=kernel.replace(anchor,anchor+'''\n    if (threadIdx.x==0) {
        unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        gb200_cta_timeline[blockIdx.x][24]=smid;
        gb200_cta_timeline[blockIdx.x][0]=gtime_ns();
    }''')
anchor='    for (int i = 0; i < iters; ++i) {'
kernel=kernel.replace(anchor,anchor+'''\n        if (threadIdx.x==0 && i>0 && i%512==0 && i/512<22)
            gb200_cta_timeline[blockIdx.x][i/512]=gtime_ns();''')
anchor='    if (cycle > 0) {'
assert kernel.count(anchor)==1
kernel=kernel.replace(anchor,'    if (threadIdx.x==0) gb200_cta_timeline[blockIdx.x][22]=gtime_ns();\n'+anchor)
kernel=kernel.replace('    if (!gtid) clk_end(clk);','    if (threadIdx.x==0) gb200_cta_timeline[blockIdx.x][23]=gtime_ns();\n    if (!gtid) clk_end(clk);')
s=s[:start]+kernel+s[end:]
anchor='    /* Post-run state audit (gdaki'
dump='''    if (is_msgrate && driver) {
        unsigned long long h[128][25];
        CUDACHECK(cudaMemcpyFromSymbol(h,gb200_cta_timeline,sizeof(h)));
        for (int b=0;b<ctas;b++) {
            fprintf(stderr,"[gb200-cta] cta=%d sm=%llu start_ns=%llu loop_ns=%llu wait_ns=%llu checkpoints_ns=",
                b,h[b][24],h[b][0],h[b][22]-h[b][0],h[b][23]-h[b][22]);
            for(int j=1;j<22 && j*512<iters;j++) fprintf(stderr,"%s%llu",j==1?"":",",h[b][j]-h[b][0]);
            fprintf(stderr,"\\n");
        }
    }

'''
assert s.count(anchor)==1
s=s.replace(anchor,dump+anchor)
(out/'gin_bench.cu').write_text(s)
shutil.copy2(__file__,out/'build.py')
subprocess.run(['diff','-u',str(previous/'gin_bench.cu'),str(out/'gin_bench.cu')],stdout=(out/'source.diff').open('w'))
cmd=shlex.split((previous/'command.txt').read_text())
cmd=[a.replace(str(previous),str(out)) for a in cmd]
(out/'command.txt').write_text(shlex.join(cmd)+'\n')
with (out/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['ibgda_bench','ibgda_bench_int']:shutil.copy2(previous/name,out/name)
files=[p for p in out.iterdir() if p.is_file()]
(out/'hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Built',out)
