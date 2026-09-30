import hashlib,json,shlex,shutil,subprocess
from pathlib import Path
root=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
previous=root/'build/gb200/gdaki-doorbells-20260914'
out=root/'build/gb200/gdaki-stages-20260914'
out.mkdir(exist_ok=False)
shutil.copytree(previous/'headers',out/'headers')
header=Path('nccl_device/gin/gdaki/doca_gpunetio/device/doca_gpunetio_dev_verbs_qp.cuh')
h=(out/'headers'/header).read_text()
anchor='    uint64_t wqe_idx =\n        doca_gpu_dev_verbs_atomic_add<uint64_t, resource_sharing_mode>(&qp->sq_rsvd_index, count);'
assert h.count(anchor)==1
h=h.replace(anchor,'    auto gb200_start=gb200_diag_ns();\n'+anchor)
anchor='    return wqe_idx;'
assert h.count(anchor)==1
h=h.replace(anchor,'    gb200_stage_ns[blockIdx.x*blockDim.x+threadIdx.x][0]+=gb200_diag_ns()-gb200_start;\n'+anchor)
start=h.index('__device__ static __forceinline__ void doca_gpu_dev_verbs_mark_wqes_ready(')
end=h.index('/* *********** QP DBR/DB',start)
f=h[start:end]
f=f.replace('    if ((nic_handler ==','    auto gb200_start=gb200_diag_ns();\n    if ((nic_handler ==',1)
idx=f.rindex('}')
f=f[:idx]+'    gb200_stage_ns[blockIdx.x*blockDim.x+threadIdx.x][1]+=gb200_diag_ns()-gb200_start;\n'+f[idx:]
h=h[:start]+f+h[end:]
start=h.index('__device__ static __forceinline__ void doca_gpu_dev_verbs_submit_db(')
end=h.index('/**',start)
f=h[start:end]
anchor='        doca_gpu_dev_verbs_lock<resource_sharing_mode>(&qp->sq_lock);'
assert f.count(anchor)==1
f=f.replace(anchor,'        auto gb200_start=gb200_diag_ns();\n'+anchor+'\n        auto gb200_locked=gb200_diag_ns();')
anchor='        doca_gpu_dev_verbs_unlock<resource_sharing_mode>(&qp->sq_lock);'
assert f.count(anchor)==1
f=f.replace(anchor,anchor+'''
        auto gb200_end=gb200_diag_ns();
        gb200_stage_ns[blockIdx.x*blockDim.x+threadIdx.x][2]+=gb200_locked-gb200_start;
        gb200_stage_ns[blockIdx.x*blockDim.x+threadIdx.x][3]+=gb200_end-gb200_locked;''')
(out/'headers'/header).write_text(h[:start]+f+h[end:])
subprocess.run(['diff','-u',str(previous/'headers'/header),str(out/'headers'/header)],stdout=(out/'header.diff').open('w'))
s=(previous/'gin_bench.cu').read_text()
s=s.replace('#include <nccl_device.h>','''__device__ unsigned long long gb200_stage_ns[131072][4];
__device__ __forceinline__ unsigned long long gb200_diag_ns() {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t;
}
#include <nccl_device.h>''')
anchor='        std::vector<unsigned long long> zero(131072,0);'
assert s.count(anchor)==1
s=s.replace(anchor,'''        std::vector<unsigned long long> stage_zero(131072*4,0);
        CUDACHECK(cudaMemcpyToSymbol(gb200_stage_ns,stage_zero.data(),stage_zero.size()*sizeof(stage_zero[0])));
'''+anchor)
anchor='        unsigned long long total_attempts=0,total_actual=0;'
assert s.count(anchor)==1
s=s.replace(anchor,'''        std::vector<unsigned long long> stage_times(131072*4);
        CUDACHECK(cudaMemcpyFromSymbol(stage_times.data(),gb200_stage_ns,stage_times.size()*sizeof(stage_times[0])));
        unsigned long long st[4]={0};
        for(int t=0;t<ctas*threads;t++)for(int j=0;j<4;j++)st[j]+=stage_times[t*4+j];
        fprintf(stderr,"[gb200-stages] reserve_ns=%llu ready_ns=%llu lock_ns=%llu submit_ns=%llu\\n",st[0],st[1],st[2],st[3]);
'''+anchor)
(out/'gin_bench.cu').write_text(s)
shutil.copy2(__file__,out/'build.py')
subprocess.run(['diff','-u',str(previous/'gin_bench.cu'),str(out/'gin_bench.cu')],stdout=(out/'source.diff').open('w'))
cmd=shlex.split((previous/'command.txt').read_text())
cmd=[a.replace(str(previous),str(out)) for a in cmd]
(out/'command.txt').write_text(shlex.join(cmd)+'\n')
with (out/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['ibgda_bench','ibgda_bench_int']:shutil.copy2(previous/name,out/name)
files=[p for p in out.rglob('*') if p.is_file()]
(out/'hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Built',out)
