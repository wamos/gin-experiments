import hashlib,json,shlex,shutil,subprocess
from pathlib import Path
root=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
previous=root/'build/gb200/gdaki-state-20260914-v2'
out=root/'build/gb200/gdaki-doorbells-20260914'
out.mkdir(exist_ok=False)
headers=Path('/tmp/erinyes-profiles/nccl-2.31.2/nvidia/nccl/include')
shutil.copytree(headers,out/'headers')
header=Path('nccl_device/gin/gdaki/doca_gpunetio/device/doca_gpunetio_dev_verbs_qp.cuh')
h=(headers/header).read_text()
begin=h.index('__device__ static __forceinline__ void doca_gpu_dev_verbs_submit_db(')
end=h.index('/**',begin)
f=h[begin:end]
anchor='        doca_gpu_dev_verbs_lock<resource_sharing_mode>(&qp->sq_lock);'
assert f.count(anchor)==1
f=f.replace(anchor,'        ++gb200_db_attempt[blockIdx.x*blockDim.x+threadIdx.x];\n'+anchor)
anchor='        if (old_prod_index < prod_index) {'
assert f.count(anchor)==1
f=f.replace(anchor,anchor+'\n            ++gb200_db_actual[blockIdx.x*blockDim.x+threadIdx.x];')
(out/'headers'/header).write_text(h[:begin]+f+h[end:])
subprocess.run(['diff','-u',str(headers/header),str(out/'headers'/header)],stdout=(out/'header.diff').open('w'))
s=(previous/'gin_bench.cu').read_text()
s=s.replace('#include <nccl_device.h>','''__device__ unsigned long long gb200_db_attempt[131072];
__device__ unsigned long long gb200_db_actual[131072];
#include <nccl_device.h>''')
anchor='    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"after-warmup");'
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''
    if (is_msgrate) {
        std::vector<unsigned long long> zero(131072,0);
        CUDACHECK(cudaMemcpyToSymbol(gb200_db_attempt,zero.data(),zero.size()*sizeof(zero[0])));
        CUDACHECK(cudaMemcpyToSymbol(gb200_db_actual,zero.data(),zero.size()*sizeof(zero[0])));
    }''')
anchor='    /* Post-run state audit (gdaki'
assert s.count(anchor)==1
s=s.replace(anchor,'''    if (is_msgrate && driver) {
        std::vector<unsigned long long> attempts(131072),actual(131072);
        CUDACHECK(cudaMemcpyFromSymbol(attempts.data(),gb200_db_attempt,attempts.size()*sizeof(attempts[0])));
        CUDACHECK(cudaMemcpyFromSymbol(actual.data(),gb200_db_actual,actual.size()*sizeof(actual[0])));
        unsigned long long total_attempts=0,total_actual=0;
        for (int b=0;b<ctas;b++) {
            unsigned long long a=0,r=0;
            for(int t=0;t<threads;t++){a+=attempts[b*threads+t];r+=actual[b*threads+t];}
            total_attempts+=a; total_actual+=r;
            fprintf(stderr,"[gb200-db] cta=%d attempts=%llu actual=%llu\\n",b,a,r);
        }
        fprintf(stderr,"[gb200-db-total] attempts=%llu actual=%llu mmio_writes=%llu\\n",total_attempts,total_actual,2*total_actual);
    }

'''+anchor)
(out/'gin_bench.cu').write_text(s)
shutil.copy2(__file__,out/'build.py')
subprocess.run(['diff','-u',str(previous/'gin_bench.cu'),str(out/'gin_bench.cu')],stdout=(out/'source.diff').open('w'))
cmd=shlex.split((previous/'command.txt').read_text())
cmd=[a.replace(str(previous),str(out)).replace('-I'+str(headers),'-I'+str(out/'headers')) for a in cmd]
(out/'command.txt').write_text(shlex.join(cmd)+'\n')
with (out/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['ibgda_bench','ibgda_bench_int']:shutil.copy2(previous/name,out/name)
files=[p for p in out.rglob('*') if p.is_file()]
(out/'hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Built',out)
