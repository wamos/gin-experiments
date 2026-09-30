import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

root=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments')
out=root/'build/gb200/gdaki-state-20260914-v2'
out.mkdir(exist_ok=False)
source=(root/'Experiments/gin_bench.cu').read_text()
addition=r'''
#include <nccl_device/gin/gdaki/gin_gdaki_device_host_common.h>
#include <nccl_device/gin/gdaki/doca_gpunetio/common/doca_gpunetio_verbs_dev.h>
// Diagnostic-only queue snapshots, outside all timed kernels.
__global__ void k_gb200_queue_state(ncclDevComm dc, int nctx, int peer,
                                   unsigned long long *out) {
    int c=threadIdx.x;
    if (c>=nctx) return;
    ncclGin gin{dc,c,NCCL_GIN_RESOURCE_SHARING_THREAD};
    ncclGinCtx ctx=gin._makeCtx();
    auto *gdaki=&((ncclGinGdakiGPUContext*)ctx.handle)[ctx.contextId];
    auto *qp=gdaki->gdqp+peer;
    auto *r=out+12*c;
    r[0]=qp->sq_wqe_num; r[1]=qp->cq_sq.cqe_num; r[2]=qp->cq_sq.cq_type;
    r[3]=qp->sq_rsvd_index; r[4]=qp->sq_ready_index; r[5]=qp->sq_wqe_pi;
    r[6]=qp->cq_sq.cqe_ci; r[7]=qp->cq_sq.cqe_rsvd; r[8]=qp->nic_handler;
    r[9]=__byte_perm(*qp->sq_dbrec,0,0x0123);
    r[10]=__byte_perm(*qp->cq_sq.dbrec,0,0x0123);
    r[11]=(unsigned long long)qp;
}
static void gb200_queue_state(ncclDevComm dc,int nctx,int peer,int rank,const char *phase) {
    if (!getenv("GB200_DIAG_QUEUE_STATE")) return;
    unsigned long long *d=nullptr;
    std::vector<unsigned long long> h(nctx*12);
    CUDACHECK(cudaMalloc(&d,h.size()*sizeof(*d)));
    k_gb200_queue_state<<<1,128>>>(dc,nctx,peer,d);
    CUDACHECK(cudaDeviceSynchronize());
    CUDACHECK(cudaMemcpy(h.data(),d,h.size()*sizeof(*d),cudaMemcpyDeviceToHost));
    CUDACHECK(cudaFree(d));
    for(int c=0;c<nctx;c++) {
        auto *r=h.data()+12*c;
        fprintf(stderr,"[gb200-qp] phase=%s rank=%d context=%d sq_size=%llu cq_size=%llu cq_type=%llu reserved=%llu ready=%llu posted=%llu consumed=%llu cq_reserved=%llu nic_handler=%llu sq_dbrec=%llu cq_dbrec=%llu qp=%llx\n",
            phase,rank,c,r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9],r[10],r[11]);
    }
}
'''
anchor='/* Phase 1: issue only, <=1 in flight (drain after the timestamp). */'
assert source.count(anchor)==1
source=source.replace(anchor,addition+'\n'+anchor)
anchor='    phase(warmup, nullptr, nullptr);'
assert source.count(anchor)==1
source=source.replace(anchor,'    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"before-warmup");\n'+anchor+'\n    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"after-warmup");')
anchor='    /* Post-run state audit (gdaki'
assert source.count(anchor)==1
source=source.replace(anchor,'    if (is_msgrate) gb200_queue_state(devComm,nctx,peer,rank,"after-measurement");\n\n'+anchor)
(out/'gin_bench.cu').write_text(source)
shutil.copy2(__file__,out/'build.py')
subprocess.run(['diff','-u',str(root/'Experiments/gin_bench.cu'),str(out/'gin_bench.cu')],stdout=(out/'source.diff').open('w'))
nccl=Path('/tmp/erinyes-profiles/nccl-2.31.2/nvidia/nccl')
cmd=['/usr/local/cuda-13.0/bin/nvcc','-O3','-std=c++17','-arch=sm_100','-ccbin','g++','--expt-relaxed-constexpr','-I/usr/local/cuda-13.0/include/cccl','-I/usr/lib/aarch64-linux-gnu/openmpi/include','-I'+str(nccl/'include'),str(out/'gin_bench.cu'),'-o',str(out/'gin_bench'),'-L'+str(nccl/'lib'),'-l:libnccl.so.2','-L/usr/lib/aarch64-linux-gnu/openmpi/lib','-lmpi','-lcuda','-lcudart','-Xlinker','-rpath','-Xlinker','/usr/lib/aarch64-linux-gnu/openmpi/lib','-Xlinker','-rpath','-Xlinker',str(nccl/'lib')]
(out/'command.txt').write_text(shlex.join(cmd)+'\n')
with (out/'build.log').open('w') as log:
    subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
for name in ['ibgda_bench','ibgda_bench_int']:
    shutil.copy2(Path('/tmp/dissecting-gin-gb200/bin')/name,out/name)
files=[*out.glob('*'),*sorted((nccl/'include').rglob('*')),nccl/'lib/libnccl.so.2']
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
(out/'input-output-hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
print('Built',out,hashes[str(out/'gin_bench')])
