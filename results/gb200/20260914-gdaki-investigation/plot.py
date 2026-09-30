import csv,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path('/home/user/dissecting_gin_dev/Dissecting-IBGDA-Experiments/results/gb200/20260914-gdaki-investigation')
groups=list(csv.DictReader((out/'groups.csv').open()))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(11.8,4.3),layout='constrained')
ax=axes[0];x=np.arange(2)
for shift,phase,label,color in [(-.19,'phase1-environment','Original producer loop','#3572A5'),(.19,'phase8-warp-sync','Warp synchronization control','#16876C')]:
    rs=[next(r for r in groups if r['phase']==phase and r['warmup']==str(w) and r['measured_iters']=='10000' and r['ras']=='0') for w in [100,1000]]
    y=np.array([float(r['median_mmsg_s']) for r in rs]);low=np.array([float(r['min_mmsg_s']) for r in rs]);high=np.array([float(r['max_mmsg_s']) for r in rs])
    bars=ax.bar(x+shift,y,.36,label=label,color=color,yerr=np.array([y-low,high-y]),capsize=4)
    ax.bar_label(bars,fmt='%.1f',padding=5)
ax.set_xticks(x,['100 warmup','1,000 warmup']);ax.set_ylim(0,100);ax.set_ylabel('Million completed messages / second')
ax.set_title('A  One synchronization removes the collapse',loc='left',fontsize=11,weight='bold',pad=12)
ax.legend(loc='upper right',frameon=False,fontsize=9,bbox_to_anchor=(1,1.03));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax.text(.5,-.16,'10,000 measured iterations; medians and min–max of 3 runs',transform=ax.transAxes,ha='center',fontsize=9,color='#444444')
st={int(r['warmup']):r for r in csv.DictReader((out/'stages.csv').open()) if r['phase']=='phase7-stages'}
ax=axes[1];bottom=np.zeros(2)
for key,label,color in [('ready_ns','Ordered publication','#D77B35'),('reserve_ns','Reservation / credits','#94A6B8'),('lock_ns','Doorbell lock','#607A93'),('submit_ns','Doorbell critical section','#344D65')]:
    y=np.array([float(st[w][key])/512/1e6 for w in [100,1000]])
    ax.bar(x,y,.52,bottom=bottom,label=label,color=color);bottom+=y
ax.set_xticks(x,['100 warmup','1,000 warmup']);ax.set_ylabel('Mean cumulative stage time per producer (ms)');ax.set_ylim(0,305)
ax.set_title('B  The extra time is ordered publication',loc='left',fontsize=11,weight='bold',pad=12)
ax.legend(loc='upper left',frameon=False,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax.text(1,246.336/2,'246.3 ms',ha='center',va='center',color='white',weight='bold')
ax.text(0,35,'10.1 ms in\nordered publication',ha='center',va='bottom',fontsize=9,color='#884514')
ax.text(.5,-.16,'Separate timing build; one mechanism probe per setting',transform=ax.transAxes,ha='center',fontsize=9,color='#444444')
fig.savefig(out/'gdaki-investigation.pdf',bbox_inches='tight');fig.savefig(out/'gdaki-investigation.png',dpi=180,bbox_inches='tight')
shutil.copy2(__file__,out/'plot.py')
print('Wrote PNG and PDF')
