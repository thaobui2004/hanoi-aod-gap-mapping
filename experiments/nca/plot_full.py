"""Create a two-panel validation history with the same axes across runs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator,FormatStrFormatter
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent/'work/full_results'
fig,axes=plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.08,right=.97,top=.68,bottom=.20,wspace=.25)
fig.text(.055,.91,'Hanoi   /   NCA validation over 20 epochs',fontsize=20,weight='bold',color='#19334b')
fig.text(.055,.84,'999 masked patches from winter 2023–24   •   Same 120-parameter model and eight update steps',fontsize=11,color='#41566a')
legend=[]
for run,colour,name in [('one','#97500c','One winter'),('four','#006a78','Four winters')]:
    with (OUT/(run+'_curve.csv')).open() as f:
        rows=list(csv.DictReader(f))
    for label,style,desc in [('base','--','IDW'),('anchored','-','CAMS + IDW')]:
        legend.append(Line2D([0],[0],color=colour,ls=style,lw=2,label=name+' · '+desc))
        for ax,metric in zip(axes,('mae','iou')):
            values=[float(row[label+'_'+metric]) for row in rows]
            ax.plot(range(1,21),values,style,c=colour,lw=2)
            ax.scatter(20,values[-1],s=24,color=colour,zorder=4)
for ax,title in zip(axes,['AOD mean absolute error  ↓','High-AOD overlap (IoU)  ↑']):
    ax.set_title(title,loc='left',color='#19334b',pad=12,fontsize=13,weight='bold')
    ax.grid(axis='y',alpha=.2)
    ax.set_xticks([1,5,10,15,20])
    ax.set_xlim(.7,20.5)
    ax.set_xlabel('Epoch')
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=6,colors='#41566a')
axes[0].yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.826),frameon=False,ncol=4,fontsize=10)
fig.text(.055,.04,'Each date has equal weight. MAE uses 17 dates. IoU uses defined dates at 0.462. Each four-winter epoch contains 4.9× as many cases.',fontsize=9,color='#41566a')
fig.savefig(OUT/'validation.png',dpi=150)
