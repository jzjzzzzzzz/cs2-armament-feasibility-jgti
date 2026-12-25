"""Figure 4: wallet collision and exact feasible frontier."""
import json,pathlib,os
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib import font_manager
FONT='STIXGeneral'
REV=pathlib.Path(__file__).resolve().parents[1]
OUT=REV/'figures_out';DATA=REV/'data/figures'
BLUE='#0072B2';ORANGE='#D55E00';TEAL='#009E73';GRAY='#6C7379';INK='#000000'
plt.rcParams.update({'font.family':'serif','font.serif':[FONT],'mathtext.fontset':'stix',
 'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.linewidth':.65,'lines.linewidth':1.25,'axes.spines.top':False,'axes.spines.right':False,
 'xtick.direction':'out','ytick.direction':'out','xtick.major.size':2.5,'ytick.major.size':2.5,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'CS2-CoG27-formal-v2','text.color':INK,'axes.labelcolor':INK,
 'xtick.color':INK,'ytick.color':INK,'legend.fontsize':8,'legend.frameon':False,'savefig.facecolor':'white'})
def read(n):return json.loads((DATA/n).read_text())
TYPOGRAPHY={}
def save(fig,n):
 fig.canvas.draw()
 entries=[]
 for t in fig.findobj(Text):
  if not t.get_text().strip() or not t.get_visible():continue
  panel_letter=t.get_text() in ['a','b','c']
  t.set_fontfamily(FONT);t.set_math_fontfamily('stix')
  t.set_fontsize(9 if panel_letter else 8)
  if panel_letter:t.set_fontweight('bold')
  entries.append(dict(text=t.get_text(),family=t.get_fontfamily(),size=t.get_fontsize(),math_family=t.get_math_fontfamily()))
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 bounds=[]
 for t in fig.findobj(Text):
  if not t.get_text().strip() or not t.get_visible():continue
  bb=t.get_window_extent(renderer);w,h=fig.bbox.width,fig.bbox.height
  if bb.x0<-.5 or bb.y0<-.5 or bb.x1>w+.5 or bb.y1>h+.5:
   bounds.append(dict(text=t.get_text(),box=list(bb.extents),canvas=[w,h]))
 TYPOGRAPHY[n]=dict(texts=entries,out_of_canvas=bounds)
 fig.savefig(OUT/(n+'.pdf'),metadata={'Creator':'Matplotlib','Author':None,'CreationDate':None,'ModDate':None})
 plt.close(fig)
def panel(ax,letter,title):
 ax.text(-.03,1.075,letter,transform=ax.transAxes,fontsize=9,fontweight='bold',va='bottom')
 ax.text(.065,1.075,title,transform=ax.transAxes,fontsize=7.6,va='bottom')
def fig4():
 d=read('collision.json');fig,axes=plt.subplots(1,3,figsize=(7.16,2.95));fig.subplots_adjust(left=.078,right=.995,bottom=.22,top=.77,wspace=.36)
 handles=[Line2D([],[],color=ORANGE,marker='s',lw=1,label='L: Dust2'),Line2D([],[],color=BLUE,marker='o',lw=1,label='R: Inferno')]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,1.02),ncol=2,handlelength=1.4,columnspacing=2,fontsize=7.4)
 for ax,field,letter,title,maxy in [(axes[0],'residuals','a','After body armor',8000),(axes[1],'after_awps','b','After forced AWPs (3, 5)',8000)]:
  for k,offset,color in [('left',-.18,ORANGE),('right',.18,BLUE)]:
   ax.bar(np.arange(1,6)+offset,d[k][field],width=.31,color=color,alpha=1)
  ax.axhline(2900,color=INK,lw=.65,ls='--')
  if field=='residuals':ax.axhline(4750,color=INK,lw=.65,ls=':')
  ax.set_xticks(range(1,6));ax.set_ylim(0,maxy);ax.set_xlabel('Buyer');ax.set_ylabel('Residual wallet ($)')
  panel(ax,letter,title)
  ax.text(.02,.98,'AWP: 4,750\nRifle: 2,900' if field=='residuals' else 'Rifle: 2,900',ha='left',va='top',transform=ax.transAxes,fontsize=6.8,
          bbox=dict(fc='white',ec='none',pad=.8))
 ax=axes[2]
 for k,c,marker,ms,face in [('left',ORANGE,'s',5.5,'white'),('right',BLUE,'o',3.3,BLUE)]:
  ax.plot(d[k]['awp'],d[k]['max_service'],color=c,marker=marker,ms=ms,mfc=face,mew=.9,lw=1,ls='--' if k=='left' else '-')
 ax.set(xticks=[0,1,2],yticks=[0,1,2,3,4,5],ylim=(-.05,5.45),xlabel='Required AWPs',ylabel='Maximum service rifles')
 panel(ax,'c','Exact feasible frontier')
 fig.set_size_inches(7.16, 2.45)
 fig.subplots_adjust(bottom=.18, top=.77)
 save(fig,'fig4_collision')

if __name__=='__main__':
 OUT.mkdir(exist_ok=True)
 fig4()
