import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#')
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[:, 0]
rt_adapt1 =  df.iloc[:, 1]
rt_adaptcut1 = df.iloc[:, 2]
rt_adapt2 = df.iloc[:, 3]
rt_adaptcut2 = df.iloc[:, 4]
rt_adapt3 = df.iloc[:, 5]
rt_adaptcut3 = df.iloc[:, 6]
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(25, 10), sharey=True)
size_ticks = 32
size_ticks_x = 27
linewidth=3.0
mrksize = 8
axes[0].plot(r, rt_adapt1, color="blue",marker='s', markersize=mrksize, linewidth=linewidth)
axes[0].plot(r, rt_adaptcut1 , color='green',marker='s', markersize=mrksize, linewidth=linewidth)
#axes[0].plot([], [], ' ', label='H6 Chain')
axes[0].set_ylabel('Number of operators in ansatz',fontsize = 40, labelpad=15)
axes[0].grid(True, linewidth=0.3, which="both")
axes[0].tick_params(axis='y', labelsize=size_ticks)
axes[0].tick_params(axis='x', labelsize=size_ticks_x)
#vals = [0,3000,6000,9000,12000,15000,18000]
#axes[0].set_yticks(vals)
#axes[0].set_yticklabels([r'$0$',r'$3 . 10^{3}$',r'$6 . 10^{3}$', r'$9 . 10^{3}$', r'$12 . 10^{3}$', r'$15 . 10^{3}$', r'$18 . 10^{3}$'], fontsize=25)


line1, = axes[1].plot(r, rt_adapt2 ,  color='blue',  marker='s', markersize=mrksize, linewidth=linewidth)
line2, = axes[1].plot(r,  rt_adaptcut2,  color='green', marker='s', markersize=mrksize, linewidth=linewidth)
axes[1].set_xlabel('r (\u00c5)',fontsize = 40, labelpad=15)
#line, = axes[1].plot([], [], ' ', label='H6 Ring')
axes[1].grid(True ,linewidth=0.3, which="both")
axes[1].tick_params(axis='y', labelsize=size_ticks)
axes[1].tick_params(axis='x', labelsize=size_ticks_x)
#vals = [0,2000,4000,6000,8000,10000,12000]
#axes[1].set_yticks(vals)
#axes[1].set_yticklabels([r'$0$',r'$2 . 10^{3}$',r'$4 . 10^{3}$', r'$6 . 10^{3}$', r'$8 . 10^{3}$', r'$10 . 10^{3}$', r'$12 . 10^{3}$'], fontsize=25)
#axes[1].legend(loc='best', fontsize=15, bbox_to_anchor=(1.0, 1.15))
'''
leg1 = axes[1].legend(handles=[line1, line2], loc='best', fontsize=20,bbox_to_anchor=(1.0, 1.15))
axes[1].add_artist(leg1)
axes[1].legend(handles=[line], 
               loc='upper center', 
               ncol=2, 
               fontsize=20, 
               handlelength=0, frameon = False
              )
'''


axes[2].plot(r, rt_adapt3, linestyle=(1.5, (3, 1.5)), color='blue',marker='s', label='Without operator elimination', markersize=mrksize, linewidth=linewidth)
axes[2].plot(r, rt_adaptcut3, color='green', markevery=1,marker='s', label='With operator elimination',markersize=mrksize, linewidth=linewidth)
#axes[2].plot([], [], ' ', label='H6 Lattice')
axes[2].grid(True, linewidth=0.3, which="both")
axes[2].tick_params(axis='y', labelsize=size_ticks)
axes[2].tick_params(axis='x', labelsize=size_ticks_x)
#vals = [0,2000,4000,6000,8000,10000]
#axes[2].set_yticks(vals)
#axes[2].set_yticklabels([r'$0$',r'$2 . 10^{3}$',r'$4 . 10^{3}$', r'$6 . 10^{3}$', r'$8 . 10^{3}$', r'$10 . 10^{3}$'], fontsize=25)
axes[2].legend(loc='best', fontsize=26)
plt.tight_layout()
plt.savefig('opsnum_H6Family.pdf', bbox_inches='tight')
plt.show()