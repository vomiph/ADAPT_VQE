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
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(25, 10))
size_ticks = 25
linewidth=1.25

axes[0].plot(r, rt_adapt1, color="green",marker='s', markersize=5,label='Without cutting operators', linewidth=linewidth)
axes[0].plot(r, rt_adaptcut1,linestyle=(1.5, (3, 1.5)),  color='blue',marker='s', markersize=5, label='With cutting operators', linewidth=linewidth)
#axes[0].plot([], [], ' ', label='H6 Chain')
axes[0].set_ylabel('Runtime (seconds)',fontsize = 30, labelpad=15)
axes[0].grid(True, linewidth=0.3, which="both")
axes[0].tick_params(axis='both', labelsize=size_ticks)
axes[0].legend(loc='upper left', fontsize=22)
#axes[0].legend(loc='best', fontsize=20,frameon=False)
#bbox_to_anchor = (0.35, 0.15)
line1, = axes[1].plot(r, rt_adapt2,linestyle=(1.5, (3, 1.5)),  color='green', marker='s', markersize=5, linewidth=linewidth)
line2, = axes[1].plot(r,  rt_adaptcut2,  color='blue', markevery=1, marker='s', markersize=5, linewidth=linewidth)
axes[1].set_xlabel('r(\u00c5)',fontsize = 30, labelpad=15)
#line, = axes[1].plot([], [], ' ', label='H6 Ring')
axes[1].grid(True ,linewidth=0.3, which="both")
axes[1].tick_params(axis='both', labelsize=size_ticks)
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



axes[2].plot(r, rt_adapt3, linestyle=(1.5, (3, 1.5)), color='green',marker='s', markersize=5, linewidth=linewidth)
axes[2].plot(r, rt_adaptcut3, color='blue', markevery=1,marker='s',markersize=5, linewidth=linewidth)
#axes[2].plot([], [], ' ', label='H6 Lattice')
axes[2].grid(True, linewidth=0.3, which="both")
axes[2].tick_params(axis='both', labelsize=size_ticks)

#axes[2].legend(loc='best', fontsize=20,frameon=False)

plt.savefig('runtime_plot_H6Family_fer_cut.pdf', bbox_inches='tight')
plt.show()