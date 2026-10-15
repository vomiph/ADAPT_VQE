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
opsnum1 = df.iloc[:, 5]
opsnumcut1 = df.iloc[:, 6]
opsnum2 = df.iloc[:, 7]
opsnumcut2 = df.iloc[:, 8]
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(15, 15))
size_ticks = 25
linewidth=1.25

axes[0,0].plot(r, opsnum1 , color="green",marker='s', markersize=5, linewidth=linewidth)
axes[0,0].plot(r, opsnumcut1,linestyle=(1.5, (3, 1.5)), color='blue',marker='s', markersize=5, linewidth=linewidth)
axes[0,0].set_ylabel('Number of operators \n in ansatz',fontsize = 30, labelpad=15)
axes[0,0].grid(True, linewidth=0.3, which="both")
grid_locations = np.linspace(0.5, 3.0, 6)
axes[0,0].set_xticks(grid_locations)
axes[0,0].tick_params(axis='x', which='both', bottom=False, labelbottom=False)
axes[0,0].tick_params(axis='both', labelsize=size_ticks)

axes[0,1].plot(r, opsnum2,linestyle=(1.5, (3, 1.5)), label = 'Without cutting operators',  color='green',  marker='s', markersize=5, linewidth=linewidth)
axes[0,1].plot(r, opsnumcut2,  color='blue',label = 'With cutting operators', markevery=1, marker='s', markersize=5, linewidth=linewidth)
axes[0,1].grid(True ,linewidth=0.3, which="both")
axes[0,1].tick_params(axis='both', labelsize=size_ticks)
grid_locations = np.linspace(0.5, 3.0, 6)
axes[0,1].set_xticks(grid_locations)
axes[0,1].tick_params(axis='x', which='both', bottom=False, labelbottom=False)
axes[0,1].legend(loc='best', fontsize=22)

axes[1,0].plot(r, rt_adapt1, color="green",marker='s', markersize=5, linewidth=linewidth)
axes[1,0].plot(r, rt_adaptcut1,linestyle=(1.5, (3, 1.5)), color='blue',marker='s', markersize=5, linewidth=linewidth)
axes[1,0].set_ylabel('Computational time \n(seconds)',fontsize = 30, labelpad=15)
axes[1,0].grid(True, linewidth=0.3, which="both")
axes[1,0].set_xlabel('r(\u00c5)',fontsize = 30, labelpad=15)
vals = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
axes[1,0].set_xticks(vals)
axes[1,0].set_xticklabels([r'$0.5$', r'$1.0$', r'$1.5$', r'$2.0$', r'$2.5$', r'$3.0$'], fontsize=25)
axes[1,0].tick_params(axis='both', labelsize=size_ticks)

axes[1,1].plot(r, rt_adapt2, color="green",marker='s', markersize=5, linewidth=linewidth)
axes[1,1].plot(r, rt_adaptcut2,linestyle=(1.5, (3, 1.5)), color='blue',marker='s', markersize=5, linewidth=linewidth)
axes[1,1].grid(True, linewidth=0.3, which="both")
axes[1,1].tick_params(axis='both', labelsize=size_ticks)
vals = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
axes[1,1].set_xticks(vals)
axes[1,1].set_xticklabels([r'$0.5$', r'$1.0$', r'$1.5$', r'$2.0$', r'$2.5$', r'$3.0$'], fontsize=25)
axes[1,1].set_xlabel('r(\u00c5)',fontsize = 30, labelpad=15)

plt.tight_layout(h_pad=0.8)
plt.savefig('runtime_opsnum_H2H4_fer_cut.pdf', bbox_inches='tight')
plt.show()