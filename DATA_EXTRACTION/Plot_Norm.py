import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header=None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()

r = df.iloc[0:, 0]
fci = df.iloc[0:, 1]
adapt =  df.iloc[0:, 2]
norm_adapt = df.iloc[0:, 3]
modi = df.iloc[0:, 4]
norm_modi = df.iloc[0:, 5]

threshold = []
for i in range(len(r)):
    threshold.append(1e-4)

molecule = 'N2'
bondlength = 265
fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(19,19))
linewidth = 3
E_final = modi[len(modi)-1]
grid_locations_x  = np.linspace(r[0], r[len(r)-1], 6)
axes[0].plot(r, norm_adapt, label='HF', color='blue', linestyle='--', marker = 's', markersize=19, linewidth = linewidth) 
axes[0].plot(r, norm_modi, label='ROBMP2', color='orange', linestyle='--', marker='o', markersize=15, linewidth = 2) 
axes[0].plot(r, threshold, color='green', linestyle='-', markersize=10, linewidth = 5)
axes[0].grid(True, which='both', linestyle=':', alpha=0.5)
axes[0].set_ylabel('Norm Value', labelpad= 20, fontsize=55)
axes[0].set_xticks([])
axes[0].set_xticks(grid_locations_x)
axes[0].legend(loc='best', fontsize=50)
axes[0].tick_params(axis='y',which='major', labelsize=40, width=2, length=10) 
#[0].set_ylim(0, 0.008)
#axes[0].tick_params(axis='x',which='both', bottom = False,top = False, labelbottom=False) 
#axes[0].tick_params(axis='y',which='major', labelsize=40, width=2, length=10)                                          
#handles0, labels0 = axes[0].get_legend_handles_labels()
'''
vals0 = [0, 0.002, 0.004, 0.006, 0.008]
axes[0].set_yticks(vals0)
axes[0].set_yticklabels([r'$0$', r'$0.002$', r'$0.004$', r'$0.006$', r'$0.008$'], fontsize=40) 
'''
axes[1].plot(r, adapt - E_final, label='Without cutting operators', color='blue', linestyle='--', marker = 's', markersize=19, linewidth = linewidth)
axes[1].plot(r, modi - E_final, label='With cutting operators', color='orange', linestyle='--', marker = 'o', markersize=15, linewidth = 2)
axes[1].grid(True, which='both', linestyle=':', alpha=0.5)
axes[1].set_ylabel('$\Delta$E (Hartree)', fontsize=55, labelpad = 20)
axes[1].tick_params(axis='x',which='major', labelsize=40, width=2, length=10)        
axes[1].tick_params(axis='y',which='major', labelsize=40, width=2, length=10) 
#axes[1].legend(handles0, labels0, loc='best', fontsize=50)
#axes[1].legend(handles0, labels0, loc='best', fontsize=50)
#axes[1].set_ylim(0, 0.008)
#vals1 = [0, 0.002, 0.004, 0.006, 0.008]
#axes[1].set_yticks(vals1)
#axes[1].set_yticklabels([r'$0$', r'$0.002$', r'$0.004$', r'$0.006$', r'$0.008$'], fontsize=40) 

axes[1].set_xlabel('Iteration', fontsize=50)

axes[1].set_xticks(grid_locations_x)
plt.tight_layout()
plt.xlabel('Iteration', fontsize=50)

plt.savefig(f'Compare_NormDiff_{molecule}_HFvsROBMP2_r{bondlength:.0f}_zoomm.pdf', bbox_inches='tight')
#plt.savefig('Norm_H6Chain_r25_fer_cut.pdf', bbox_inches='tight')
plt.show()