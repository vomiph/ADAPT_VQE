from matplotlib import ticker
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    df = pd.read_csv('Plot.txt', sep=r'\s+', comment='#', header = None)
    print("Dữ liệu đã đọc:")
    print(df)
except FileNotFoundError:
    print("Lỗi: Không tìm thấy tệp")
    exit()


iterAdapt1 = df.iloc[79:200, 0]
iterModify1 = df.iloc[79:186, 0]
iterRefill11 = df.iloc[79:200, 0]
iterRefill21 = df.iloc[79:200, 0]
iterRefill31 = df.iloc[79:200, 0]
iterRefill41 = df.iloc[79:200, 0]
iterRenew1 = df.iloc[79:200, 0]
iterthreshold1 = df.iloc[79:200, 0]

fci1 = df.iloc[79:200, 1]
fcii1 = df.iloc[79:186, 1]
adaptNorm1 = df.iloc[79:200, 3]
adaptEne1 = df.iloc[79:200, 2]
modifyNorm1 = df.iloc[79:186, 5]
modifyEne1 = df.iloc[79:186, 4]
refill02Norm1 = df.iloc[79:200, 7]
refill02Ene1 = df.iloc[79:200, 6]
refill03Norm1 = df.iloc[79:200, 9]
refill03Ene1 = df.iloc[79:200, 8]
refill025Norm1 = df.iloc[79:200, 11]
refill025Ene1 = df.iloc[79:200, 10]
refill022Norm1 = df.iloc[79:200, 13]
refill022Ene1 = df.iloc[79:200, 12]
renew022Norm1 = df.iloc[79:200, 15]
renew022Ene1 = df.iloc[79:200, 14]

iterAdapt2 = df.iloc[79:200, 16]
iterModify2 = df.iloc[79:183, 16]
iterRefill12 = df.iloc[79:200, 16]
iterRefill22 = df.iloc[79:200, 16]
iterRefill32 = df.iloc[79:200, 16]
iterRefill42 = df.iloc[79:200, 16]
iterRenew2 = df.iloc[79:200, 16]
iterthreshold2 = df.iloc[79:200, 16]

fci2 = df.iloc[79:200, 17]
fcii2 = df.iloc[79:183, 17]
adaptNorm2 = df.iloc[79:200, 19]
adaptEne2 = df.iloc[79:200, 18]
modifyNorm2 = df.iloc[79:183, 21]
modifyEne2 = df.iloc[79:183, 20]
refill02Norm2 = df.iloc[79:200, 23]
refill02Ene2 = df.iloc[79:200, 22]
refill03Norm2 = df.iloc[79:200, 25]
refill03Ene2 = df.iloc[79:200, 24]
refill025Norm2 = df.iloc[79:200, 27]
refill025Ene2 = df.iloc[79:200, 26]
refill022Norm2 = df.iloc[79:200, 29]
refill022Ene2 = df.iloc[79:200, 28]
renew022Norm2 = df.iloc[79:200, 31]
renew022Ene2 = df.iloc[79:200, 30]
                        
iterAdapt3 = df.iloc[79:200, 32]
iterModify3 = df.iloc[79:200, 32]
iterRefill13 = df.iloc[79:200, 32]
iterRefill23 = df.iloc[79:200, 32]
iterRefill33 = df.iloc[79:200, 32]
iterRefill43 = df.iloc[79:200, 32]
iterRenew3 = df.iloc[79:200, 32]
iterthreshold3 = df.iloc[79:200, 32]

fci3 = df.iloc[79:200, 33]
fcii3 = df.iloc[79:200, 33]
adaptNorm3 = df.iloc[79:200, 35]
adaptEne3 = df.iloc[79:200, 34]
modifyNorm3 = df.iloc[79:200, 37]
modifyEne3 = df.iloc[79:200, 36]
refill02Norm3 = df.iloc[79:200, 39]
refill02Ene3 = df.iloc[79:200, 38]
refill03Norm3 = df.iloc[79:200, 41]
refill03Ene3 = df.iloc[79:200, 40]
refill025Norm3 = df.iloc[79:200, 43]
refill025Ene3 = df.iloc[79:200, 42]
refill022Norm3 = df.iloc[79:200, 45]
refill022Ene3 = df.iloc[79:200, 44]
renew022Norm3 = df.iloc[79:200, 47]
renew022Ene3 = df.iloc[79:200, 46]

thresholdNorm1 = []
thresholdNorm2 = []
thresholdNorm3 = []
for i in range(len(iterthreshold1)):
    thresholdNorm1.append(0.0001)
    thresholdNorm2.append(0.0001)
    thresholdNorm3.append(0.0001)



fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(20, 10))

a = 1
r = 2.55
if a == 1:
    axes[0].plot(iterAdapt1, adaptNorm1,  label='Original ADAPT-VQE', color='cyan', marker = 's', markersize=5) 
    axes[0].plot(iterModify1, modifyNorm1, label=r'Elimination without Refill', color='blue', marker='o', markersize=3)
    axes[0].plot(iterRefill11, refill02Norm1, label=r'Elimination + Restoration ($\phi = 20\%$)', color='orange', marker='o', markersize=5)
    axes[0].plot(iterRefill41, refill022Norm1, label=r'Elimination + Restoration ($\phi = 22\%$)', color='brown', marker='x', markersize=3)
    axes[0].plot(iterRefill31, refill025Norm1, label=r'Elimination + Restoration ($\phi = 25\%$)', color='purple', marker='^', markersize=3)
    #axes[0].plot(iterRefill21, refill03Norm1, label=r'Elimination + Restoration ($\phi = 30\%$)', color='red', marker='d', markersize=3)
    #axes[0].plot(iterRenew1, renew022Norm1, label=r'Elimination + Renew ($\phi = 22\%$)', color='black', marker='*', markersize=3)
    axes[0].plot(iterthreshold1, thresholdNorm1, label='_nolegend_', color='green',  linewidth = 3)

    vals = [1e-4, 3e-4, 5e-4, 7e-4, 9e-4, 1.1e-3]
    axes[0].set_yticks(vals)
    labels = [r'$1 \times 10^{-4}$', r'$3 \times 10^{-4}$', 
                            r'$5 \times 10^{-4}$', r'$7 \times 10^{-4}$', r'$9 \times 10^{-4}$', r'$1.1 \times 10^{-3}$']
    
    vals_x0 = [80, 120, 160, 200]
    axes[0].set_xticks(vals_x0)
    labels_x0 = [r'$80$', r'$120$', r'$160$', r'$200$']
    #axes[0].set_xticks(fontsize=25)
    #lt.yticks(fontsize=15)
    axes[0].set_yticks(ticks=vals, labels=labels,fontsize=25)
    axes[0].set_xticks(ticks=vals_x0, labels=labels_x0 ,fontsize=25)
    axes[0].tick_params(axis='x', labelsize=25)
    axes[0].set_ylabel('Norm Value', fontsize=30,labelpad=-20)
    axes[0].grid(True, which='both', linestyle=':', alpha=0.5)
    axes[0].legend(loc='best', fontsize=18)


    axes[1].plot(iterAdapt2, adaptNorm2,  label=r'Original ADAPT-VQE', color='cyan', marker = 's', markersize=5) 
    axes[1].plot(iterModify2, modifyNorm2, label=r'Elimination without Restoration', color='blue', marker='o', markersize=3)
    axes[1].plot(iterRefill12, refill02Norm2, label=r'Elimination + Restoration ($\phi = 20\%$)', color='orange', marker='o', markersize=5)
    axes[1].plot(iterRefill42, refill022Norm2, label=r'Elimination + Restoration ($\phi = 22\%$)', color='brown', marker='x', markersize=3)
    axes[1].plot(iterRefill32, refill025Norm2, label=r'Elimination + Restoration ($\phi = 25\%$)', color='purple', marker='^', markersize=3)
    #axes[1].plot(iterRefill22, refill03Norm2, label=r'Elimination + Restoration ($\phi = 30\%$)', color='red', marker='d', markersize=3)
    #axes[1].plot(iterRenew2, renew022Norm2, label=r'Elimination + Restoration ($\phi = 22\%$)', color='black', marker='*', markersize=3)
    axes[1].plot(iterthreshold2, thresholdNorm2, label='_nolegend_', color='green',  linewidth = 3)
    axes[1].grid(True, which='both', linestyle=':', alpha=0.5)

    vals_x1 = [80, 120, 160, 200]
    axes[1].set_xticks(vals_x1)
    labels_x1 = [r'$80$', r'$120$', r'$160$', r'$200$']
    axes[1].set_xticks(ticks=vals_x1, labels=labels_x1 ,fontsize=25)

    vals1 = [1e-4, 3e-4, 5e-4, 7e-4, 9e-4, 1.1e-3]
    axes[1].set_yticks(vals1)
    labels = [r'$1 \times 10^{-4}$', r'$3 \times 10^{-4}$', 
                            r'$5 \times 10^{-4}$', r'$7 \times 10^{-4}$', r'$9 \times 10^{-4}$', r'$1.1 \times 10^{-3}$']
    axes[1].set_yticklabels([])
    axes[1].tick_params(axis='x', labelsize=25)
    #axes[1].yticks(ticks=vals, labels=labels,fontsize=25)
    axes[1].set_xlabel('Iteration', fontsize=30)
    #axes[1].set_ylabel('Norm Value', fontsize=30,labelpad=-20)
    axes[1].grid(True, which='both', linestyle=':', alpha=0.5)
    

    axes[2].plot(iterAdapt3, adaptNorm3,  label=r'Original ADAPT-VQE', color='cyan', marker = 's', markersize=5) 
    axes[2].plot(iterModify3, modifyNorm3, label=r'Elimination without Restoration', color='blue', marker='o', markersize=3)
    axes[2].plot(iterRefill13, refill02Norm3, label=r'Elimination + Restoration ($\phi = 20\%$)', color='orange', marker='o', markersize=5)
    axes[2].plot(iterRefill43, refill022Norm3, label=r'Elimination + Restoration ($\phi = 22\%$)', color='brown', marker='x', markersize=3)
    axes[2].plot(iterRefill33, refill025Norm3, label=r'Elimination + Restoration ($\phi = 25\%$)', color='purple', marker='^', markersize=3)
    #axes[2].plot(iterRefill23, refill03Norm3, label=r'Elimination + Restoration ($\phi = 30\%$)', color='red', marker='d', markersize=3)
    #axes[2].plot(iterRenew3, renew022Norm3, label=r'Elimination + Restoration ($\phi = 22\%$)', color='black', marker='*', markersize=3)
    axes[2].plot(iterthreshold3, thresholdNorm3, label=r'_nolegend_', color='green',  linewidth = 3)
    vals_x2 = [80, 120, 160, 200]
    axes[2].set_xticks(vals_x2)
    labels_x2 = [r'$80$', r'$120$', r'$160$', r'$200$']
    axes[2].set_xticks(ticks=vals_x2, labels=labels_x2 ,fontsize=25)
    axes[2].grid(True, which='both', linestyle=':', alpha=0.5)

    vals2 = [1e-4, 3e-4, 5e-4, 7e-4, 9e-4, 1.1e-3]
    axes[2].set_yticks(vals2)
    labels = [r'$1 \times 10^{-4}$', r'$3 \times 10^{-4}$', 
                            r'$5 \times 10^{-4}$', r'$7 \times 10^{-4}$', r'$9 \times 10^{-4}$', r'$1.1 \times 10^{-3}$']
    axes[2].set_yticklabels([])
    axes[2].tick_params(axis='x', labelsize=25)
    #lt.yticks(fontsize=15)
    #axes[2].yticks(ticks=vals, labels=labels,fontsize=25)
    #axes[2].set_xlabel('Iteration', fontsize=30)
    #axes[2].set_ylabel('Norm Value', fontsize=30,labelpad=-20)
    axes[2].grid(True, which='both', linestyle=':', alpha=0.5)
    plt.tight_layout()  
    plt.savefig(f'NormRefill_H6Chain_r225_255_285.pdf', bbox_inches='tight')
    plt.show()
else:
    pass
    '''
    plt.plot(iterAdapt, adaptEne + 2.950441454,  label='Original ADAPT-VQE', color='cyan', marker = 's', markersize=5) 
    plt.plot(iterModify, modifyEne + 2.950441454, label='Elimination without Refill', color='blue', marker='o', markersize=3)
    plt.plot(iterRefill1, refill02Ene + 2.950441454, label='Elimination with Refill (20%)', color='orange', marker='o', markersize=5)
    plt.plot(iterRefill4, refill022Ene + 2.950441454, label='Elimination with Refill (22%)', color='brown', marker='x', markersize=3)
    plt.plot(iterRefill3, refill025Ene + 2.950441454, label='Elimination with Refill (25%)', color='purple', marker='^', markersize=3)
    #plt.plot(iterRefill2, refill03Ene + 2.950441454, label='Elimination with Refill (30%)', color='red', marker='d', markersize=3)
    plt.plot(iterRenew, renew022Ene + 2.950441454, label='Elimination with Renew (22%)', color='black', marker='*', markersize=3)
 
    vals = [0, 0.7e-5, 1.4e-5, 2.1e-5, 2.8e-5, 3.5e-5]
    plt.yticks(vals)
    labels = [r'$0$', r'$0.7 \times 10^{-5}$', 
                            r'$1.4 \times 10^{-5}$', r'$2.1 \times 10^{-5}$', r'$2.8 \times 10^{-5}$', r'$3.5 \times 10^{-5}$']

    

    plt.xticks(fontsize=25)
    plt.yticks(ticks=vals, labels=labels,fontsize=25)
    #plt.yticks(fontsize=15)
    plt.xlabel('Iteration', fontsize=30)
    plt.ylabel('E - $E_{min}$', fontsize=30)
    plt.grid(True, which='both', linestyle=':', alpha=0.5)
    plt.legend(loc='best', fontsize=25)
    plt.savefig(f'EneRefill_H6Chain_r{r:.2f}.pdf', bbox_inches='tight')
    plt.show()
    '''
    