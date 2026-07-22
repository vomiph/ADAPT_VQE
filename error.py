import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


FILE_1 = 'H2_energy.txt'
FILE_2 = 'H2_energy_fci.txt'
OUTPUT_FILE = 'H2_error.txt'

def Error_Cal():
    print(f"Bắt đầu tính sai số từ 2 file {FILE_1} và {FILE_2}")
    
    data_list = []
    
    try:
        with open(FILE_1, 'r', encoding='utf-8') as f1, \
             open(FILE_2, 'r', encoding='utf-8') as f2:
            
            lines_1 = f1.readlines()
            lines_2 = f2.readlines()

            min_lines = min(len(lines_1), len(lines_2)) #Lấy số dòng nhỏ hơn trong 2 file để tránh lỗi NoValueError

            for i in range(min_lines):
                line1 = lines_1[i].strip()
                line2 = lines_2[i].strip()
                
                if not line1 or not line2:
                    continue # Bỏ qua dòng trống 

                try:
                    col1 = line1.split()
                    col2 = line2.split()
                    
                    if len(col1) != 2 or len(col2) != 2:
                        print(f"Cảnh báo: Bỏ qua dòng {i+1} do thiếu cột dữ liệu.")
                        continue

                    # X là giá trị ở cột 1 của file thứ nhất (giả sử X là như nhau)
                    x_value = float(col1[0]) 
                    # Y1 là giá trị ở cột 2 của file thứ nhất
                    y1_value = float(col1[1])
                    # Y2 là giá trị ở cột 2 của file thứ hai
                    y2_value = float(col2[1])
                    
                    error = abs(y1_value - y2_value)
                    data_list.append(f"{x_value:^15.15f} {error:^15.15e}") 

                except ValueError:
                    print(f"Lỗi: Không thể chuyển đổi dữ liệu sang số tại dòng {i+1}. Bỏ qua dòng này.")
                except IndexError:
                    print(f"Lỗi: Lỗi truy cập cột tại dòng {i+1}. Bỏ qua dòng này.")

        if data_list:
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as outfile:
                outfile.write('\n'.join(data_list) + '\n')
    
            print(f" Đã tính xong {len(data_list)} giá trị sai số vào file '{OUTPUT_FILE}'.")
        else:
            print("Không có dữ liệu hợp lệ nào được tính toán.")

    except FileNotFoundError as e:
        print(f"Lỗi: Không tìm thấy file")

def Error_plotting(OUTPUT_FILE):
    print(f"Bắt đầu vẽ đồ thị từ file '{OUTPUT_FILE}'...")
    
    try:
        x_values, error_values = np.loadtxt(
        OUTPUT_FILE, 
        unpack=True, 
    )
        
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file dữ liệu '{OUTPUT_FILE}'. Không thể vẽ đồ thị.")
        return
    except pd.errors.EmptyDataError:
        print(f"Lỗi: File '{OUTPUT_FILE}' rỗng hoặc không có dữ liệu hợp lệ. Không thể vẽ đồ thị.")
        return
    
    plt.figure(1, figsize=(10, 6))
    plt.plot(x_values,error_values, color='green', linestyle='solid', linewidth=2)
    plt.title('Sai số năng lượng theo khoảng cách giữa 2 nguyên tử kế cận')
    plt.xlabel('Distance (Angstrom)')
    plt.ylabel('Error (Hartree)')
    plt.grid(True)
    plt.savefig('H2_error.png')
    plt.show()

if __name__ == "__main__":
    Error_Cal()
    Error_plotting(OUTPUT_FILE)