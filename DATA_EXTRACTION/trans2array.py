import numpy as np

OUTPUTFILE = 'H6Ring.txt'
INPUTFILE = 'data.txt'
ARRAY_NAMES = ['R_val','E_DFold_FCI', 'E_HF','E_ADAPT', 'E_OBMP2', 'E_OBDF_ADAPT_VQE'] 

# Định dạng số thập phân khi xuất ra (ví dụ: .8f là 8 chữ số sau dấu phẩy)
NUM_FORMAT = "%.8f"
# ---------------------------------

try:
    # 1. Đọc toàn bộ dữ liệu từ file txt (tự động nhận diện cột dựa trên khoảng trắng/tab)
    # unpack=True sẽ chuyển dữ liệu thành danh sách các cột thay vì các hàng
    data_columns = np.loadtxt(INPUTFILE, unpack=True)

    # Trường hợp file chỉ có 1 cột, numpy trả về mảng 1D, ta cần đưa về mảng 2D để duyệt
    if len(data_columns.shape) == 1:
        data_columns = [data_columns]

    # 2. Mở file output để ghi
    with open(OUTPUTFILE, 'w') as f:
        # Duyệt qua từng cột và tên mảng tương ứng
        for i, col_data in enumerate(data_columns):
            # Lấy tên mảng từ danh sách ARRAY_NAMES, nếu thiếu tên thì dùng tên mặc định
            name = ARRAY_NAMES[i] if i < len(ARRAY_NAMES) else f"ARRAY_{i}"
            
            # Chuyển dữ liệu cột thành chuỗi, cách nhau bởi dấu phẩy
            data_string = ", ".join([NUM_FORMAT % val for val in col_data])
            
            # Ghi vào file theo định dạng np.array([ ... ])
            f.write(f"{name} = np.array([{data_string}])\n\n")

    print(f"Hoàn thành! Đã xuất {len(data_columns)} cột vào file {OUTPUTFILE}")

except Exception as e:
    print(f"Lỗi: {e}")