#!/bin/bash

#SBATCH --job-name=H2O_NOcustom_AdaptDF_05_14                                             ### Job name
#SBATCH --output=/data/vmphuoc/VQE/H2O_DF_NO/H2O_NOcustom_AdaptDF_r05_14_AS23456714_norm1e-4_grad1e-5_output.out  ### Standard output file
#SBATCH --output=/data/vmphuoc/VQE/H2O_DF_NO/H2O_NOcustom_AdaptDF_r05_14_AS23456714_norm1e-4_grad1e-5_error.err    ### Standard error file
#SBATCH --partition=normal                                                              ### queue
#SBATCH --nodes=1                                                                     ### Number of nodes
#SBATCH --ntasks=1                                                                      ### Number of tasks per node
#SBATCH --cpus-per-task=4                                                               ### Number of CPU cores per task
#SBATCH --mem-per-cpu=5000

start=$(date +%s)
# input-file/code trong du?ng d?n /home
INPUT_FILE="/home/vmphuoc/VQE/ADAPTVQE_Downfold_NO_custom.py"

# Ghi output tr?c ti?p ra /data
OUTPUT_DIR="/data/vmphuoc/VQE/H2O_DF_NO/$SLURM_JOB_ID"
mkdir -p "$OUTPUT_DIR"
OUTPUT_FILE="$OUTPUT_DIR/NOcustom_AdaptDF_r05_14_AS23456714_norm1e-4_grad1e-5_result.txt"

# ====================================================================#
# LUU Ý: 2 DÒNG COMMAND NÀY LÀ B?T BU?C PH?I CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

# Load các Module nhu bình thu?ng
module load python3.10
source ~/venvs3.10/bin/activate

export PYTHONPATH="${PYTHONPATH}:/share/installs/pyCMF"
# Kh?p s? lu?ng tính toán v?i s? core dã request ? trên
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Compile/run code
python "$INPUT_FILE" > "$OUTPUT_FILE"

echo "Job hoàn t?t."
echo "Output dã du?c ghi tr?c ti?p vào: $OUTPUT_FILE"

# K?t thúc d?m gi?
end=$(date +%s)

runtime=$((end - start))

hours=$((runtime / 3600))
minutes=$(((runtime % 3600) / 60))
seconds=$((runtime % 60))

printf "Th?i gian ch?y: %02d:%02d:%02d (gi?:phút:giây)\n" $hours $minutes $seconds