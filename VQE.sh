#!/bin/bash

#SBATCH --job-name=test   ### Job name
#SBATCH --output=/data/vmphuoc/VQE/H4/H4_VQE_r04_30_ccpvdz_output.out          ### Standard output file
#SBATCH --output=/data/vmphuoc/VQE/H4/H4_VQE_r04_30_ccpvdz_error.err             ### Standard error file
#SBATCH --partition=normal             ### queue
#SBATCH --nodes=1                     ### Number of nodes
#SBATCH --ntasks=1                    ### Number of tasks per node
#SBATCH --cpus-per-task=2            ### Number of CPU cores per task
#SBATCH --mem-per-cpu=5000

start=$(date +%s)
# input-file/code trong du?ng d?n /home
INPUT_FILE="/home/vmphuoc/VQE/VQE.py"
# Ghi output tr?c ti?p ra /data
OUTPUT_DIR="/data/vmphuoc/VQE/H4/$SLURM_JOB_ID"
mkdir -p $OUTPUT_DIR
OUTPUT_FILE="$OUTPUT_DIR/H4_VQE_r04_30_ccpvdz_result.txt"

# ====================================================================#
# LUU Ý: 2 DÒNG COMMAND NÀY LÀ B?T BU?C PH?I CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

#Load các Module nhu bình thu?ng

module load python3.10
source ~/venvs3.10/bin/activate

export PYTHONPATH="$PYTHONPATH":/share/installs/pyCMF
export OMP_NUM_THREADS=3

#Compile/run code
python $INPUT_FILE > $OUTPUT_FILE

echo "Job hoàn t?t."
echo "Output dã du?c ghi tr?c ti?p vào: $OUTPUT_FILE"

#Ket thuc dem gio
end=$(date +%s)

runtime=$((end - start))

hours=$((runtime / 3600))
minutes=$(((runtime % 3600) / 60))
seconds=$((runtime % 60))

printf "Th?i gian: %02d:%02d:%02d (gi?:phút:giây)\n" $hours $minutes $seconds
