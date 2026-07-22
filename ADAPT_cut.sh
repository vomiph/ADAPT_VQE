#!/bin/bash

#SBATCH --job-name=H6_ADAPTCUT_6o_ccpvdz  ### Job name
#SBATCH --output=/data/vmphuoc/VQE/H6/H6_ADAPTCUT_6o_27_30_output.out          ### Standard output file
#SBATCH --output=/data/vmphuoc/VQE/H6/H6_ADAPTCUT_6o_27_30_error.err             ### Standard error file
#SBATCH --partition=normal             ### queue
#SBATCH --nodes=1                     ### Number of nodes
#SBATCH --ntasks=1                    ### Number of tasks per node
#SBATCH --cpus-per-task=10            ### Number of CPU cores per task
#SBATCH --mem-per-cpu=5000

start=$(date +%s)
# input-file/code trong du?ng d?n /home
INPUT_FILE="/home/vmphuoc/VQE/ADAPT_main_cut.py"
# Ghi output tr?c ti?p ra /data
OUTPUT_DIR="/data/vmphuoc/VQE/H6/$SLURM_JOB_ID"
mkdir -p $OUTPUT_DIR
OUTPUT_FILE="$OUTPUT_DIR/H6_ADAPTCUT_6o_27_30_result.txt"

# ====================================================================#
# LUU Ý: 2 DÒNG COMMAND NÀY LÀ B?T BU?C PH?I CÓ TRONG FILE SUBMIT JOB
# ====================================================================#
export JOB_SCRATCH_PATH="/scratch/$SLURM_JOB_ID"
export TMPDIR="$JOB_SCRATCH_PATH"
# ====================================================================#

#Load các Module nhu bình thu?ng

module load python3.9
source ~/venvs3.9/bin/activate

export PYTHONPATH="$PYTHONPATH":/share/installs/pyCMF
export OMP_NUM_THREADS=6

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