#cd /home/pdi_4/Documents/Documentos/unitr
#source ~/anaconda3/etc/profile.d/conda.sh
#conda activate unitr

export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export UNITR_THREE_NN_CHUNK=64

python tools/train.py \
  --cfg_file tools/cfgs/custom_models/bev_record_unitr.yaml \
  --batch_size 1 \
  --workers 0 \
  --epochs 1 \
  --extra_tag sanity_e1 \
  --num_epochs_to_eval 0 \
  --max_waiting_mins 0 \
  --skip_eval
