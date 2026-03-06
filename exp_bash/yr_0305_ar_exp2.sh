# 768 512
CUDA_VISIBLE_DEVICES=2 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 768 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/ar/yr_0505_768_512 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_768_512.log 2>&1 &

# 768 768
CUDA_VISIBLE_DEVICES=3 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 768 --W 768 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/ar/yr_0505_768_768 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_768_768.log 2>&1 &

# 768 1024
CUDA_VISIBLE_DEVICES=4 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 768 --W 1024 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/ar/yr_0505_768_1024 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_768_1024.log 2>&1 &