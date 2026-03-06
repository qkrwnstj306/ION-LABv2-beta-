# 512 512
CUDA_VISIBLE_DEVICES=0 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/ar/yr_0505_512_512 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_512_512.log 2>&1 &

# 512 768
CUDA_VISIBLE_DEVICES=0 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 512 --W 768 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/ar/yr_0505_512_768 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_512_768.log 2>&1 &

# 512 1024
CUDA_VISIBLE_DEVICES=1 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 512 --W 1024 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/ar/yr_0505_512_1024 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_512_1024.log 2>&1 &
