# 512 512
CUDA_VISIBLE_DEVICES=0 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_512_512 \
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
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_512_768 \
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
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_512_1024 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_512_1024.log 2>&1 &

# 768 512
CUDA_VISIBLE_DEVICES=2 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 768 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_768_512 \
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
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_768_768 \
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
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_768_1024 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_768_1024.log 2>&1 &

# 1024 512
CUDA_VISIBLE_DEVICES=5 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 1024 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_1024_512 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_1024_512.log 2>&1 &

# 1024 768
CUDA_VISIBLE_DEVICES=6 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 1024 --W 768 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/ar_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_1024_768 \
  --seed 22 \
  --cnt_dir cnt_ar \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_1024_768.log 2>&1 &

# 1024 1024 *2style임
CUDA_VISIBLE_DEVICES=7 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 1024 --W 1024 \
  --output_path /PROJECT/0325120118_A/ours/yr_0306_ar_0.9_0.2_polyfit_after/yr_0306_1024_1024 \
  --seed 22 \
  --cnt_dir cnt_ar_1024 \
  --sty_dir sty/arsty \
  > exp_log/yr_0305_ar_1024_1024.log 2>&1 &