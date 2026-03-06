# 0.9 0.2 polyfit after
# 3style
CUDA_VISIBLE_DEVICES=3 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/3style_meta.txt \
  --output_path /PROJECT/0325120118_A/ours/yr_0307_3style_0.9_0.2_polyfit_after \
  --cnt_dir cnt_3style \
  --sty_dir sty/nsty \
  > yr_3style.log 2>&1 &