#!/usr/bin/env bash
CUDA_VISIBLE_DEVICES=3 nohup python3 -u yr2_run_ori.py \
  --gamma 0.5 --T 2.0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/3style_meta.txt \
  --output_path /PROJECT/0325120118_A/yr_0226_3style \
  --cnt_dir cnt_3style \
  --sty_dir sty/nsty \
  > yr_3style.log 2>&1 &

CUDA_VISIBLE_DEVICES=4 nohup python3 -u yr2_run_ori.py \
  --gamma 0.5 --T 2.0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/4style_meta.txt \
  --output_path /PROJECT/0325120118_A/yr_0226_4style \
  --cnt_dir cnt_4style \
  --sty_dir sty/nsty \
  > yr_4style.log 2>&1 &

CUDA_VISIBLE_DEVICES=5 nohup python3 -u yr2_run_ori.py \
  --gamma 0.5 --T 2.0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/5style_meta.txt \
  --output_path /PROJECT/0325120118_A/yr_0226_5style \
  --cnt_dir cnt_5style \
  --sty_dir sty/nsty \
  > yr_5style.log 2>&1 &