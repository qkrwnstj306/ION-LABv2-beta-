# #!/usr/bin/env bash


CUDA_VISIBLE_DEVICES=4 nohup python3 -u yr2_run_ori.py \
  --gamma 0.5 --T 2.0 --ratio 0.3 \
  --H 512 --W 512 \
  --pi_style_total 0.9 \
  --meta_file /PROJECT/0325120118_A/dataset/nstyle_metafile/4style_meta.txt \
  --output_path /PROJECT/0325120118_A/yr_0226_4style \
  --cnt_dir cnt_4style \
  --sty_dir sty/nsty \
  > yr_4style.log 2>&1 &



# #!/usr/bin/env bash
# CUDA_VISIBLE_DEVICES=1 nohup python3 -u gpo.py \
#   --sty /PROJECT/0325120118_A/dataset/sty/extra \
#   --H 1024 --W 1024 \
#   > yr_test.log 2>&1 &

# CUDA_VISIBLE_DEVICES=1 nohup python3 -u yr2_run_ori.py \
#   --gamma 0.5 --T 2.0 --ratio 0.0 \
#   --H 1024 --W 768 \
#   --pi_style_total 0.9 \
#   --precomputed /PROJECT/0325120118_A/precomputed_feats_k \
#   --meta_file /PROJECT/0325120118_A/dataset/nstyle_meta.txt \
#   --output_path /PROJECT/0325120118_A/0225_output_test_1024_512 \
#   > yr_test_1024_768.log 2>&1 &

# CUDA_VISIBLE_DEVICES=1 nohup python3 -u gpo.py \
#   --cnt /PROJECT/0325120118_A/dataset/cnt_1style \
#   --sty /PROJECT/0325120118_A/dataset/sty/extra \
#   --H 1024 --W 512 \
#   > yr_test.log 2>&1 &

# CUDA_VISIBLE_DEVICES=1 nohup python3 -u gpo.py \
#   --cnt /PROJECT/0325120118_A/dataset/cnt_1style \
#   --sty /PROJECT/0325120118_A/dataset/sty/extra \
#   --H 512 --W 512 \
#   > yr_test.log 2>&1 &

# CUDA_VISIBLE_DEVICES=1 nohup python3 -u yr2_run_ori.py \
#   --gamma 0.5 --T 2.0 --ratio 0.0 \
#   --H 1024 --W 512 \
#   --pi_style_total 0.9 \
#   --precomputed /PROJECT/0325120118_A/precomputed_feats_k \
#   --meta_file /PROJECT/0325120118_A/dataset/nstyle_meta.txt \
#   --output_path /PROJECT/0325120118_A/0225_output_test_1024_512 \
#   > yr_test_1024_512.log 2>&1 &

# CUDA_VISIBLE_DEVICES=2 nohup python3 -u yr2_run_ori.py \
#   --gamma 0.5 --T 2.0 --ratio 0.0 \
#   --H 512 --W 1024 \
#   --pi_style_total 0.9 \
#   --precomputed /PROJECT/0325120118_A/precomputed_feats_k \
#   --meta_file /PROJECT/0325120118_A/dataset/nstyle_meta.txt \
#   --output_path /PROJECT/0325120118_A/0225_output_test_512_1024 \
#   > yr_test_512_1024.log 2>&1 &