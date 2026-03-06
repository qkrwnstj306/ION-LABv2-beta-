# 0.9 0.25 polyfit 0.1 (t0_20)
CUDA_VISIBLE_DEVICES=0 nohup python3 -u yr2_run_ori.py \
  --gamma 0.25 --T 2.0 --ratio 0.1 \
  --H 512 --W 512 \
  --output_path /PROJECT/0325120118_A/ours/yr_0303_pi_0.9_l_0.25_t_ployfit_hf_0.1t0_20 \
  --cnt_dir /PROJECT/0325120118_A/dataset/cnt_2style \
  --sty_dir /PROJECT/0325120118_A/dataset/sty \
  > yr_0303_pi_0.9_l_0.25_t_ployfit_hf_0.1t0_20.log 2>&1 &
