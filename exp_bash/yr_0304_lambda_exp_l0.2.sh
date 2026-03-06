# 0.9 0.2 polyfit 변경 0.3 (t 전체)
CUDA_VISIBLE_DEVICES=2 nohup python3 -u yr_hf_update_run_ori.py \
  --gamma 0.2 --T 2.0 --ratio 0.3 \
  --H 512 --W 512 \
  --output_path /PROJECT/0325120118_A/ours/yr_0304_pi_0.9_l_0.2_t_ployfit_hf_0.3t0_50_update \
  --cnt_dir /PROJECT/0325120118_A/dataset/cnt_2style \
  --sty_dir /PROJECT/0325120118_A/dataset/sty \
  > yr_0304_pi_0.9_l_0.2_t_ployfit_hf_0.3t0_50_update.log 2>&1 &

# # 0.9 0.15 polyfit 변경 0.3 (t 전체)
# CUDA_VISIBLE_DEVICES=3 nohup python3 -u yr_hf_update_run_ori.py \
#   --gamma 0.15 --T 2.0 --ratio 0.3 \
#   --H 512 --W 512 \
#   --output_path /PROJECT/0325120118_A/ours/yr_0304_pi_0.9_l_0.15_t_ployfit_hf_0.3t0_50_update \
#   --cnt_dir /PROJECT/0325120118_A/dataset/cnt_2style \
#   --sty_dir /PROJECT/0325120118_A/dataset/sty \
#   > yr_0304_pi_0.9_l_0.15_t_ployfit_hf_0.3t0_50_update.log 2>&1 &

# # 0.9 0.1 polyfit 변경 0.3 (t 전체)
# CUDA_VISIBLE_DEVICES=4 nohup python3 -u yr_hf_update_run_ori.py \
#   --gamma 0.1 --T 2.0 --ratio 0.3 \
#   --H 512 --W 512 \
#   --output_path /PROJECT/0325120118_A/ours/yr_0304_pi_0.9_l_0.1_t_ployfit_hf_0.3t0_50_update \
#   --cnt_dir /PROJECT/0325120118_A/dataset/cnt_2style \
#   --sty_dir /PROJECT/0325120118_A/dataset/sty \
#   > yr_0304_pi_0.9_l_0.1_t_ployfit_hf_0.3t0_50_update.log 2>&1 &