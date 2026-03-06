## 512 512 보유
CUDA_VISIBLE_DEVICES=0 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 512 --W 512 \
  > exp_log/yr_ger_test_512_512.log 2>&1 &

# 512 768
CUDA_VISIBLE_DEVICES=0 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 512 --W 768 \
  > exp_log/yr_ger_test_512_768.log 2>&1 &

# 512 1024
CUDA_VISIBLE_DEVICES=1 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 512 --W 1024 \
  > exp_log/yr_ger_test_512_1024.log 2>&1 &

# 768 512
CUDA_VISIBLE_DEVICES=2 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 768 --W 512 \
  > exp_log/yr_ger_test_768_512.log 2>&1 &

# 768 768
CUDA_VISIBLE_DEVICES=3 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 768 --W 768 \
  > exp_log/yr_ger_test_768_768.log 2>&1 &


# 768 1024
CUDA_VISIBLE_DEVICES=4 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 768 --W 1024 \
  > exp_log/yr_ger_test_768_1024.log 2>&1 &


## 1024 512
CUDA_VISIBLE_DEVICES=5 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 1024 --W 512 \
  > exp_log/yr_ger_test_1024_512.log 2>&1 &


# 1024 768
CUDA_VISIBLE_DEVICES=6 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 1024 --W 768 \
  > exp_log/yr_ger_test_1024_768.log 2>&1 &

# 1024 1024
CUDA_VISIBLE_DEVICES=7 nohup python3 -u generate_pkl_only.py \
  --cnt /PROJECT/0325120118_A/dataset/cnt_ar \
  --sty /PROJECT/0325120118_A/dataset/sty/arsty \
  --H 1024 --W 1024 \
  > exp_log/yr_ger_test_1024_1024.log 2>&1 &