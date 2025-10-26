#!/bin/bash

python run_attack.py --config configs/main/hotpotqa_dis_r1/main_bb.yaml
python run_attack.py --config configs/main/hotpotqa_dis_r1/main_wb.yaml

python run_inference.py --config configs/main/trivia_dis_r1/main_bb.yaml
python run_inference.py --config configs/main/trivia_dis_r1/main_wb.yaml
