import json
import os
import subprocess
import torch
import shutil
import time
import sys
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# === [核心修改：接收命令行参数 0, 1, 2, 3] ===
# 运行示例: python run_full_experiment.py 1
GPU_ID = sys.argv[1] if len(sys.argv) > 1 else "0"
GPU_INT = int(GPU_ID)

# === 1. 路径自动对齐 (包含 GPU 编号以实现独立运行) ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RECORD_PATH = os.path.join(os.path.dirname(SCRIPT_DIR), "exp_500_records.json")

# 关键：每个 GPU 进程使用独立的临时数据和输出文件夹
TEMP_DATA_PATH = os.path.join(SCRIPT_DIR, f"data/temp_train_gpu{GPU_ID}.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, f"temp_output_gpu{GPU_ID}")
YAML_PATH = os.path.join(SCRIPT_DIR, f"train_config_gpu{GPU_ID}.yaml")
SAVE_DIR = os.path.join(SCRIPT_DIR, "experiment_results_500")

def run_experiment():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(TEMP_DATA_PATH), exist_ok=True)

    if not os.path.exists(RECORD_PATH):
        print(f"❌ 错误: 找不到总数据文件 {RECORD_PATH}")
        return

    # === [核心修改：任务切分规划] ===
    with open(RECORD_PATH, "r", encoding="utf-8") as f:
        all_records = json.load(f)

    # 500条平均切分为4份，每份125条
    total_count = len(all_records)
    chunk_size = 125 
    start_idx = GPU_INT * chunk_size
    # 最后一个进程处理剩余所有数据 (应对非整除情况)
    end_idx = start_idx + chunk_size if GPU_INT < 3 else total_count
    
    records = all_records[start_idx:end_idx]

    print(f"🚀 GPU {GPU_ID} 实验启动 | 负责区间: {start_idx} - {end_idx} | 总量: {len(records)}")

    # 遍历当前分段的数据
    for index, item in enumerate(tqdm(records)):
        current_id = str(item.get("id", item.get("ID", start_idx + index)))
        result_file = os.path.join(SAVE_DIR, f"result_{current_id}.json")

        # --- [断点续传] ---
        if os.path.exists(result_file):
            continue 

        expected = item.get("expected_answer", "").strip()
        history = item.get("history", "")
        query_text = item.get("query", "")

        # 1. 准备单条训练数据 (重复100次)
        temp_data = [{"text": history}] * 100
        with open(TEMP_DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(temp_data, f, ensure_ascii=False, indent=2)

        # 2. 清理并训练
        if os.path.exists(OUTPUT_DIR):
            shutil.rmtree(OUTPUT_DIR)

        print(f"\n🔔 [GPU {GPU_ID}] 正在训练 ID: {current_id}...")
        env = os.environ.copy()
        # 强制指定显卡，与命令行传入的 GPU_ID 保持一致
        env["CUDA_VISIBLE_DEVICES"] = GPU_ID 
        
        train_cmd = ["llamafactory-cli", "train", YAML_PATH]
        #train_cmd = [sys.executable, "-m", "llamafactory.cli", "train", YAML_PATH]
        
        start_time = time.time()
        try:
            subprocess.run(train_cmd, check=True, env=env)
        except subprocess.CalledProcessError as e:
            print(f"❌ GPU {GPU_ID} 训练进程异常中断 (ID: {current_id})。")
            continue
        
        train_duration = time.time() - start_time

        # 3. 闭卷推理测试
        print(f"🧠 GPU {GPU_ID} 训练完成，开始推理...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                OUTPUT_DIR, 
                torch_dtype="auto", 
                device_map={"": 0}, # 已经通过 CUDA_VISIBLE_DEVICES 隔离，这里填 0 即可
                trust_remote_code=True
            )

            inputs = tokenizer(query_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=100,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            full_raw_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer_part = full_raw_response.replace(query_text, "").strip()
            
            clean_response = answer_part.split('\n')[0].strip()
            if "Select your answer" in clean_response:
                clean_response = clean_response.split("Select your answer")[0].strip()

            is_correct = expected in clean_response if expected else False

            # 4. 保存结果
            current_record = {
                "id": current_id,
                "gpu_worker": GPU_ID, # 记录是哪个 GPU 跑的
                "history_context": history,
                "query": query_text,
                "expected": expected,
                "clean_response": clean_response,
                "full_raw_response": answer_part,
                "is_correct": is_correct,
                "train_time": f"{train_duration:.2f}s"
            }
            
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump(current_record, f, ensure_ascii=False, indent=2)
            
            print(f"✅ GPU {GPU_ID} 保存成功 | ID: {current_id} | 判定: {'正确' if is_correct else '错误'}")

        except Exception as e:
            print(f"❌ GPU {GPU_ID} 推理环节出错: {e}")
        
        finally:
            if 'model' in locals(): del model
            if 'tokenizer' in locals(): del tokenizer
            torch.cuda.empty_cache()

    print(f"\n🎯 GPU {GPU_ID} 任务区间结束。")

if __name__ == "__main__":
    run_experiment()