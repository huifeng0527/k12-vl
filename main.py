import os
import csv
import time
import asyncio
import re
from typing import List, Dict, Any
from tqdm.asyncio import tqdm_asyncio
from openai import AsyncOpenAI
import json
import base64
from utils.util import ChoiceProcessor, QAProcessor

# ----------------------------------------------------
# 1. 配置和初始化 (保持不变)
# ----------------------------------------------------

# API 配置

API_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
API_KEY = "sk-ef40a4570ddb4e4db289af1eb0c930b2" 
MODEL_NAME = "qwen3-vl-plus"


# Judge 配置
judge_api = "https://dashscope.aliyuncs.com/compatible-mode/v1"
judge_model = "qwen-plus"
judge_api_key= "sk-ef40a4570ddb4e4db289af1eb0c930b2" 

if not API_KEY:
    print("请设置API_KEY 环境变量！")
    exit(1)

MAX_CONCURRENT_REQUESTS = 15
PROCESSOR = QAProcessor(judge_api_key, judge_api, judge_model)

# ----------------------------------------------------
# 2. 数据加载 (保持不变)
# ----------------------------------------------------

def load_vl_tasks_from_jsonl(file_path: str) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    try:
        with open(file_path, mode='r', encoding='utf-8') as f:
            for line in f:
                tasks.append(json.loads(line))
    except Exception as e:
        print(f"读取JSONL失败 {file_path}: {e}")
        return []
    return tasks

def encode_image(image_path):
    if not os.path.exists(image_path):
        print(f"图片不存在: {image_path}")
        return None
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

# ----------------------------------------------------
# 3. 异步 API 调用
# ----------------------------------------------------

async def call_api_and_get_response(
    client: AsyncOpenAI, 
    semaphore: asyncio.Semaphore, 
    task_data: Dict[str, Any],
    image_root_path: str 
) -> Dict[str, Any]:
    
    async with semaphore:
        question = task_data.get('question', '').strip()
        true_answer = task_data.get('answer', '').strip()
        
        # 1. 构建 Prompt
        prompt = PROCESSOR.build_prompt(task_data)
        

        img_filename = task_data.get('image_path')
        
 
        full_img_path = os.path.join(image_root_path, img_filename)
        
        img_base64 = encode_image(full_img_path)
        

        if img_base64:
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{img_base64}"},
                },
                {"type": "text", "text": prompt},
            ]
        else:
            assert FileNotFoundError, f"图片路径错误: {full_img_path}"

        messages = [{"role": "user", "content": content}]

        result_item = {
            **task_data,
            "model_response": "",
            "extracted_answer": "", 
            "full_text": "",
            "error_msg": "",
            "success": False,
            "is_correct": False
        }

        try:
            completion = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=4096,
            )
            
            generated_text = completion.choices[0].message.content

            extracted_ans = PROCESSOR.extract_answer(generated_text)
            
            if PROCESSOR.__class__.__name__ == "ChoiceProcessor":
                is_correct = PROCESSOR.verify(extracted_ans, true_answer)
                result_item.update({"judge_content": "Choice Match"})
            else:  
                if extracted_ans == true_answer:
                    is_correct = True
                    judge_content = "Answer Match"
                else:
                    is_correct, judge_content = await PROCESSOR.async_llm_judge(
                        question, 
                        true_answer, 
                        extracted_ans if extracted_ans else generated_text
                    )
                result_item.update({"judge_content": judge_content})

            result_item.update({
                "model_response": generated_text,
                "extracted_answer": extracted_ans,
                "full_text": generated_text,
                "is_correct": is_correct,
                "success": True,
            })

        except Exception as e:
            print(f"Error processing id {task_data.get('id')}: {e}")
            result_item.update({"error_msg": str(e)})
        
        return result_item

# ----------------------------------------------------
# 4. 异步主流程
# ----------------------------------------------------



async def main_evaluation_loop(tasks: List[Dict[str, Any]], current_image_dir: str):
    client = AsyncOpenAI(api_key=API_KEY, base_url=API_BASE_URL)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    
    # 将 current_image_dir 传给每个任务
    coroutines = [call_api_and_get_response(client, semaphore, task, current_image_dir) for task in tasks]
    
    print(f" 当前测评模式: {PROCESSOR.__class__.__name__}")
    
    results = await tqdm_asyncio.gather(*coroutines, total=len(tasks), desc="评估进度")
    await client.close()
    return results

# ----------------------------------------------------
# 5. 指标计算与保存 
# ----------------------------------------------------

def calculate_metrics(results: List[Dict[str, Any]]):
    total = len(results)
    correct = sum(1 for r in results if r.get('is_correct', False))
    acc = correct / total if total > 0 else 0
    return {
        "总任务数": total,
        "正确匹配数": correct,
        "Acc": f"{acc * 100:.2f}%",
        "raw_total": total,
        "raw_correct": correct
    }

def save_detailed_results(results: List[Dict[str, Any]], output_path: str):
    if not results: return
    fieldnames = list(results[0].keys())
    priority = ['id', 'question', 'answer', 'extracted_answer', 'model_response', 'is_correct', "judge_content"]
    for p in reversed(priority):
        if p in fieldnames:
            fieldnames.remove(p)
            fieldnames.insert(0, p)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode='w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

def save_summary_metrics(file_name: str, metrics: Dict[str, Any], output_csv: str):
    row = {
        "filename": file_name,
        "model": MODEL_NAME,
        "type": PROCESSOR.__class__.__name__,
        **metrics
    }
    fieldnames = ["filename", "model", "type", "总任务数", "正确匹配数", "Acc"]
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    file_exists = os.path.isfile(output_csv)
    with open(output_csv, mode='a', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists: writer.writeheader()
        writer.writerow(row)

# ----------------------------------------------------
# 6. 程序入口 
# ----------------------------------------------------

if __name__ == "__main__":
    
    # 【配置】：数据根目录
    DATASET_ROOT = "/mnt/workspace/project/data/k12_vl/k12_vl" 
    
    output_base_dir = "./evaluation_results/" + time.strftime("%Y_%m_%d")
    print(f"##输出目录: {output_base_dir}")

    detailed_dir = os.path.join(output_base_dir, "details", MODEL_NAME) 
    summary_file = os.path.join(output_base_dir, "summary_report.csv") 
    
    if not os.path.exists(DATASET_ROOT):
        print(f"##输入目录不存在: {DATASET_ROOT}")
        exit(1)
        
    global_total = 0
    global_correct = 0
    
    
    target_files = []
    
    # 遍历 DATASET_ROOT 下的所有层级
    for root, dirs, files in os.walk(DATASET_ROOT):
        for file in files:
            if file.endswith(".jsonl"):
                jsonl_path = os.path.join(root, file)
                image_dir = root
                
                if os.path.exists(image_dir):
                    target_files.append({
                        "jsonl_path": jsonl_path,
                        "image_dir": image_dir,
                        "dataset_name": os.path.basename(root) # 使用文件夹名作为数据集名
                    })
                else:
                    print(f"警告: 发现 {file} 但在 {root} 下未找到 images 文件夹，跳过。")
                



    print(f"开始批量测评，共发现 {len(target_files)} 个任务集")
    print(target_files)
    for idx, item in enumerate(target_files):

        jsonl_path = item["jsonl_path"]
        image_dir = item["image_dir"]
        file_name = os.path.basename(jsonl_path)

        
        print(f"\n[{idx+1}/{len(target_files)}] 正在测评: {item['dataset_name']} -> {file_name}")
        print(f"   JSONL路径: {jsonl_path}")
        print(f"   图片路径: {image_dir}")

        
        # 加载数据
        tasks_data = load_vl_tasks_from_jsonl(jsonl_path)
        if not tasks_data: continue

        # 运行评测，传入当前任务对应的图片目录
        raw_results = asyncio.run(main_evaluation_loop(tasks_data[:1], image_dir))
        
        # 计算指标
        metrics = calculate_metrics(raw_results)
        global_total += metrics["raw_total"]
        global_correct += metrics["raw_correct"]

        print(f"   结果 | Acc: {metrics['Acc']}")

        # 保存结果
        save_detailed_results(raw_results, os.path.join(detailed_dir, f"{item['dataset_name']}_{file_name}_{MODEL_NAME}.csv"))
        
        save_dict = {k: v for k, v in metrics.items() if not k.startswith("raw_")}
        # 在 csv summary 中记录是哪个数据集文件
        save_summary_metrics(f"{item['dataset_name']}/{file_name}", save_dict, summary_file)

    # 全局统计
    if global_total > 0:
        g_acc = f"{(global_correct / global_total) * 100:.2f}%"
    else:
        g_acc = "0.00%"

    print("\n" + "="*60)
    print(f"全局测评完成 | 总题数: {global_total} | 总正确: {global_correct} | Acc: {g_acc}")
    print("="*60)
    
    final_row = {"总任务数": global_total, "正确匹配数": global_correct, "Acc": g_acc}
    save_summary_metrics(">>> TOTAL_SUMMARY <<<", final_row, summary_file)