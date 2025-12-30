import re
from openai import AsyncOpenAI


JUDGE_PROMPT_TEMPLATE = """
你是一个公正的阅卷老师。请判断【学生答案】是否符合【标准答案】的意思。

题目：
{question}

标准答案：
{true_answer}

学生答案：
{pred_answer}

请注意：

1. 如果是填空题，请确保学生答案中包含所有空的答案，只要核心语义一致即为正确。
2. 仅输出 "True" 或 "False"，不要包含其他废话。

判断结果：
"""



class ChoiceProcessor:
    """处理选择题的逻辑"""


    def build_prompt(self,task_data) -> str:
        question = task_data.get('question', '')
        choices_str = task_data.get('choices', '')
        
        # 解析选项
        try:
            clean_choices = choices_str.replace("'[", "").replace("]'", "").split("', '")
            if len(clean_choices) == 1:
                 clean_choices = choices_str.replace('"[', '').replace(']"', '').split('", "')
        except:
            clean_choices = []

        labels = ['A', 'B', 'C', 'D', 'E', 'F']
        labeled_options = []
        for i, option in enumerate(clean_choices):
            if i < len(labels):
                labeled_options.append(f"{labels[i]}. {option}")
        
        formatted_options_str = "\n".join(labeled_options)
        
        return f"""{question.strip()}
            ---选项---
            {formatted_options_str}

            请一步步思考，并在最后输出最终答案，格式为：答案：（A）或对于多选题答案：（AB）
            """

    def extract_answer(self,model_output: str) -> str:
        # 提取最后一个出现的 A-F 字母序列
        match = re.findall(r'[A-F]+', model_output)
        return match[-1] if match else ""


    def verify(self,extracted: str, true_answer: str) -> bool:
        # 精确匹配
        return extracted == true_answer.strip()




class QAProcessor:
    """处理非选择题（填空/简答）的逻辑"""

    def __init__(self,api_key, base_url,judge_model):


        self.judge_client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.judge_model = judge_model


    def build_prompt(self, task_data ) -> str:
        question = task_data.get('question', '')
        # 对于非选择题，不需要 choices 字段
        
        return f"""{question.strip()}

        Please reason step by step and provide the final answer on the last line.

        Answer format:
        - If this is a multiple-choice question, output ONLY the option letter (e.g., A, B, C, D).
        - If this is not a multiple-choice question, output the final answer directly.

        Strict format requirements:
        - The final line must start with "Final Answer:".
        - Do not include any additional text after the final answer.
        - Examples:
        Final Answer: A
        Final Answer: 42
        Final Answer: Answer1; Answer2; Answer3;
        """

    def extract_answer(self, model_output: str) -> str:
        # 尝试提取 "最终答案：" 后面的内容
        if "Final Answer:" in model_output:
            return model_output.split("Final Answer:")[-1].strip()
        if "Answer:" in model_output:
            return model_output.split("Answer:")[-1].strip()
        

        # 这里为了稳健，如果提取不到，就返回整个文本进行模糊匹配
        return model_output.strip()




    async def async_llm_judge(
        self,
        question: str, 
        true_answer: str, 
        pred_answer: str) -> bool:

    # 如果标准答案为空，无法判断，默认 False 
        if not true_answer:
            return False
            
        prompt = JUDGE_PROMPT_TEMPLATE.format(
            question=question,
            true_answer=true_answer,
            pred_answer=pred_answer
        )
        
        try:
            completion = await self.judge_client.chat.completions.create(
                model=self.judge_model, 
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,    # 只需要输出 True/False，token 很少
                temperature=0.1,   # 降低随机性
                extra_body={"enable_thinking": True}  # 思考模型时有效，这里用的qwen-plus
            )
            # 模型回复部分，true/false
            content = completion.choices[0].message.content.strip().lower()
            # 思考部分
            judge_content = completion.choices[0].message.reasoning_content

            
            # 简单的关键词匹配
            if "true" in content:
                return True,judge_content
            return False,judge_content
        except Exception as e:
            print(f"判题异常: {e}")
            return False,None



    # def verify(self,extracted: str, true_answer: str) -> bool:
    #     true_ans = true_answer.strip()
    #     extracted = extracted.replace(" ", "") # 去除空格干扰
    #     true_ans_clean = true_ans.replace(" ", "")
        
    #     # 策略1：包含匹配（如果标准答案出现在模型提取的答案中）
    #     # 适用于填空题，模型可能会多说一两句废话
    #     if true_ans_clean in extracted:
    #         return True
            
    #     # 策略2：如果答案是数字，尝试数值转换对比 (可选)
    #     # try:
    #     #     if float(extracted) == float(true_ans): return True
    #     # except: pass
        
    #     return False