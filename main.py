import asyncio

from rerank import rag_it
from dashscope import MultiModalConversation

from pydantic import BaseModel  
import json
import os


class ChatRequest(BaseModel):
    model: str = "qwen3.5-plus"       # 默认模型
    user_content: str              # 用户输入的问题
    enable_thinking:bool = False
MODEL_LIST = [
        # 只能填入百炼平台(dashscope)的多模态模型
        {"model":"qwen3.5-plus"},
        {"model":"qwen3.5-flash"},
        {"model":"qwen3-max"},
        {"model":"kimi-k2.5"},       
    ]

sys_content = """
You are an assistant that can use tools.

Available tools:

1.rag_it(question)

Tool descriptions:

- rag_it(...):查询rag库

Parameters for rag_it:
{
    "question":"用户问的问题(str)"
}
When you need a tool, respond ONLY with JSON:
{
    "action": "tool_name",
    "arguments": {
        ... 
    }
}
Rules:
- Do NOT explain anything when calling tools
- Ensure arguments match the required parameter names exactly
- unit_price and quantity must be numbers
- If information is missing, ask the user instead of guessing
"""
def run_agent(model: str, user_content: str,enable_thinking:bool):
    messages = [
        {'role':'system','content': sys_content},
        {'role': 'user','content': user_content}
    ]
    enable_stream = False
    while True:
        responses = MultiModalConversation.call(
            # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx"
            api_key=os.getenv('DASHSCOPE_API_KEY'),
            model=model,        #模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
            messages=messages,
            result_format='message',
            stream=enable_stream,
            incremental_output=True,
            enable_thinking=enable_thinking
        )
        full_content = responses["output"]["choices"][0]["message"]["content"][0]["text"]
        print(full_content)
        
        if full_content.strip().startswith("{"):
            try:
                obj = json.loads(full_content)
                print(obj)

                action = obj["action"]
                args = obj["arguments"]

                observation = ""

                if action == "rag_it":
                     
                    observation =  rag_it(args.get("question"))
                print("Tool result:")
                print(observation)
                messages.append({
                    "role": "assistant",
                    "content": f"Observation: {observation}"
                })
                continue
            except Exception as e:
                print("JSON解析失败:", e)
                break
        
        else:
            print("\nFinal Answer:")
            print(responses["output"]["choices"][0]["message"]["content"][0]["text"])
            break
        
    

if __name__ == "__main__":
    run_agent("qwen3.5-plus","john yu 是谁",False)
