import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    raise ValueError("❌ 未在 .env 中检测到 GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

# 1. 自动查询当前账号可用且支持 generate_content 的模型
available_models = []
try:
    for m in client.models.list():
        name = getattr(m, "name", "")
        short_name = name.replace("models/", "")
        actions = getattr(m, "supported_actions", None) or []
        if "gemini" in short_name.lower() and (not actions or "generateContent" in actions):
            available_models.append(short_name)
except Exception as e:
    print(f"⚠️ 自动拉取模型列表失败: {e}")

# 2. 按“优先快且省配额的 flash/lite → 常规 flash → pro → 其他可用模型”排序
preferred_order = []
for prefix in ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3", "flash", "pro"]:
    for m in available_models:
        if prefix in m and m not in preferred_order:
            preferred_order.append(m)
for m in available_models:
    if m not in preferred_order:
        preferred_order.append(m)

if not preferred_order:
    preferred_order = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

print(f"🔎 检测到可用模型候选项（前 6 个）: {preferred_order[:6]}\n")

connected_model = None
for model_name in preferred_order[:8]:
    try:
        print(f"📡 正在测试模型: {model_name} ...")
        response = client.models.generate_content(
            model=model_name,
            contents="用两句话向香港城市规划师解释：在法定分区计划大纲图（OZP）中，Column 1 用途和 Column 2 用途有什么核心区别？",
        )
        print("\n" + "=" * 65)
        print(f"✅ 连通成功！活跃模型：{model_name}")
        print("=" * 65)
        print(response.text)
        print("=" * 65)
        connected_model = model_name
        break
    except Exception as e:
        print(f"⚠️ {model_name} 跳过: {str(e)[:140]}")

if not connected_model:
    print("❌ 未能连通任何模型，请把终端输出发给我。")