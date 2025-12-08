import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import os

# 指定显卡
os.environ["CUDA_VISIBLE_DEVICES"] = '4,5'

# ================= 配置部分 =================

# 1. 训练好的模型权重路径 (Checkpoint)
MODEL_CHECKPOINT_PATH = "/home/yxb/project/BERT/outputs/checkpoint-225" 

# 2. 原始基础模型路径 (用来加载分词器)
BASE_MODEL_PATH = "/home/yxb/.cache/modelscope/hub/models/google-bert/bert-base-chinese"

# 示例文本
test_texts = [
    "这件衣服质量太差了，穿了一次就起球。",
    "非常棒的体验，物流超快，客服也很耐心！",
    "中规中矩吧，没什么惊喜也没什么失望。",
    "千万不要买，简直是浪费钱。",
    "书的内容很深刻，值得反复阅读。"
]
# ===========================================

def load_model(checkpoint_path, base_model_path):
    """加载模型和分词器"""
    print(f"正在加载分词器: {base_model_path} ...")
    print(f"正在加载模型权重: {checkpoint_path} ...")
    
    try:
        # ✅ 修改点：分词器从原始路径加载 (因为 checkpoint 里可能没有 vocab.txt)
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        
        # ✅ 修改点：模型从 checkpoint 加载 (这里面有微调好的参数)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
        
        # 自动判断使用 GPU 还是 CPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval() # 切换到评估模式
        
        print(f"加载成功！使用设备: {device}")
        return tokenizer, model, device
        
    except OSError as e:
        print(f"\n❌ 加载失败: {e}")
        print("请检查路径是否正确。")
        exit()

def predict(text, tokenizer, model, device):
    """单条文本推理函数"""
    inputs = tokenizer(
        text, 
        padding=True, 
        truncation=True, 
        max_length=128, 
        return_tensors="pt" 
    )
    
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    
    probabilities = F.softmax(logits, dim=-1)
    prediction = torch.argmax(probabilities, dim=-1).item()
    score = probabilities[0][prediction].item()
    
    return prediction, score

def main():
    # 注意这里传了两个路径
    tokenizer, model, device = load_model(MODEL_CHECKPOINT_PATH, BASE_MODEL_PATH)
    
    print("-" * 50)
    print("开始推理测试：")
    print("-" * 50)

    id2label = {0: "😡 负面", 1: "😃 正面"}

    for text in test_texts:
        label_id, score = predict(text, tokenizer, model, device)
        sentiment = id2label.get(label_id, "未知")
        
        print(f"文本: {text}")
        print(f"情感: {sentiment} (置信度: {score:.2%})")
        print("-" * 30)

    while True:
        user_input = input("\n请输入测试句子 (输入 q 退出): ")
        if user_input.lower() == 'q':
            break
        if not user_input.strip():
            continue
            
        label_id, score = predict(user_input, tokenizer, model, device)
        print(f">>> 预测结果: {id2label[label_id]} (置信度: {score:.2%})")

if __name__ == "__main__":
    main()