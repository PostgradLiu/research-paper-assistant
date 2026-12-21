# PaperPilot：AI 科研论文智能分析助手

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

可选：复制 `.env.example` 为 `.env`，填写 OpenAI 兼容 API 的 Base URL、Key 和模型名称，以启用大模型总结、问答和论文对比。

## 当前版本说明

- PDF文本提取：PyMuPDF
- 文本切分：字符窗口切分
- 检索：TF-IDF关键词/词组检索，属于轻量RAG原型
- 生成：可选OpenAI兼容Chat Completions接口
- 未配置API时：仍可检索论文片段，但不会伪装成大模型生成答案

## 后续迭代方向

1. 将TF-IDF替换为Embedding向量检索。
2. 增加混合检索与Reranker。
3. 增加页码级引用与证据定位。
4. 增加OCR以支持扫描版PDF。
5. 增加用户登录、文献收藏和项目空间。
6. 建立问答准确率、检索召回率、响应延迟和单次任务成本评估。
