import os
import re
import io
from typing import List, Dict, Tuple

import fitz
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

st.set_page_config(page_title="PaperPilot | AI科研论文助手", page_icon="📚", layout="wide")

st.markdown("""
<style>
.main {background: #f7f8fc;}
.block-container {padding-top: 1.8rem; max-width: 1200px;}
.hero {padding: 1.3rem 1.5rem; border-radius: 16px; background: linear-gradient(120deg,#172554,#2563eb); color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#dbeafe; margin:.4rem 0 0 0;}
.small-muted {color:#64748b;font-size:.9rem;}
</style>
<div class="hero">
<h1>📚 PaperPilot · AI 科研论文智能分析助手</h1>
<p>让论文阅读、知识检索与文献对比更加高效</p>
</div>
""", unsafe_allow_html=True)

def extract_pdf(uploaded_file) -> str:
    data = uploaded_file.getvalue()
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for page in doc:
        pages.append(page.get_text("text"))
    return "\n".join(pages).strip()

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = 850, overlap: int = 120) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def retrieve(query: str, chunks: List[str], top_k: int = 4) -> List[Tuple[str, float]]:
    if not chunks:
        return []
    corpus = chunks + [query]
    vectorizer = TfidfVectorizer(max_features=12000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]

def call_llm(system_prompt: str, user_prompt: str) -> str:
    base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "")
    if not (base_url and api_key and model):
        return ""
    url = base_url + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=90)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        st.warning(f"模型 API 调用失败，已回退到基础模式：{exc}")
        return ""

def analyze_paper(text: str) -> str:
    prompt = f"""请仅根据下面提供的论文文本，使用中文结构化总结。
若文本中没有相关信息，请明确写“原文未明确说明”，不要猜测。
请按以下标题输出：
## 研究背景
## 研究问题
## 研究方法
## 数据集与实验设置
## 主要结果
## 局限性与可进一步研究的问题

论文文本（可能不完整）：
{text[:14000]}"""
    answer = call_llm("你是一名严谨的科研阅读助理。不得编造论文中没有的信息。", prompt)
    if answer:
        return answer
    return (
        "## 基础模式说明\n当前未配置可用的大模型 API，因此无法生成可靠的语义总结。\n\n"
        "你仍可使用“论文问答”功能进行关键词检索。配置 `.env` 中的模型 API 后，可启用结构化大模型总结。\n\n"
        f"**已提取文本长度：** {len(text)} 字符\n\n"
        f"**文本预览：**\n\n{ text[:1800] }"
    )

def answer_question(question: str, chunks: List[str]) -> str:
    hits = retrieve(question, chunks, top_k=5)
    if not hits:
        return "没有检索到明显相关的论文片段。可以尝试换一种问法，或检查PDF是否成功提取文本。"
    context = "\n\n---\n\n".join([f"[片段{i+1} | 相似度 {score:.3f}]\n{chunk}" for i, (chunk, score) in enumerate(hits)])
    prompt = f"""请根据给定论文片段回答问题。要求：
1. 只依据片段作答，不确定时明确说明。
2. 不要编造实验数据、作者结论或页码。
3. 尽量指出答案依据来自哪个片段。
4. 使用中文回答。

问题：{question}

检索到的论文片段：
{context}"""
    answer = call_llm("你是一名严谨的论文问答助手。证据不足时必须说明。", prompt)
    if answer:
        return answer
    return "当前未配置大模型 API。以下是检索到的相关原文片段，供你核对：\n\n" + context

if "papers" not in st.session_state:
    st.session_state.papers = {}

with st.sidebar:
    st.header("工作区")
    st.caption("上传论文后即可进行分析与问答。")
    uploads = st.file_uploader("上传 PDF 论文（可多选）", type=["pdf"], accept_multiple_files=True)
    if st.button("解析上传论文", type="primary", use_container_width=True):
        if not uploads:
            st.warning("请先上传至少一篇 PDF。")
        else:
            progress = st.progress(0)
            for i, file in enumerate(uploads):
                try:
                    text = extract_pdf(file)
                    chunks = chunk_text(text)
                    st.session_state.papers[file.name] = {"text": text, "chunks": chunks}
                except Exception as exc:
                    st.error(f"{file.name} 解析失败：{exc}")
                progress.progress((i + 1) / len(uploads))
            st.success(f"已处理 {len(st.session_state.papers)} 篇论文。")
    st.divider()
    st.subheader("当前文献库")
    if st.session_state.papers:
        for name, item in st.session_state.papers.items():
            st.write(f"📄 {name}")
            st.caption(f"{len(item['text']):,} 字符 · {len(item['chunks'])} 个文本片段")
    else:
        st.caption("尚未添加论文。")

tab1, tab2, tab3 = st.tabs(["📖 单篇论文分析", "💬 论文知识问答", "📊 多篇论文对比"])

with tab1:
    st.subheader("结构化论文分析")
    if not st.session_state.papers:
        st.info("请先从左侧上传并解析 PDF 论文。")
    else:
        selected = st.selectbox("选择论文", list(st.session_state.papers.keys()), key="analyze_select")
        if st.button("生成论文分析", key="analyze_btn"):
            with st.spinner("正在分析论文……"):
                result = analyze_paper(st.session_state.papers[selected]["text"])
            st.session_state["analysis_result"] = result
            st.session_state["analysis_name"] = selected
        if st.session_state.get("analysis_result") and st.session_state.get("analysis_name") == selected:
            st.markdown(st.session_state["analysis_result"])
            st.download_button("下载分析结果（Markdown）", st.session_state["analysis_result"],
                               file_name="paper_analysis.md", mime="text/markdown")

with tab2:
    st.subheader("基于论文内容的问答")
    if not st.session_state.papers:
        st.info("请先上传论文。")
    else:
        selected = st.selectbox("选择知识范围", ["全部论文"] + list(st.session_state.papers.keys()), key="qa_scope")
        question = st.text_area("输入问题", placeholder="例如：这篇论文使用了什么数据集？主要解决了什么问题？", height=100)
        if st.button("检索并回答", type="primary", key="qa_btn"):
            if not question.strip():
                st.warning("请输入问题。")
            else:
                if selected == "全部论文":
                    chunks = [c for p in st.session_state.papers.values() for c in p["chunks"]]
                else:
                    chunks = st.session_state.papers[selected]["chunks"]
                with st.spinner("正在检索相关内容并组织答案……"):
                    result = answer_question(question, chunks)
                st.markdown(result)

with tab3:
    st.subheader("多篇论文对比")
    names = list(st.session_state.papers.keys())
    if len(names) < 2:
        st.info("至少上传并解析两篇论文后，即可进行对比。")
    else:
        selected_names = st.multiselect("选择需要对比的论文", names, default=names[:2])
        compare_prompt = st.text_area(
            "对比维度",
            value="研究问题、核心方法、数据集、评价指标、主要结论与局限性",
            height=80
        )
        if st.button("生成对比分析", key="compare_btn"):
            if len(selected_names) < 2:
                st.warning("请至少选择两篇论文。")
            else:
                combined = ""
                for name in selected_names:
                    combined += f"\n\n### 论文：{name}\n{st.session_state.papers[name]['text'][:6500]}"
                prompt = f"""请对以下论文进行对比，维度为：{compare_prompt}。
使用Markdown表格输出。仅依据给定文本，不足之处标注“未提供”，不要编造。
{combined}"""
                with st.spinner("正在生成论文对比……"):
                    result = call_llm("你是一名严谨的科研文献分析助手。", prompt)
                if result:
                    st.markdown(result)
                    st.download_button("下载对比结果", result, file_name="paper_comparison.md", mime="text/markdown")
                else:
                    st.warning("多论文对比需要配置大模型 API。请查看项目 README。")

st.divider()
st.caption("PaperPilot 原型版 · 输出仅用于辅助阅读，关键结论请回到论文原文核验。")
