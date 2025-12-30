# 🤖 Python Coding & Style Assistant (ReAct Agent)

This project is an autonomous AI Agent designed to assist software developers with **PEP 8** standards, **Syntax Checking**, and **Internal Style Guidelines**.

The project is built upon the **ReAct (Reasoning + Acting)** architecture and utilizes **RAG (Retrieval-Augmented Generation)** to ground the LLM's responses in specific documentation.

## 🚀 Features

- **ReAct Architecture:** The agent doesn't just answer; it follows a `Thought` -> `Action` -> `Observation` loop.
- **RAG Integration:** Retrieves dynamic information from `dataset/pep-0008.rst` and `dataset/python verisi.md`.
- **Smart Tools:**
  - `knowledge_base_tool`: Performs semantic search on style guides.
  - `check_syntax`: Analyzes Python code for syntax errors using `ast`.
- **Anti-Loop Mechanism:** Includes specialized prompt engineering to prevent infinite loops and redundant searches.

## 📂 File Structure

- `agent.py`: The main Agent engine, RAG implementation, and Benchmark test suite.
- `dataset/`: Knowledge base containing PEP 8 and Custom Style Guide.
- `grand_prix_results.csv`: Comparative benchmark results of 4 LLMs.
- `requirements.txt`: Required Python dependencies.

## 📊 Benchmark Results

A comprehensive test consisting of 50 questions (40 Reasoning + 10 General Knowledge) was conducted on 4 different LLMs via Groq API.

| Rank | Model | Accuracy | Notes |
| :--- | :--- | :---: | :--- |
| **1.** | **Llama-3.1-8b** | **%50.0** | Most stable and efficient performance. |
| 2. | Llama-3.3-70b | %20.0 | Experienced timeouts on complex queries. |
| 3. | Mixtral-8x7b | %18.0 | - |
| 4. | Gemma-9b | %18.0 | - |

*Note: Detailed results can be found in `grand_prix_results.csv`.*

## ⚙️ Installation & Usage

1. **Clone the repo:**
   ```bash
   git clone [https://github.com/ahmetmuhtar46/Agent-Project.git](https://github.com/ahmetmuhtar46/Agent-Project.git)
   cd Agent-Project

Install requirements:
   pip install -r requirements.txt

   Run the Agent:
   python agent.py