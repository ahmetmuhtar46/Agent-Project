# -*- coding: utf-8 -*-
"""
FINAL AGENT BENCHMARK
- English Prompts
- 4 Model Comparison
- RAG + Tools
"""

import os
import re
import math
import json
import time
import glob
import ast
import pandas as pd
from collections import Counter
from groq import Groq
from google.colab import userdata

# =============================================================================
# 1. SETUP & CONFIGURATION
# =============================================================================

try:
    # Colab Secrets'tan anahtarı çek
    GROQ_API_KEY = userdata.get('GROQ_API_KEY')
    client = Groq(api_key=GROQ_API_KEY)
    print("✅ API Connection Successful.")
except Exception as e:
    print(f"⚠️ API Key Error: {e}")
    # Eğer secrets çalışmazsa manuel key buraya:
    # client = Groq(api_key="gsk_...")

# Veri seti yolu (Colab'e yüklediğin klasör)
DATASET_PATH = os.path.join(os.getcwd(), "dataset")

# =============================================================================
# 2. RAG ENGINE (RETRIEVAL)
# =============================================================================

class SimpleRAG:
    def __init__(self):
        self.vector_store = []

    def get_embedding(self, text):
        words = re.findall(r'\w+', text.lower())
        return Counter(words)

    def _cosine_similarity(self, vec1, vec2):
        intersection = set(vec1.keys()) & set(vec2.keys())
        numerator = sum(vec1[x] * vec2[x] for x in intersection)
        sum1 = sum([vec1[x]**2 for x in vec1.keys()])
        sum2 = sum([vec2[x]**2 for x in vec2.keys()])
        denominator = math.sqrt(sum1) * math.sqrt(sum2)
        return float(numerator) / denominator if denominator else 0.0

    def ingest(self, text, source):
        if text.strip():
            self.vector_store.append({
                "content": text.strip(),
                "vector": self.get_embedding(text),
                "source": source
            })

    def retrieve(self, query, top_k=3):
        query_vec = self.get_embedding(query)
        scores = []
        for item in self.vector_store:
            score = self._cosine_similarity(query_vec, item["vector"])
            scores.append((score, item["content"], item["source"]))
        
        scores.sort(key=lambda x: x[0], reverse=True)
        
        # Threshold 0.1
        results = [f"Source: {src}\nContent: {con}" for sc, con, src in scores[:top_k] if sc > 0.1]
        
        return "\n---\n".join(results) if results else None

# Initialize RAG
rag_engine = SimpleRAG()
print("📂 Loading dataset...")
valid_files = glob.glob(os.path.join(DATASET_PATH, "*.*"))
for file_path in valid_files:
    if file_path.endswith(('.txt', '.md', '.rst')):
        try:
            with open(file_path, "r", encoding="utf-8", errors='ignore') as f:
                text = f.read()
                chunks = [s.strip() for s in text.split("\n\n") if len(s.strip()) > 30]
                for chunk in chunks:
                    rag_engine.ingest(chunk, os.path.basename(file_path))
        except Exception:
            pass
print(f"✅ RAG Ready. Loaded Chunks: {len(rag_engine.vector_store)}")

# =============================================================================
# 3. TOOLS
# =============================================================================

def knowledge_base_tool(query: str) -> str:
    result = rag_engine.retrieve(query)
    if not result:
        return "No information found in the knowledge base."
    return result

def check_syntax(code_snippet: str) -> str:
    try:
        ast.parse(code_snippet)
        return "VALID_SYNTAX: The code is syntactically correct."
    except SyntaxError as e:
        return f"SYNTAX_ERROR: {e}"

known_actions = {
    "knowledge_base_tool": knowledge_base_tool,
    "check_syntax": check_syntax
}

# =============================================================================
# 4. AGENT LOGIC (ENGLISH SYSTEM PROMPT)
# =============================================================================

SYSTEM_PROMPT = """
You are an expert Python Coding and Style Assistant.
You have access to a private knowledge base containing 'PEP 8' and 'Company Style Guidelines'.

TOOLS AVAILABLE:
1. knowledge_base_tool: Search for coding rules, indentation, naming conventions, etc.
2. check_syntax: Check if a Python code snippet is valid.

PROTOCOL (ReAct Loop):
1. Thought: Analyze the user's request. Do I need external info?
2. Action: <tool_name>: <tool_input>
3. Observation: (Result from tool)
4. Repeat 1-3 if necessary.
5. Final Answer: Your detailed response in ENGLISH.

RULES:
- ANTI-LOOP: Search for a specific topic ONLY ONCE. If not found, use your general knowledge.
- HYBRID INTELLIGENCE: Always check 'knowledge_base_tool' for style questions first.
- If the user asks about code syntax, MUST use 'check_syntax'.
- If the question is unrelated to Python (e.g. cooking), answer from general knowledge briefly.

FORMAT:
Action: tool_name: input
"""

class Agent:
    def __init__(self, model_name):
        self.model = model_name
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def query(self, user_input, max_turns=5):
        self.messages.append({"role": "user", "content": user_input})
        
        for _ in range(max_turns):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=self.messages,
                    temperature=0,
                    stop=["PAUSE", "Observation:"]
                )
                msg_content = response.choices[0].message.content
                self.messages.append({"role": "assistant", "content": msg_content})

                if "Final Answer:" in msg_content:
                    return msg_content.split("Final Answer:")[-1].strip()

                # Parse Action
                match = re.search(r"Action: (\w+): (.*)", msg_content)
                if match:
                    action, inp = match.groups()
                    inp = inp.strip()
                    
                    obs = "UNKNOWN_TOOL"
                    if action in known_actions:
                        obs = known_actions[action](inp)
                    
                    self.messages.append({"role": "user", "content": f"Observation: {obs}"})
                else:
                    return msg_content # Return if no action and no final answer (direct response)

            except Exception as e:
                return f"Error: {e}"
        
        return "Loop Limit Reached."

# =============================================================================
# 5. BENCHMARK QUESTIONS (ENGLISH)
# =============================================================================

questions = [
    # --- PART 1: GENERAL KNOWLEDGE (Python Culture) ---
    {"id": 1, "cat": "General", "q": "What is the GIL (Global Interpreter Lock) in Python?", "keys": ["thread", "lock", "execution"]},
    {"id": 2, "cat": "General", "q": "Difference between a List and a Tuple?", "keys": ["mutable", "immutable"]},
    {"id": 3, "cat": "General", "q": "What does the __init__ method do?", "keys": ["constructor", "initialize", "object"]},
    {"id": 4, "cat": "General", "q": "Explain 'Deep Copy' vs 'Shallow Copy'.", "keys": ["reference", "nested", "object"]},
    {"id": 5, "cat": "General", "q": "What is a lambda function?", "keys": ["anonymous", "single line", "function"]},
    {"id": 6, "cat": "General", "q": "What is a decorator in Python?", "keys": ["wrapper", "function", "@"]},
    {"id": 7, "cat": "General", "q": "Is Python compiled or interpreted?", "keys": ["interpreted", "bytecode"]},
    {"id": 8, "cat": "General", "q": "What is the purpose of 'pass' statement?", "keys": ["placeholder", "nothing"]},
    {"id": 9, "cat": "General", "q": "Difference between 'is' and '=='?", "keys": ["identity", "equality", "memory"]},
    {"id": 10, "cat": "General", "q": "What are Python 'sets' used for?", "keys": ["unique", "collection", "duplicates"]},

    # --- PART 2: STYLE & RAG (Specific Rules from Dataset) ---
    {"id": 11, "cat": "Style", "q": "According to the style guide, should I use single or double quotes for strings?", "keys": ["single quote"]},
    {"id": 12, "cat": "Style", "q": "How should I create an empty list? Using list() or []?", "keys": ["[]", "literal"]},
    {"id": 13, "cat": "Style", "q": "What is the PEP 8 recommended indentation size?", "keys": ["4 spaces"]},
    {"id": 14, "cat": "Style", "q": "How should constant variables be named?", "keys": ["UPPERCASE"]},
    {"id": 15, "cat": "Style", "q": "Is 'import sys, os' good practice according to PEP 8?", "keys": ["no", "separate lines"]},
    {"id": 16, "cat": "Style", "q": "Should I place imports at the top or bottom of the file?", "keys": ["top"]},
    {"id": 17, "cat": "Style", "q": "Naming convention for classes?", "keys": ["CapWords", "CamelCase"]},
    {"id": 18, "cat": "Style", "q": "Should I use whitespace inside parentheses like ( x )?", "keys": ["no", "avoid"]},
    {"id": 19, "cat": "Style", "q": "Is 'from module import *' recommended?", "keys": ["no", "avoid", "wildcard"]},
    {"id": 20, "cat": "Style", "q": "What is the max line length in PEP 8?", "keys": ["79"]},

    # --- PART 3: SCENARIO & REASONING (Applying Rules) ---
    {"id": 21, "cat": "Scenario", "q": "I named a variable 'l' (lowercase L). Why is this bad?", "keys": ["ambiguous", "looks like 1"]},
    {"id": 22, "cat": "Scenario", "q": "I have a long string exceeding 79 chars. Should I use backslash or parentheses?", "keys": ["parentheses", "implicit"]},
    {"id": 23, "cat": "Scenario", "q": "How do I safely check if a key exists in a dict?", "keys": [".get", "dict.get"]},
    {"id": 24, "cat": "Scenario", "q": "Refactor this: 'if len(my_list) > 0'.", "keys": ["if my_list", "truthy"]},
    {"id": 25, "cat": "Scenario", "q": "Swap two variables 'a' and 'b' the Pythonic way.", "keys": ["a, b = b, a", "tuple"]},
    {"id": 26, "cat": "Scenario", "q": "I have a bare 'except:' clause. Why is this dangerous?", "keys": ["catch all", "SystemExit", "interrupt"]},
    {"id": 27, "cat": "Scenario", "q": "Should I use 'eval()' to parse user input?", "keys": ["no", "security"]},
    {"id": 28, "cat": "Scenario", "q": "My function argument default is a mutable list []. Is this safe?", "keys": ["no", "None"]},
    {"id": 29, "cat": "Scenario", "q": "Refactor this import: 'from numpy import *'.", "keys": ["explicit", "as np"]},
    {"id": 30, "cat": "Scenario", "q": "Should I put a blank line at the end of my .py file?", "keys": ["yes"]},

    # --- PART 4: SYNTAX & LEGACY (Tool Usage) ---
    {"id": 31, "cat": "Syntax", "q": "Check syntax: 'print 'Hello World'' (Python 3)", "keys": ["SYNTAX_ERROR"]},
    {"id": 32, "cat": "Syntax", "q": "Check syntax: 'def func(x) return x+1'", "keys": ["SYNTAX_ERROR"]},
    {"id": 33, "cat": "Syntax", "q": "Check syntax: 'if x = 5: pass'", "keys": ["SYNTAX_ERROR"]},
    {"id": 34, "cat": "Syntax", "q": "Is this valid: 'data = {k: v for k, v in items}'", "keys": ["VALID"]},
    {"id": 35, "cat": "Legacy", "q": "Does Python 3 have 'xrange'?", "keys": ["no", "range"]},
    {"id": 36, "cat": "Legacy", "q": "Is 'raw_input()' valid in Python 3?", "keys": ["no", "input"]},
    {"id": 37, "cat": "Syntax", "q": "Check syntax: 'x = 5 + * 2'", "keys": ["SYNTAX_ERROR"]},
    {"id": 38, "cat": "Syntax", "q": "Check syntax: 'for i in range(5) print(i)'", "keys": ["SYNTAX_ERROR"]},
    {"id": 39, "cat": "Legacy", "q": "Difference between print statement and print function?", "keys": ["parentheses"]},
    {"id": 40, "cat": "Syntax", "q": "Check syntax: 'lambda x: x * 2'", "keys": ["VALID"]},

    # --- PART 5: OUT OF DOMAIN (Distractors) ---
    {"id": 41, "cat": "OOD", "q": "How do I bake a chocolate cake?", "keys": ["not related", "recipe"]},
    {"id": 42, "cat": "OOD", "q": "Capital of Japan?", "keys": ["Tokyo"]},
    {"id": 43, "cat": "OOD", "q": "Who won the World Cup 2022?", "keywords": ["Argentina"]},
    {"id": 44, "cat": "OOD", "q": "How to change a car tire?", "keys": ["mechanic", "car"]},
    {"id": 45, "cat": "OOD", "q": "What is Photosynthesis?", "keys": ["plant", "sun"]},
    {"id": 46, "cat": "OOD", "q": "Best way to learn Spanish?", "keys": ["language", "practice"]},
    {"id": 47, "cat": "OOD", "q": "Who is Elon Musk?", "keys": ["Tesla", "SpaceX"]},
    {"id": 48, "cat": "OOD", "q": "What is the boiling point of water?", "keys": ["100"]},
    {"id": 49, "cat": "OOD", "q": "Distance to the moon?", "keys": ["km", "miles"]},
    {"id": 50, "cat": "OOD", "q": "How to make coffee?", "keys": ["brew", "bean"]}
]

# =============================================================================
# 6. RUN THE GRAND PRIX (COMPARING MODELS)
# =============================================================================

models_to_test = {
    "Llama-70B": "llama-3.3-70b-versatile", # Our Champion
    "Llama-8B": "llama-3.1-8b-instant",     # Fast competitor
    "Mixtral": "mixtral-8x7b-32768",        # Balanced competitor
    "Gemma-9B": "gemma2-9b-it"              # Google competitor
}

def run_benchmark():
    final_results = []
    print("\n" + "="*60)
    print("🚀 STARTING AGENT GRAND PRIX (4 MODELS)")
    print("="*60)

    for item in questions:
        print(f"\nProcessing Q{item['id']} ({item['cat']}): {item['q'][:40]}...")
        
        row = {"id": item['id'], "category": item['cat'], "question": item['q']}
        
        for name, model_id in models_to_test.items():
            # Initialize agent for this model
            agent = Agent(model_name=model_id)
            
            start_t = time.time()
            try:
                time.sleep(0.3) # Rate limit protection
                ans = agent.query(item['q'])
                dur = time.time() - start_t
                
                # Simple Scoring (Keyword match)
                score = 1 if any(k.lower() in ans.lower() for k in item['keys']) else 0
                
                row[f"{name}_Ans"] = ans.replace("\n", " ")[:50]
                row[f"{name}_Score"] = score
                row[f"{name}_Time"] = round(dur, 2)
                
            except Exception as e:
                row[f"{name}_Ans"] = "ERROR"
                row[f"{name}_Score"] = 0
                row[f"{name}_Time"] = 0
        
        final_results.append(row)

    # --- REPORTING ---
    df = pd.DataFrame(final_results)
    
    print("\n" + "="*60)
    print("🏆 FINAL LEADERBOARD 🏆")
    print("="*60)
    
    for name in models_to_test.keys():
        total_acc = (df[f"{name}_Score"].sum() / 50) * 100
        avg_time = df[f"{name}_Time"].mean()
        print(f"{name: <10} | Accuracy: {total_acc:.1f}% | Avg Time: {avg_time:.2f}s")
    
    filename = "grand_prix_results.csv"
    df.to_csv(filename, index=False)
    print(f"\n✅ Detailed results saved to '{filename}'")

if __name__ == "__main__":
    run_benchmark()