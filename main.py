import os
import sys
import argparse
import re
import io
import zipfile
from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

load_dotenv()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))


from config.llm import get_llm
from tools.attendance import attendance_calculator
from tools.fee import fee_balance_calculator
from tools.hostel import hostel_fee_calculator
from tools.library import library_fine_calculator
from tools.result import result_calculator
from tools.student import student_info

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.callbacks.base import BaseCallbackHandler

class CaptureLogsCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        super().__init__()
        self.logs = []
        self.logs.append({"type": "info", "message": "> Entering new AgentExecutor chain..."})

    def on_agent_action(self, action, **kwargs):
        thought_msg = getattr(action, "log", "")
        thought = ""
        if thought_msg:
            parts = thought_msg.split("Action:")
            thought = parts[0].strip()
            if thought.lower().startswith("thought:"):
                thought = thought[8:].strip()
        
        if not thought:
            thought = f"The query requires calculation/lookup. I need to call tool '{action.tool}'."
            
        self.logs.append({
            "type": "thought",
            "message": f"Thought: {thought}"
        })
        
        args_str = str(action.tool_input)
        self.logs.append({
            "type": "call",
            "message": f"Calling Tool: '{action.tool}' with arguments: {args_str}"
        })

    def on_tool_end(self, output, **kwargs):
        self.logs.append({
            "type": "observation",
            "message": f"Observation: {output}"
        })

    def on_agent_finish(self, finish, **kwargs):
        self.logs.append({
            "type": "thought",
            "message": "Thought: I have collected all necessary calculation inputs and tool calculations. I can now synthesize the final response."
        })
        self.logs.append({"type": "info", "message": "> Finished chain."})

def run_agent(query_str: str, llm_provider: str = None):
    if llm_provider is None:
        llm_provider = os.getenv("DEFAULT_PROVIDER", "gemini")
    try:
        llm = get_llm(llm_provider)
    except ValueError as e:
        err_msg = f"Configuration Error: {e}"
        print(f"\n{err_msg}")
        return {
            "output": err_msg,
            "logs": [{"type": "info", "message": f"Error: {err_msg}"}]
        }

    tools_list = [
        attendance_calculator,
        fee_balance_calculator,
        hostel_fee_calculator,
        library_fine_calculator,
        result_calculator,
        student_info
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are the AI Registrar's Desk Assistant. You have access to specialized lookup and calculation tools. Always rely on these tools when making lookups or calculations, rather than hallucinating. Answer student queries professionally using currency symbols (₹), clear bold parameters, and tidy formatting. Do not use any emojis in your response under any circumstances."),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools_list, prompt)
    executor = AgentExecutor(agent=agent, tools=tools_list, verbose=True)

    print(f"\n-- REQUEST: {query_str}")
    print(f"-- EXECUTING ON SYSTEM ({llm_provider.upper()})...\n")
    
    callback = CaptureLogsCallbackHandler()
    try:
        response = executor.invoke({"input": query_str}, config={"callbacks": [callback]})
        output_str = response.get("output", "No resolution achieved.")
        print("\n-- AGENT FINAL RECREATION RESULT:\n")
        print(output_str)
        return {
            "output": output_str,
            "logs": callback.logs
        }
    except Exception as err:
        err_msg = f"Execution failed: {err}"
        print(f"\n{err_msg}")
        return {
            "output": err_msg,
            "logs": [{"type": "info", "message": f"Error: {err_msg}"}]
        }

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Registrar's Desk</title>
  <style>
    :root {
      --font-sans: "Instrument Sans", "Inter", ui-sans-serif, system-ui, sans-serif;
      --font-serif: "Instrument Serif", "Playfair Display", ui-serif, serif;
      --font-mono: "JetBrains Mono", ui-monospace, monospace;
    }
    
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: var(--font-sans);
      color: #292524;
      min-height: 100vh;
      padding-bottom: 4rem;
      background-color: #FAF6ED;
    }

    .paper-lined-bg {
      background-color: #FAF6ED;
      background-image: 
        linear-gradient(90deg, transparent 79px, #f2a6a6 79px, #f2a6a6 81px, transparent 81px),
        linear-gradient(#e5dec9 1px, transparent 1px);
      background-size: 100% 100%, 100% 2.4rem;
      background-position: 0 0, 0 1.2rem;
    }

    .margin-line {
      display: none;
    }
    @media (min-width: 640px) {
      .margin-line {
        display: block;
        position: fixed;
        top: 0;
        bottom: 0;
        left: 79px;
        width: 2px;
        border-right: 1px solid rgba(242, 166, 166, 0.5);
        pointer-events: none;
        z-index: 10;
      }
    }

    .container {
      max-width: 1150px;
      margin: 0 auto;
      padding: 2rem 1rem 0;
    }
    @media (min-width: 640px) {
      .container {
        padding-left: 5rem;
      }
    }

    h1 {
      font-family: var(--font-serif);
      font-size: 3rem;
      font-weight: 800;
      color: #1c1a17;
      letter-spacing: -0.025em;
      line-height: 1;
    }
    @media (min-width: 768px) {
      h1 {
        font-size: 3.75rem;
      }
    }
    
    .subheader {
      font-family: var(--font-mono);
      font-size: 0.7rem;
      color: #78716c;
      margin-top: 0.5rem;
      letter-spacing: 0.15em;
      text-transform: uppercase;
      font-weight: bold;
    }

    .main-grid {
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 2rem;
      margin-top: 2rem;
      align-items: start;
    }
    .col-left {
      grid-column: span 8 / span 8;
      display: flex;
      flex-direction: column;
      gap: 1.5rem;
    }
    .col-right {
      grid-column: span 4 / span 4;
      display: flex;
      flex-direction: column;
      gap: 1.5rem;
    }
    @media (max-width: 1024px) {
      .main-grid {
        display: flex;
        flex-direction: column;
      }
      .col-left, .col-right {
        width: 100%;
      }
    }

    .shadow-brutal-xs { box-shadow: 2px 2px 0px 0px #1c1a17; }
    .shadow-brutal-sm { box-shadow: 4px 4px 0px 0px #1c1a17; }
    .shadow-brutal-md { box-shadow: 6px 6px 0px 0px #1c1a17; }

    .card-brutal {
      border: 2px solid #1c1a17;
      background-color: white;
      padding: 1.25rem;
    }

    .btn-brutal {
      background-color: #8B8474;
      color: white;
      border: 2px solid #1c1a17;
      padding: 0.625rem 1.25rem;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      transition: background-color 0.1s;
      border-radius: 0;
      box-shadow: 2px 2px 0px 0px #1c1a17;
      user-select: none;
    }
    .btn-brutal:hover { background-color: #726C5F; }
    .btn-brutal:active { transform: translate(1px, 1px); box-shadow: 1px 1px 0px 0px #1c1a17; }
    .btn-brutal:disabled {
      background-color: #f5f5f4;
      color: #a8a29e;
      border-color: #d6d3d1;
      cursor: not-allowed;
      transform: none;
      box-shadow: none;
    }

    header {
      display: flex;
      flex-direction: column;
      border-bottom: 2px solid #1c1a17;
      padding-bottom: 1.5rem;
      margin-bottom: 1.5rem;
      gap: 1rem;
    }
    @media (min-width: 768px) {
      header {
        flex-direction: row;
        justify-content: space-between;
        align-items: flex-end;
      }
    }

    textarea {
      width: 100%;
      min-height: 110px;
      resize: none;
      border: none;
      outline: none;
      font-family: var(--font-sans);
      font-size: 1.125rem;
      line-height: 1.6;
      color: #292524;
      background: transparent;
    }
    .input-footer {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-top: 1px solid #e7e5e4;
      padding-top: 1rem;
      margin-top: 0.5rem;
    }

    .suggestions-section {
      display: flex;
      flex-direction: column;
      gap: 0.625rem;
    }
    .suggestions-title {
      font-family: var(--font-mono);
      font-size: 10px;
      letter-spacing: 0.18em;
      text-transform: uppercase;
      font-weight: 800;
      color: #78716c;
    }
    .chips-container {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }
    .chip {
      background-color: white;
      border: 1px solid #d6d3d1;
      padding: 0.625rem 0.875rem;
      font-size: 0.75rem;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.625rem;
      text-align: left;
      line-height: 1.5;
      max-width: 100%;
      box-shadow: 2px 2px 0px 0px #1c1a17;
      transition: all 0.1s;
    }
    .chip:hover {
      border-color: #1c1a17;
      transform: translate(-1px, -1px);
      box-shadow: 3px 3px 0px 0px #1c1a17;
    }
    .chip:active {
      transform: translate(1px, 1px);
      box-shadow: 1px 1px 0px 0px #1c1a17;
    }
    .chip.active {
      border-color: #1c1a17;
      font-weight: 600;
      background-color: #f5f5f4;
      box-shadow: inset 1px 1px 2px rgba(0,0,0,0.1);
    }

    .error-box {
      background-color: #fffbeb;
      border: 2px solid #1c1a17;
      color: #1c1a17;
      padding: 1rem;
      display: flex;
      gap: 0.75rem;
      font-size: 0.875rem;
      box-shadow: 4px 4px 0px 0px #1c1a17;
    }

    .terminal-box {
      border: 2px solid #1c1a17;
      background-color: #1e1c19;
      color: #d6d3d1;
      overflow: hidden;
    }
    .terminal-header {
      background-color: #151412;
      padding: 0.625rem 1rem;
      border-bottom: 1px solid #2e2a24;
      display: flex;
      justify-content: space-between;
      align-items: center;
      user-select: none;
    }
    .terminal-title {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: bold;
      letter-spacing: 0.05em;
      color: #a8a29e;
      text-transform: uppercase;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .terminal-dots {
      display: flex;
      gap: 0.375rem;
    }
    .dot {
      width: 10px;
      height: 10px;
    }
    .dot-red { background-color: #ef4444; }
    .dot-yellow { background-color: #eab308; }
    .dot-green { background-color: #22c55e; }
    
    .terminal-body {
      padding: 1rem;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      line-height: 1.6;
      max-height: 380px;
      overflow-y: auto;
      background-color: #1a1816;
    }
    @media (min-width: 768px) {
      .terminal-body {
        font-size: 0.875rem;
      }
    }
    
    .log-item {
      border-left: 2px solid transparent;
      padding-left: 0.75rem;
      margin-bottom: 0.75rem;
    }
    .log-item.info { border-left-color: transparent; color: #34d399; font-weight: bold; }
    .log-item.thought { border-left-color: #f59e0b; color: #fde047; font-style: italic; }
    .log-item.call { border-left-color: #0ea5e9; color: #7dd3fc; font-weight: bold; background-color: rgba(14, 165, 233, 0.05); }
    .log-item.observation { border-left-color: #14b8a6; color: #2dd4bf; }
    .log-item.response { border-left-color: transparent; color: #fafaf9; font-weight: bold; }
    .log-item.system { border-left-color: transparent; color: #78716c; }

    .observation-pre {
      background-color: rgba(0, 0, 0, 0.2);
      padding: 0.625rem;
      margin-top: 0.25rem;
      border: 1px solid #2e2a24;
      color: #2dd4bf;
      white-space: pre-wrap;
      overflow-x: auto;
    }

    .report-card {
      border: 2px solid #1c1a17;
      background-color: white;
      padding: 1.5rem;
    }
    .report-header {
      font-family: var(--font-serif);
      font-size: 1.5rem;
      font-weight: 800;
      border-bottom: 1px solid #e7e5e4;
      padding-bottom: 0.75rem;
      margin-bottom: 1rem;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .report-body {
      font-size: 1rem;
      line-height: 1.6;
      white-space: pre-wrap;
    }
    .report-footer {
      margin-top: 1.5rem;
      padding-top: 1rem;
      border-top: 1px solid #e7e5e4;
      display: flex;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: #a8a29e;
      font-weight: bold;
    }

    .sidebar-card-title {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: bold;
      letter-spacing: 0.25em;
      text-transform: uppercase;
      border-bottom: 1px solid #e7e5e4;
      padding-bottom: 0.5rem;
      margin-bottom: 1rem;
    }

    .tools-list {
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }
    .tool-item {
      border-bottom: 1px solid #f5f5f4;
      padding-bottom: 0.75rem;
    }
    .tool-item:last-child {
      border-bottom: none;
      padding-bottom: 0;
    }
    .tool-header-block {
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .tool-num {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: #ef4444;
      font-weight: bold;
    }
    .tool-name {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      font-weight: 800;
      color: #1c1a17;
    }
    .tool-desc {
      font-family: var(--font-mono);
      font-size: 11px;
      color: #78716c;
      margin-top: 0.25rem;
      padding-left: 1.5rem;
      line-height: 1.5;
    }

    .registry-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 0.375rem;
      margin-top: 0.75rem;
    }
    .registry-btn {
      padding: 0.375rem 0.25rem;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      text-align: center;
      cursor: pointer;
      border: 1px solid #d6d3d1;
      background-color: #f5f5f4;
      transition: all 0.1s;
      border-radius: 0;
    }
    .registry-btn:hover { background-color: #e7e5e4; }
    .registry-btn.active {
      background-color: #1c1a17;
      color: #FAF9F5;
      border-color: #1c1a17;
      font-weight: bold;
    }

    .registry-detail-sheet {
      background-color: #FAF6ED;
      padding: 0.75rem;
      border: 1px solid #d6d3d1;
      margin-top: 0.75rem;
      font-family: var(--font-mono);
      font-size: 11px;
      box-shadow: inset 0 2px 4px 0 rgba(0,0,0,0.06);
    }
    .detail-header {
      display: flex;
      justify-content: space-between;
      border-bottom: 1px solid rgba(0, 0, 0, 0.08);
      padding-bottom: 0.25rem;
      margin-bottom: 0.375rem;
    }
    .detail-student-name {
      color: #1c1a17;
      font-weight: bold;
      font-size: 0.75rem;
    }
    .detail-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      row-gap: 0.25rem;
      color: #78716c;
    }
    .detail-grid span:nth-child(even) {
      text-align: right;
      color: #292524;
      font-weight: 550;
    }

    .explorer-section {
      margin-top: 3rem;
      border-top: 2px solid #1c1a17;
      padding-top: 2rem;
    }
    .explorer-title-block {
      margin-bottom: 1.5rem;
    }
    .explorer-title {
      font-family: var(--font-serif);
      font-size: 1.875rem;
      font-weight: 800;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .explorer-subtitle {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: #78716c;
      margin-top: 0.375rem;
      font-weight: bold;
      letter-spacing: 0.1em;
    }
    
    .explorer-grid {
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 1.5rem;
      background-color: white;
      border: 2px solid #1c1a17;
      padding: 1.25rem;
    }
    .explorer-nav {
      grid-column: span 4 / span 4;
      border: 1px solid #d6d3d1;
      background-color: #FAF9F5;
      padding: 1rem;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      height: 480px;
      overflow-y: auto;
      box-shadow: inset 0 2px 4px 0 rgba(0,0,0,0.05);
    }
    .explorer-viewer {
      grid-column: span 8 / span 8;
      border: 1px solid #d6d3d1;
      height: 480px;
      display: flex;
      flex-direction: column;
    }
    @media (max-width: 1024px) {
      .explorer-grid {
        display: flex;
        flex-direction: column;
      }
      .explorer-nav, .explorer-viewer {
        width: 100%;
        height: 380px;
      }
    }

    .explorer-nav-header {
      font-weight: bold;
      font-size: 10px;
      letter-spacing: 0.15em;
      color: #a8a29e;
      border-bottom: 1px solid #e7e5e4;
      padding-bottom: 0.5rem;
      margin-bottom: 0.75rem;
      display: flex;
      justify-content: space-between;
    }

    .folder-group {
      margin-bottom: 0.25rem;
    }
    .folder-header {
      width: 100%;
      background: transparent;
      border: none;
      display: flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.25rem;
      font-weight: bold;
      color: #292524;
      text-align: left;
      cursor: pointer;
    }
    .folder-header:hover {
      background-color: rgba(0, 0, 0, 0.04);
    }
    .folder-contents {
      padding-left: 1.5rem;
      border-left: 1px solid rgba(0, 0, 0, 0.08);
      margin-left: 0.625rem;
      margin-top: 0.125rem;
      display: flex;
      flex-direction: column;
      gap: 0.125rem;
    }
    .file-item {
      width: 100%;
      background: transparent;
      border: none;
      display: flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.375rem 0.5rem;
      text-align: left;
      cursor: pointer;
      color: #57534e;
      transition: all 0.05s;
    }
    .file-item:hover {
      background-color: rgba(0,0,0,0.04);
    }
    .file-item.active {
      background-color: #e7e5e4;
      font-weight: bold;
      color: #1c1a17;
      border-left: 2px solid #3b82f6;
    }

    .folder-icon { width: 1rem; height: 1rem; color: #4b9df1; fill: rgba(75, 157, 241, 0.1); }
    .file-icon { width: 0.875rem; height: 0.875rem; color: #78716c; }
    .chevron { width: 0.875rem; font-size: 9px; text-align: center; color: #78716c; }

    .viewer-header {
      background-color: #f5f5f4;
      padding: 0.5rem 1rem;
      border-bottom: 1px solid #d6d3d1;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-family: var(--font-mono);
      font-size: 0.75rem;
    }
    .viewer-filepath {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      font-weight: 600;
      color: #57534e;
    }
    .viewer-actions {
      display: flex;
      gap: 0.5rem;
    }
    .btn-viewer-action {
      background-color: white;
      border: 1px solid #d6d3d1;
      padding: 0.375rem 0.75rem;
      font-size: 11px;
      font-weight: bold;
      color: #44403c;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 0.375rem;
      border-radius: 0;
    }
    .btn-viewer-action:hover {
      background-color: #f5f5f4;
      color: #1c1a17;
    }
    .btn-viewer-action.primary {
      background-color: #1c1a17;
      color: white;
      border-color: #1c1a17;
    }
    .btn-viewer-action.primary:hover {
      background-color: #2e2a24;
    }

    .viewer-body {
      flex: 1;
      background-color: #151412;
      color: #d4cfc1;
      padding: 1.25rem;
      overflow: auto;
      font-family: var(--font-mono);
      font-size: 11px;
      line-height: 1.6;
    }
    @media (min-width: 640px) {
      .viewer-body {
        font-size: 0.75rem;
      }
    }
    .code-pre {
      white-space: pre;
    }

    .custom-scrollbar::-webkit-scrollbar {
      width: 8px;
      height: 8px;
    }
    .custom-scrollbar::-webkit-scrollbar-track {
      background: #1a1816;
    }
    .custom-scrollbar::-webkit-scrollbar-thumb {
      background: #474036;
      border: 1px solid #1a1816;
    }
    .custom-scrollbar::-webkit-scrollbar-thumb:hover {
      background: #615749;
    }
    .explorer-nav.custom-scrollbar::-webkit-scrollbar-track {
      background: #f5f5f4;
    }
    .explorer-nav.custom-scrollbar::-webkit-scrollbar-thumb {
      background: #d6d3d1;
      border: 1px solid #f5f5f4;
    }

    .spinner {
      width: 14px;
      height: 14px;
      border: 2px solid rgba(255,255,255,0.3);
      border-top-color: white;
      border-radius: 50%;
      animation: spin 1s linear infinite;
    }
    @keyframes spin {
      to { transform: rotate(360deg); }
    }
  </style>
</head>
<body class="paper-lined-bg">
  <div class="margin-line"></div>

  <div class="container">
    <header id="app-header">
      <div>
        <h1>Registrar's Desk</h1>
        <div class="subheader">AI College Registrar Assistant</div>
      </div>
      <div>
        <a href="/api/download-zip" download="registrar_desk_agent.zip" class="btn-brutal shadow-brutal-xs">
          <svg style="width:14px;height:14px" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
          <span>↓ registrar_desk_agent.zip</span>
        </a>
      </div>
    </header>

    <div class="main-grid">
      <div class="col-left">
        <div class="card-brutal shadow-brutal-md" id="input-card">
          <textarea id="query-input" placeholder="Ask anything..."></textarea>
          <div class="input-footer">
            <div style="font-family:var(--font-mono);font-size:10px;color:#a8a29e;user-select:none;">
              Ctrl + Enter to send
            </div>
            <button id="ask-button" class="btn-brutal shadow-brutal-xs">
              <span>ASK →</span>
            </button>
          </div>
        </div>

        <div class="suggestions-section">
          <div class="suggestions-title">Active Test Queries / Calculations</div>
          <div class="chips-container" id="chips-list"></div>
        </div>

        <div class="error-box" id="error-box" style="display:none;">
          <svg style="width:20px;height:20px;color:#b45309" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
          <div id="error-message"></div>
        </div>

        <div id="output-container" style="display:none; display:flex; flex-direction:column; gap:1.5rem;">
          <div class="card-brutal font-mono text-xs" style="background-color:white; padding:1rem; box-shadow:none;">
            <span style="font-weight:bold;color:#44403c">INPUT SEQUENCE:</span> <span id="echo-query"></span>
          </div>

          <div class="terminal-box shadow-brutal-sm">
            <div class="terminal-header">
              <div class="terminal-title">
                <svg style="width:14px;height:14px;color:#78716c;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"></polyline><line x1="12" y1="19" x2="20" y2="19"></line></svg>
                <span>LangChain AgentExecutor (verbose=True)</span>
              </div>
              <div class="terminal-dots">
                <span class="dot dot-red"></span>
                <span class="dot dot-yellow"></span>
                <span class="dot dot-green"></span>
              </div>
            </div>
            <div class="terminal-body custom-scrollbar" id="terminal-log-feed"></div>
          </div>

          <div class="report-card shadow-brutal-md" id="report-view" style="display:none;">
            <div class="report-header">
              <svg style="width:22px;height:22px;color:#047857;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22c5.523 0 10-4.477 10-10S17.523 2 12 2 2 6.477 2 12s4.477 10 10 10z"></path><path d="m9 12 2 2 4-4"></path></svg>
              <span>Registrar's Report</span>
            </div>
            <div class="report-body font-sans" id="report-content"></div>
            <div class="report-footer">
              <span>OFFICE OF THE REGISTRAR</span>
              <span>OFFICIAL DESK SIGNATURE</span>
            </div>
          </div>
        </div>
      </div>

      <div class="col-right">
        <div class="card-brutal shadow-brutal-sm">
          <div class="sidebar-card-title">T O O L S</div>
          <div class="tools-list">
            <div class="tool-item">
              <div class="tool-header-block">
                <span class="tool-num">01</span>
                <span class="tool-name">attendance_calculator</span>
              </div>
              <p class="tool-desc">Total & attended classes → %, eligibility (≥75%)</p>
            </div>
            <div class="tool-item">
              <div class="tool-header-block">
                <span class="tool-num">02</span>
                <span class="tool-name">result_calculator</span>
              </div>
              <p class="tool-desc">Five subject marks → average, grade, pass/fail</p>
            </div>
            <div class="tool-item">
              <div class="tool-header-block">
                <span class="tool-num">03</span>
                <span class="tool-name">fee_balance_calculator</span>
              </div>
              <p class="tool-desc">Total fee – paid → pending balance</p>
            </div>
            <div class="tool-item">
              <div class="tool-header-block">
                <span class="tool-num">04</span>
                <span class="tool-name">library_fine_calculator</span>
              </div>
              <p class="tool-desc">Delayed days × ₹5 → fine</p>
            </div>
            <div class="tool-item">
              <div class="tool-header-block">
                <span class="tool-num">05</span>
                <span class="tool-name">hostel_fee_calculator</span>
              </div>
              <p class="tool-desc">Monthly rent × months → total</p>
            </div>
            <div class="tool-item">
              <div class="tool-header-block">
                <span class="tool-num">06</span>
                <span class="tool-name">student_info</span>
              </div>
              <p class="tool-desc">Student ID → record from registry</p>
            </div>
          </div>
        </div>

        <div class="card-brutal shadow-brutal-sm">
          <div class="sidebar-card-title" style="display:flex; justify-content:space-between; align-items:center;">
            <span>Student Registry Database</span>
            <svg style="width:14px;height:14px;color:#44403c;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"></ellipse><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"></path></svg>
          </div>
          <p style="font-family:var(--font-mono); font-size:10px; color:#a8a29e; margin-top:-0.5rem; margin-bottom:0.5rem;">
            Dictionary records parsed by 'student_info' tool lookups.
          </p>
          <div class="registry-grid">
            <button class="registry-btn active" id="btn-S101" onclick="selectRegistry('S101')">S101</button>
            <button class="registry-btn" id="btn-S102" onclick="selectRegistry('S102')">S102</button>
            <button class="registry-btn" id="btn-S103" onclick="selectRegistry('S103')">S103</button>
            <button class="registry-btn" id="btn-S104" onclick="selectRegistry('S104')">S104</button>
          </div>
          <div class="registry-detail-sheet" id="registry-details-card"></div>
          <button id="run-agent-student-btn" class="btn-brutal shadow-brutal-xs" style="width:100%; margin-top:0.75rem; text-align:center; display:flex; justify-content:center; gap:0.25rem; font-size:10px;">
            <span>RUN AGENT FOR S101</span>
            <svg style="width:14px;height:14px" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
          </button>
        </div>

        <div class="card-brutal shadow-brutal-sm">
          <div class="sidebar-card-title" style="display:flex; justify-content:space-between; align-items:center;">
            <span>Office Directives & Rules</span>
            <svg style="width:14px;height:14px;color:#44403c;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>
          </div>
          <ul style="list-style-type:disc; padding-left:1.25rem; font-family:var(--font-mono); font-size:10px; color:#57534e; display:flex; flex-direction:column; gap:0.375rem;">
            <li>Minimum required class attendance threshold is set strictly at 75% for exam admissions.</li>
            <li>All fee balances must be cleared.</li>
            <li>Fines are accounted at ₹5 per delayed calendar day.</li>
          </ul>
        </div>
      </div>
    </div>
  </div>

  <script>
    let selectedRegistryId = 'S101';
    let loading = false;

    const SUGGESTIONS = [
      {
        label: "I attended 72 classes out of 90. Am I eligible for exams?",
        icon: '<svg style="width:16px;height:16px;color:#059669" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
      },
      {
        label: "My marks are 95, 90, 88, 91 and 87. What is my grade?",
        icon: '<svg style="width:16px;height:16px;color:#2563eb" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="7"></circle><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"></polyline></svg>'
      },
      {
        label: "My course fee is 50000 and I have paid 35000. How much fee is pending?",
        icon: '<svg style="width:16px;height:16px;color:#d97706" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"></line><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>'
      },
      {
        label: "I returned a library book 8 days late. What is the fine amount?",
        icon: '<svg style="width:16px;height:16px;color:#7c3aed" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"></path><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"></path></svg>'
      },
      {
        label: "Hostel fee is 6000 per month and I stayed for 5 months. Calculate.",
        icon: '<svg style="width:16px;height:16px;color:#4f46e5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path><polyline points="9 22 9 12 15 12 15 22"></polyline></svg>'
      },
      {
        label: "I attended 80/100 classes, marks 90,85,88,92,95, fee 60000 paid 45000 — give attendance, grade, pending fee.",
        icon: '<svg style="width:16px;height:16px;color:#e11d48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="2" width="16" height="20" rx="2" ry="2"></rect><line x1="9" y1="22" x2="9" y2="16"></line><line x1="15" y1="22" x2="15" y2="16"></line><line x1="9" y1="16" x2="15" y2="16"></line><path d="M16 10h.01"></path><path d="M12 10h.01"></path><path d="M8 10h.01"></path><path d="M16 6h.01"></path><path d="M12 6h.01"></path><path d="M8 6h.01"></path></svg>'
      },
      {
        label: "Get student details for S101.",
        icon: '<svg style="width:16px;height:16px;color:#0891b2" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg>'
      }
    ];

    const STUDENT_REGISTRY = {
      S101: {
        name: "Arjun Mehta",
        branch: "Computer Science and Engineering",
        batch: "2023-2027",
        hostel_resident: true,
        base_attendance: "84%",
        total_fee: 120000,
        paid_fee: 90000,
        pending_fee: 30000,
      },
      S102: {
        name: "Priya Sharma",
        branch: "Electrical Engineering",
        batch: "2024-2028",
        hostel_resident: false,
        base_attendance: "72%",
        total_fee: 110000,
        paid_fee: 110000,
        pending_fee: 0,
      },
      S103: {
        name: "Rohan Das",
        branch: "Mechanical Engineering",
        batch: "2022-2026",
        hostel_resident: true,
        base_attendance: "68%",
        total_fee: 120000,
        paid_fee: 60000,
        pending_fee: 60000,
      },
      S104: {
        name: "Sneha Reddy",
        branch: "Information Technology",
        batch: "2023-2027",
        hostel_resident: true,
        base_attendance: "91%",
        total_fee: 125000,
        paid_fee: 125000,
        pending_fee: 0,
      },
    };

    const queryInput = document.getElementById("query-input");
    const askButton = document.getElementById("ask-button");
    const chipsList = document.getElementById("chips-list");
    const errorBox = document.getElementById("error-box");
    const errorMessage = document.getElementById("error-message");
    const outputContainer = document.getElementById("output-container");
    const echoQuery = document.getElementById("echo-query");
    const terminalLogFeed = document.getElementById("terminal-log-feed");
    const reportView = document.getElementById("report-view");
    const reportContent = document.getElementById("report-content");
    const runAgentStudentBtn = document.getElementById("run-agent-student-btn");

    document.addEventListener("DOMContentLoaded", () => {
      renderChips();
      selectRegistry("S101");

      askButton.addEventListener("click", () => handleSubmit());
      
      queryInput.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          handleSubmit();
        }
      });

      runAgentStudentBtn.addEventListener("click", () => {
        const queryText = `Get student details for ${selectedRegistryId}`;
        queryInput.value = queryText;
        handleSubmit(queryText);
      });
    });

    function renderChips() {
      chipsList.innerHTML = SUGGESTIONS.map((s, index) => `
        <button class="chip" onclick="handleChipClick(${index})">
          <span style="flex-shrink:0; display:flex; align-items:center;">${s.icon}</span>
          <span>${s.label}</span>
        </button>
      `).join('');
    }

    window.handleChipClick = function(index) {
      const label = SUGGESTIONS[index].label;
      queryInput.value = label;
      handleSubmit(label);
    };

    window.selectRegistry = function(id) {
      selectedRegistryId = id;
      
      document.querySelectorAll(".registry-btn").forEach(btn => {
        if (btn.id === `btn-${id}`) {
          btn.classList.add("active");
        } else {
          btn.classList.remove("active");
        }
      });

      runAgentStudentBtn.innerHTML = `
        <span>RUN AGENT FOR ${id}</span>
        <svg style="width:14px;height:14px" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
      `;

      const student = STUDENT_REGISTRY[id];
      const cardEl = document.getElementById("registry-details-card");
      if (student) {
        cardEl.innerHTML = `
          <div class="detail-header">
            <span class="detail-student-name">${student.name}</span>
            <span style="font-weight:bold;color:#78716c;">${id}</span>
          </div>
          <div class="detail-grid">
            <span>Branch:</span>
            <span>${student.branch}</span>
            
            <span>Batch:</span>
            <span>${student.batch}</span>

            <span>Attendance:</span>
            <span style="font-weight:bold;color:#1c1a17;">${student.base_attendance}</span>

            <span>Hostel Resident:</span>
            <span>${student.hostel_resident ? 'Yes' : 'No'}</span>

            <span>Course Fee:</span>
            <span>₹${student.total_fee.toLocaleString('en-IN')}</span>

            <span>Pending Dues:</span>
            <span style="font-weight:bold; color:${student.pending_fee > 0 ? '#b45309' : '#047857'};">
              ₹${student.pending_fee.toLocaleString('en-IN')}
            </span>
          </div>
        `;
      }
    };

    async function handleSubmit(overrideQuery) {
      const queryText = overrideQuery !== undefined ? overrideQuery : queryInput.value;
      if (!queryText.trim() || loading) return;

      loading = true;
      errorBox.style.display = "none";
      outputContainer.style.display = "flex";
      echoQuery.innerText = queryText;
      reportView.style.display = "none";
      
      document.querySelectorAll(".chip").forEach(chip => {
        if (chip.innerText.trim() === queryText.trim()) {
          chip.classList.add("active");
        } else {
          chip.classList.remove("active");
        }
      });

      renderLogs([
        { type: "info", message: "> Init AgentExecutor context..." },
        { type: "thought", message: "Thinking: Inspecting user prompt and framing multi-tool calling environment..." }
      ], true);
      queryInput.disabled = true;
      askButton.disabled = true;
      askButton.innerHTML = `
        <div class="spinner"></div>
        <span>THINKING...</span>
      `;

      try {
        const response = await fetch("/api/query", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: queryText })
        });

        if (!response.ok) {
          throw new Error("Local full-stack agent connection failed.");
        }

        const data = await response.json();
        
        setTimeout(() => {
          renderLogs(data.logs, false);
          reportContent.innerText = data.output;
          reportView.style.display = "block";
          
          queryInput.disabled = false;
          askButton.disabled = false;
          askButton.innerHTML = "<span>ASK →</span>";
          loading = false;
        }, 800);
      } catch (err) {
        console.error(err);
        errorMessage.innerText = err.message || "An error occurred while connecting to the agent.";
        errorBox.style.display = "flex";
        
        queryInput.disabled = false;
        askButton.disabled = false;
        askButton.innerHTML = "<span>ASK →</span>";
        loading = false;
      }
    }

    function renderLogs(logs, clearExisting) {
      if (clearExisting) {
        terminalLogFeed.innerHTML = "";
      }
      logs.forEach(log => {
        const item = document.createElement("div");
        item.className = `log-item ${log.type}`;
        
        if (log.type === "observation") {
          const label = document.createElement("div");
          label.innerText = "Observation:";
          const pre = document.createElement("pre");
          pre.className = "observation-pre";
          let msg = log.message;
          if (msg.startsWith("Observation: ")) {
            msg = msg.substring(13);
          }
          pre.innerText = msg;
          item.appendChild(label);
          item.appendChild(pre);
        } else {
          item.innerText = log.message;
        }
        terminalLogFeed.appendChild(item);
      });
      terminalLogFeed.scrollTop = terminalLogFeed.scrollHeight;
    }
  </script>
</body>
</html>
"""

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    from pydantic import BaseModel
    
    app = FastAPI(title="Registrar's Desk API Server")

    class QueryRequest(BaseModel):
        query: str

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_CONTENT

    @app.post("/api/query")
    def api_query(req: QueryRequest):
        res = run_agent(req.query)
        return JSONResponse(content=res)

    @app.get("/api/download-zip")
    def download_zip():
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
            paths_to_include = [
                "main.py",
                "requirements.txt",
                ".gitignore",
                "README.md",
                "config/llm.py",
                "data/students.py",
                "tools/attendance.py",
                "tools/fee.py",
                "tools/hostel.py",
                "tools/library.py",
                "tools/result.py",
                "tools/student.py"
            ]
            for p in paths_to_include:
                if os.path.exists(p):
                    zip_file.write(p)
        zip_buffer.seek(0)
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=registrar_desk_agent.zip"}
        )


except ImportError:
    app = None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Registrar's Desk assistant LangChain Agent")
    parser.add_argument("query", type=str, nargs="?", help="Student query to be parsed")
    parser.add_argument("--provider", type=str, default=None, choices=["openai", "gemini", "ollama"], help="Model provider")
    args = parser.parse_args()

    if args.query:
        run_agent(args.query, llm_provider=args.provider)
    else:
        if app is None:
            print("\nError: FastAPI, Uvicorn, and Pydantic must be installed to run the web server.")
            print("Please run: pip install -r requirements.txt\n")
            sys.exit(1)
        
        import uvicorn
        print("\nStarting Registrar's Desk Web Server...")
        print("Point your browser to: http://localhost:3000\n")
        uvicorn.run(app, host="0.0.0.0", port=3000)

