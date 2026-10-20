# ATLAS: Agentic AI for Discrete-Event Simulation & Animated Digital Twins

> **M.Tech Project (Stage 1) Dissertation — IIT Bombay**  
> **Department of Industrial Engineering and Operations Research (IEOR)**  
> **Author:** Aravind Kumar V | **Supervisor:** Prof. Jayendran Venkateswaran  
> **Repository:** [https://github.com/aravind170300/ATLAS](https://github.com/aravind170300/ATLAS)

**ATLAS** (Autonomous multi-agenT framework for intent-driven discrete-event simulation synthesis and 2D animated digital twin animation) translates unstructured natural-language industrial requirements into mathematically verified SimPy discrete-event simulations and interactive 2D animated digital twins via `vidigi` — with zero manual coding required.

---

## 🚀 Quick Start

```bash
# 1. Clone and enter the project
cd simpy_vidigi_project

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install vidigi from source
pip install git+https://github.com/hsma-programme/vidigi.git

# 5. Set up environment
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY

# 6. Launch the app
streamlit run app.py
```

---

## 📁 Project Structure

```
simpy_vidigi_project/
├── app.py                     # Main Streamlit UI entry point
├── .streamlit/config.toml     # Light mode theme configuration
├── requirements.txt
│
├── config/
│   ├── model_config.yaml      # LLM provider & model settings
│   └── settings.yaml          # Simulation defaults & pipeline tuning
│
├── schema/
│   └── simulation_ir.json     # Formal JSON Schema for Simulation IR
│
├── prompts/                   # Agent system prompts (decoupled from code)
│   ├── analyst_system.md
│   ├── coder_system.md
│   ├── debugger_feedback.md
│   └── analytics_summary.md
│
├── src/
│   ├── state.py               # PipelineState dataclass (shared truth)
│   ├── pipeline.py            # Master orchestrator (5-agent loop)
│   ├── agents/
│   │   ├── analyst_agent.py   # Agent 1: NL → Simulation IR
│   │   ├── spatial_agent.py   # Agent 2: IR → x,y coordinates
│   │   ├── coder_agent.py     # Agent 3: IR → SimPy + Vidigi code
│   │   ├── verifier_agent.py  # Agent 4: Execute & self-heal
│   │   └── analytics_agent.py # Agent 5: KPIs & dashboard
│   └── engine/
│       ├── layout_solver.py   # Geometric collision-free layout math
│       ├── prompt_loader.py   # Loads & injects variables into prompts/
│       └── template_manager.py# Verified SimPy code skeletons
│
├── ui/
│   ├── components/            # Streamlit UI panel components
│   │   ├── chat_panel.py
│   │   ├── agent_triage.py
│   │   ├── code_editor.py
│   │   ├── animation_viewer.py
│   │   ├── analytics_dashboard.py
│   │   └── ir_inspector.py
│   └── styles/theme.css       # Custom light-mode CSS
│
├── examples/                  # Ready-to-run scenario IRs
│   ├── mm1_queue.json
│   ├── hospital_er.json
│   └── tandem_factory.json
│
├── tests/                     # Pytest test suite
└── outputs/                   # Generated files (code, HTML, reports)
```

---

## 🎛️ UI Overview

| Tab | Purpose |
|-----|---------|
| 🤖 **Studio** | Chat with the AI pipeline; live agent triage panel |
| 📝 **Code** | View/edit the generated SimPy simulation code |
| 🎬 **Animation** | Embedded interactive Vidigi animation |
| 📊 **Analytics** | KPI cards + Plotly charts (queue, utilization, cycle time) |
| 🔬 **IR Inspector** | JSON intermediate representation viewer & validator |

---

## 📐 5-Agent Pipeline

```
User Prompt → [1. Analyst] → [2. Spatial] → [3. Coder] → [4. Verifier] → [5. Analytics] → Dashboard
                  ↓                ↓              ↓              ↓
              IR JSON         x,y layout     SimPy code     Event log
```

---

## 🧪 Evaluation Benchmarks

- **M/M/1 Queue**: MAPE < 5% vs. analytical Wq
- **M/M/c Multi-server**: Erlang-C convergence
- **Jackson Tandem Network**: 3-station flow balance
- **Priority Queue**: Non-preemptive tier separation

---

## 📚 References

- [SimPy Documentation](https://simpy.readthedocs.io/)
- [Vidigi GitHub](https://github.com/hsma-programme/vidigi)
- Implementation Plan: `../simpy_vidigi_plan/simpy_vidigi_plan/implementation_plan.md`
