# Module 7 — Build a Safe Multi-Tool AI Agent

## Project overview
This project builds a support-oriented AI assistant using LangChain, LangGraph, and Pydantic. It uses synthetic sample records and local knowledge documents. The agent selects tools, handles tool errors, applies safety checks, and stops after a maximum of four model turns.

## Project contents
- `00_setup_and_environment.ipynb` — environment and project setup
- `01_agent_foundations.ipynb` — agent foundations
- `02_tools_and_tool_calling.ipynb` — custom tools, validation, and tool calling
- `03_langgraph_workflow.ipynb` — graph workflow, routing, safety, and scenario demonstrations
- `agent_lab.py` — supporting tool implementations and helper functions
- `data/` — synthetic sample records, task data, and knowledge documents
- `graph_diagram.png` — exported LangGraph workflow diagram
- `scenario_outputs.txt` — recorded results for the eight required scenarios

## Requirements
Use a Python environment with the packages used by the notebooks and supporting code installed, including `langchain-core`, `langgraph`, `pydantic`, `ipython`, and `jupyter`.


## Run instructions
1. Keep `agent_lab.py`, the four notebooks, and the `data` folder together in the project directory.
2. Open the project directory in PyCharm or Jupyter.
3. Start with `00_setup_and_environment.ipynb`.
4. Run the notebooks in order: `00`, `01`, `02`, then `03`.
5. In `03_langgraph_workflow.ipynb`, run the graph setup cells before the scenario demonstration cells.
6. To launch the optional Streamlit interface, run `python -m streamlit run app.py` from the project directory.

## Safety and data notes
- The included records and policy documents are synthetic classroom data.
- Do not add API keys, passwords, or real sensitive employee information to the submission.
- The agent includes an allowlist, forbidden-action handling, tool-output screening, error handling, and a four-model-turn limit.

## Demonstrations
The eight required scenario names and their recorded test results are documented in `scenario_outputs.txt`. Run the relevant cells in `03_langgraph_workflow.ipynb` to reproduce the demonstrations.
