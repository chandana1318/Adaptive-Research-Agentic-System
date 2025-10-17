# Autonomous AI Research Assistant with LangGraph and Streamlit

This project is an advanced Autonomous AI Research Assistant designed to automate the entire research lifecycle. Users can input a research goal, and the system will autonomously create a plan, browse the web for information, construct a knowledge graph, generate hypotheses, and synthesize a final, comprehensive report. The application is built using Streamlit for an interactive user interface and LangGraph to orchestrate a multi-agent system where specialized AI agents collaborate to achieve the research goal.

## 🚀 Features

*   **Autonomous Operation**: Simply provide a high-level research goal, and the AI agents will handle the rest.
*   **Multi-Agent Workflow**: Utilizes a sophisticated workflow where different agents are responsible for planning, web discovery, knowledge extraction, hypothesis generation, and reporting.
*   **Dynamic Knowledge Graph**: Automatically builds a Neo4j knowledge graph from the research findings to identify key patterns and relationships.
*   **Interactive Chatbot**: After the research is complete, an interactive chatbot allows you to ask follow-up questions about the findings, with answers contextualized by the report and knowledge graph.
*   **Extensible and Modular**: Built with LangGraph, making it easy to modify, extend, or reconfigure the research workflow.
*   **User-Friendly Interface**: A clean and simple web interface powered by Streamlit.

## ⚙️ How It Works

The core of the application is a stateful graph-based workflow defined using LangGraph. Each node in the graph represents a specialized AI agent responsible for a specific task.

1.  **Planner Agent**: Takes the user's research goal and formulates a step-by-step research plan.
2.  **Web Discovery Agent**: Generates relevant search queries from the research goal and uses the Tavily search API to gather up-to-date information from the web.
3.  **Knowledge Graph Builder Agent**: Processes the search results to extract key entities and the relationships between them. This structured data is then populated into a Neo4j graph database.
4.  **Hypothesis Agent**: Analyzes the patterns and connections within the knowledge graph to generate insightful and testable hypotheses.
5.  **Evaluator Agent**: Critically assesses the generated hypotheses for validity, novelty, and specificity, assigning a confidence score to each.
6.  **Report Synthesizer**: Synthesizes all the validated findings and hypotheses into a well-structured, human-readable research report.

The entire process is visualized in the Streamlit app, which finally presents the report and an interactive chatbot for further exploration.

## 🛠️ Getting Started

Follow these steps to set up and run the project locally.

### Prerequisites

*   Python 3.8+
*   Access to a Neo4j instance (either local or a cloud-based AuraDB).
*   API Keys for:
    *   Google (for the Gemini model)
    *   Tavily AI

### 1. Clone the Repository

```bash
git clone https://github.com/chandana1318/Adaptive-Research-Agentic-System.git
```

### 2. Install Dependencies

It's recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
pip install streamlit langgraph langchain langchain_google_genai neo4j tavily-python python-dotenv
```

### 3. Configure Environment Variables

Create a `.env` file in the root directory of the project and populate it with your credentials and API keys.

```env
# .env

# LLM and Search API Keys
GOOGLE_API_KEY="YOUR_GOOGLE_API_KEY"
TAVILY_API_KEY="YOUR_TAVILY_API_KEY"

# Neo4j Database Credentials
NEO4J_URI="bolt://your-neo4j-instance-uri:7687"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="YOUR_NEO4J_PASSWORD"
```

### 4. Run the Application

Once the setup is complete, you can launch the Streamlit app with the following command:

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your web browser to start using the research assistant.

## Usage

1.  **Enter Research Goal**: In the sidebar, type the topic you want to research into the text area.
2.  **Configure Iterations**: Set the maximum number of research cycles (the default is 1).
3.  **Start Research**: Click the "Start Research" button to begin the process.
4.  **View Report**: Once the research is complete, a final report will be displayed in an expandable section.
5.  **Chat with Findings**: Use the chatbot at the bottom of the page to ask specific questions about the report or the data gathered.

## 📂 File Structure

```
├── app.py                # The main Streamlit application logic
├── agents.py             # Contains the implementation of all AI agents
├── config.py             # Handles configuration, API clients, and the Neo4j connection
├── .env                  # Stores all your secret keys and credentials(not committed)
├── requirements.txt       # contains all the requirements
└── README.md             # This file
```

## 🔧 Customization

This project is highly customizable:

*   **Swap LLMs**: To use a different language model (e.g., one from Groq or Anthropic), simply update the `llm` variable in `config.py`.
*   **Modify Agent Behavior**: The prompts and logic for each agent are clearly defined in `agents.py`. You can edit these prompts to change how an agent behaves—for instance, to alter the format of the final report or the criteria for evaluating hypotheses.
*   **Adjust the Workflow**: The research workflow is defined in the `create_research_workflow()` function in `app.py`. You can easily add new agent nodes, remove existing ones, or change the connections between them to create new research processes.