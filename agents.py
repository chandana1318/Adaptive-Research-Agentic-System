import re
import json
import operator
from typing import TypedDict, Annotated, List, Dict, Any
from langchain_core.messages import HumanMessage
from config import llm, tavily_client, kg, Neo4jKnowledgeGraph

# ============================================================================
# STATE DEFINITION
# ============================================================================
class ResearchState(TypedDict):
    """State for the research agent workflow."""
    research_goal: str
    research_plan: List[str]
    current_step: int
    search_queries: List[str]
    search_results: List[Dict]
    extracted_entities: List[Dict]
    extracted_relationships: List[Dict]
    hypotheses: List[str]
    validated_hypotheses: List[Dict]
    final_report: str
    messages: Annotated[List, operator.add]
    feedback: Dict[str, Any]
    iteration_count: int
    max_iterations: int

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def extract_json_from_response(response_text: str) -> str:
    """Extract JSON from response, handling code blocks and various formats."""
    json_patterns = [
        r'```json\s*(\{.*?\})\s*```',
        r'```\s*(\{.*?\})\s*```',
        r'(\{[^`]*\})',
    ]
    for pattern in json_patterns:
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            return match.group(1).strip()
    return response_text.strip()

def parse_json_with_retry(llm, prompt: str, max_retries: int = 3) -> Dict:
    """Parse JSON from LLM response with retry logic."""
    for attempt in range(max_retries):
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            json_str = extract_json_from_response(response.content)
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError as e:
            print(f" JSON parse error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                prompt = f"""{prompt}\n\nIMPORTANT: Your previous response had invalid JSON. Please provide ONLY valid JSON."""
            else:
                print(" ⚠️ Failed to parse JSON after retries, returning empty structure")
                return {"entities": [], "relationships": []}
    return {"entities": [], "relationships": []}

# ============================================================================
# AGENT IMPLEMENTATIONS
# ============================================================================
class PlannerAgent:
    def plan(self, state: ResearchState) -> ResearchState:
        print("\n🧭 PLANNER AGENT: Creating research plan...")
        prompt = f"""You are a research planner. Given a research goal, create a detailed step-by-step plan.
Research Goal: {state['research_goal']}
Create a plan with 5-7 specific, actionable steps. Format as a numbered list.
Plan:"""
        response = llm.invoke([HumanMessage(content=prompt)])
        steps = [step.strip() for step in re.findall(r'\d+\.\s*(.+)', response.content)]
        state['research_plan'] = steps
        state['messages'].append({"role": "planner", "content": f"Created plan with {len(steps)} steps"})
        print(f"✓ Created plan with {len(steps)} steps")
        return state

class WebDiscoveryAgent:
    def discover(self, state: ResearchState) -> ResearchState:
        print("\n🌐 WEB DISCOVERY AGENT: Searching the web...")
        prompt = f"""Generate 3-5 specific search queries to research: {state['research_goal']}
Format as a simple list, one query per line.
Queries:"""
        response = llm.invoke([HumanMessage(content=prompt)])
        queries = [q.strip('- ').strip() for q in response.content.split('\n') if q.strip()]
        state['search_queries'] = queries[:5]
        all_results = []
        for query in state['search_queries']:
            print(f" 🔍 Searching: {query}")
            try:
                results = tavily_client.search(query=query, max_results=5, search_depth="advanced")
                for result in results.get('results', []):
                    all_results.append({'query': query, 'content': result.get('content', ''), 'url': result.get('url', '')})
            except Exception as e:
                print(f" ⚠️ Error searching '{query}': {e}")
        state['search_results'] = all_results[:15]
        state['messages'].append({"role": "web_discovery", "content": f"Found {len(state['search_results'])} results"})
        print(f"✓ Found {len(state['search_results'])} relevant results")
        return state

class KnowledgeGraphBuilderAgent:
    def build(self, state: ResearchState) -> ResearchState:
        print("\n🧩 KNOWLEDGE GRAPH BUILDER: Extracting entities and relationships...")
        entities, relationships = [], []
        for idx, result in enumerate(state['search_results'][:10]):
            print(f" Processing result {idx + 1}/10...")
            prompt = f"""Extract key entities and relationships from this text about {state['research_goal']}.
Text: {result['content']}
Respond with ONLY valid JSON in this format:
```json
{{
    "entities": [{{"name": "...", "type": "..."}}],
    "relationships": [{{"entity1": "...", "relation": "...", "entity2": "..."}}]
}}
```"""
            data = parse_json_with_retry(llm, prompt)
            for entity in data.get('entities', []):
                if entity.get('name') and entity.get('type'):
                    kg.add_entity(entity['name'], entity['type'], {'source': result['url']})
                    entities.append(entity)
            for rel in data.get('relationships', []):
                if rel.get('entity1') and rel.get('entity2') and rel.get('relation'):
                    kg.add_relationship(rel['entity1'], rel['entity2'], rel['relation'], {'source': result['url']})
                    relationships.append(rel)
        state['extracted_entities'] = entities
        state['extracted_relationships'] = relationships
        state['messages'].append({"role": "kg_builder", "content": f"Extracted {len(entities)} entities, {len(relationships)} relationships"})
        print(f"✓ Extracted {len(entities)} entities and {len(relationships)} relationships")
        return state

class HypothesisAgent:
    def hypothesize(self, state: ResearchState) -> ResearchState:
        print("\n🧠 HYPOTHESIS AGENT: Generating hypotheses...")
        patterns = kg.find_patterns()
        patterns_text = "\n".join([f"- {p['type1']} {p['relation']} {p['type2']} (freq: {p['frequency']})" for p in patterns])
        prompt = f"""Based on research about "{state['research_goal']}", analyze these patterns to generate insights.
Patterns:
{patterns_text}
Generate 3-5 testable hypotheses. Format as a numbered list.
Hypotheses:"""
        response = llm.invoke([HumanMessage(content=prompt)])
        hypotheses = [h.strip() for h in re.findall(r'\d+.\s*(.+)', response.content)]
        state['hypotheses'] = hypotheses
        state['messages'].append({"role": "hypothesis", "content": f"Generated {len(hypotheses)} hypotheses"})
        print(f"✓ Generated {len(hypotheses)} hypotheses")
        return state

class EvaluatorAgent:
    def evaluate(self, state: ResearchState) -> ResearchState:
        print("\n🧮 EVALUATOR AGENT: Validating hypotheses...")
        validated = []
        for hypothesis in state['hypotheses']:
            prompt = f"""Evaluate this hypothesis: "{hypothesis}"
Rate it on validity, specificity, and novelty (1-10). Provide a brief assessment and confidence score (1-10).
Respond with ONLY valid JSON:
```json
{{
    "validity": int, "specificity": int, "novelty": int,
    "confidence": int, "assessment": "..."
}}
```"""
            evaluation = parse_json_with_retry(llm, prompt)
            validated.append({'hypothesis': hypothesis, 'evaluation': evaluation})
        state['validated_hypotheses'] = validated
        state['messages'].append({"role": "evaluator", "content": f"Validated {len(validated)} hypotheses"})
        print(f"✓ Validated {len(validated)} hypotheses")
        return state

class ReportSynthesizer:
    def synthesize(self, state: ResearchState) -> ResearchState:
        print("\n📝 REPORT SYNTHESIZER: Creating final report...")
        hypotheses_text = "\n\n".join([f"{idx + 1}. {h['hypothesis']}\n Confidence: {h['evaluation'].get('confidence', 5)}/10" for idx, h in enumerate(state['validated_hypotheses'])])
        prompt = f"""Create a research report on: {state['research_goal']}
Key Findings:
{hypotheses_text}
Structure the report with an Executive Summary, Key Insights, Supporting Evidence, and Conclusions.
Report:"""
        response = llm.invoke([HumanMessage(content=prompt)])
        state['final_report'] = response.content
        state['messages'].append({"role": "synthesizer", "content": "Final report created"})
        print("✓ Final report created")
        return state