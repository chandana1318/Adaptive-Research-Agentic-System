# config.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from tavily import TavilyClient
from langchain_google_genai import ChatGoogleGenerativeAI
from neo4j import GraphDatabase

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# API AND SERVICE CONFIGURATION
# ============================================================================

# Retrieve API keys and database credentials from environment variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ============================================================================
# CLIENT INITIALIZATION
# ============================================================================

# Initialize LLM model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro"
)


# Initialize Tavily client for advanced web search capabilities
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

# Initialize Neo4j driver for knowledge graph interaction
# This class will be defined in the 'agents.py' file but the driver is initialized here
class Neo4jKnowledgeGraph:
    """Manages the Neo4j knowledge graph for storing research findings."""
    
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._create_constraints()
    
    def _create_constraints(self):
        """Create constraints and indexes for better performance."""
        with self.driver.session() as session:
            try:
                session.run("""
                    CREATE CONSTRAINT entity_name IF NOT EXISTS
                    FOR (e:Entity) REQUIRE e.name IS UNIQUE
                """)
                session.run("""
                    CREATE INDEX entity_type IF NOT EXISTS
                    FOR (e:Entity) ON (e.type)
                """)
            except Exception as e:
                print(f"Note: Constraints may already exist: {e}")
    
    def add_entity(self, name: str, entity_type: str, properties: dict = None):
        """Add an entity to the knowledge graph."""
        properties = properties or {}
        with self.driver.session() as session:
            query = """
                MERGE (e:Entity {name: $name})
                SET e.type = $entity_type,
                    e.created_at = datetime(),
                    e += $properties
                RETURN e
            """
            session.run(query, name=name, entity_type=entity_type, properties=properties)
    
    def add_relationship(self, entity1: str, entity2: str, relation_type: str, properties: dict = None):
        """Add a relationship between two entities."""
        properties = properties or {}
        with self.driver.session() as session:
            query = """
                MATCH (e1:Entity {name: $entity1})
                MATCH (e2:Entity {name: $entity2})
                MERGE (e1)-[r:RELATES {type: $relation_type}]->(e2)
                SET r += $properties,
                    r.created_at = datetime()
                RETURN r
            """
            session.run(query, entity1=entity1, entity2=entity2, 
                       relation_type=relation_type, properties=properties)
    
    def get_all_entities(self) -> list:
        """Get all entities from the graph."""
        with self.driver.session() as session:
            query = """
                MATCH (e:Entity)
                RETURN e.name as name, e.type as type
                LIMIT 100
            """
            result = session.run(query)
            return [record.data() for record in result]
    
    def find_patterns(self) -> list:
        """Find common patterns and clusters in the knowledge graph."""
        with self.driver.session() as session:
            query = """
                MATCH (e:Entity)-[r:RELATES]->(e2:Entity)
                WITH e.type as type1, r.type as relation, e2.type as type2, count(*) as frequency
                WHERE frequency > 1
                RETURN type1, relation, type2, frequency
                ORDER BY frequency DESC
                LIMIT 20
            """
            result = session.run(query)
            return [record.data() for record in result]
    
    def search_entities(self, keyword: str) -> list:
        """Search for entities containing a keyword."""
        with self.driver.session() as session:
            query = """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($keyword)
                OPTIONAL MATCH (e)-[r:RELATES]->(e2:Entity)
                RETURN e.name as name, e.type as type, 
                       collect(DISTINCT e2.name)[..5] as related
                LIMIT 10
            """
            result = session.run(query, keyword=keyword)
            return [record.data() for record in result]
    
    def store_feedback(self, hypothesis: str, feedback: str, rating: int):
        """Store user feedback for later retraining."""
        with self.driver.session() as session:
            query = """
                CREATE (f:Feedback {
                    hypothesis: $hypothesis,
                    feedback: $feedback,
                    rating: $rating,
                    timestamp: datetime()
                })
                RETURN f
            """
            session.run(query, hypothesis=hypothesis, feedback=feedback, rating=rating)
    
    def close(self):
        """Close the Neo4j connection."""
        self.driver.close()

# Instantiate the knowledge graph manager
kg = Neo4jKnowledgeGraph(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)