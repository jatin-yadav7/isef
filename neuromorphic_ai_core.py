# neuromorphic_ai_core.py
"""
Industrial-Grade Neuromorphic AI Core System

This is the main orchestration layer for a self-evolving AI system designed to run
on neuromorphic hardware. It integrates multiple specialized modules for knowledge
representation, reasoning, memory management, learning, I/O, monitoring, and secure
code evolution.

Architecture Overview:
- Knowledge Graph: Semantic knowledge representation and reasoning
- Reasoning Engine: Logical inference and analogical reasoning
- Memory Manager: Multi-tiered memory system (long-term, working, procedural)
- Symbolic Learner: Natural language parsing and symbolic representation
- Learning Controller: Orchestrated learning processes and curriculum management
- I/O Interface: Multi-modal data ingestion and output generation
- Self Monitor: Comprehensive system monitoring and alerting
- Code Evolution: Safe, controlled code modification and evolution
"""
import spacy
nlp = spacy.load("en_core_web_sm")
import asyncio
import logging
import signal
import sys
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import json
import os
import requests
import hashlib
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
import threading


# Import all the modular libraries we've created
from knowledge_graph import KnowledgeGraph
from knowledge_graph.types import Concept, Relation
from reasoning_engine import ReasoningEngine
from reasoning_engine.types import QueryResult
from memory_manager import MemoryManager
from memory_manager.types import MemoryItem, PriorityLevel
from symbolic_learner import SymbolicLearner
from symbolic_learner.types import ParsedStructure
from learning_controller import LearningController
from learning_controller.types import LearningResult, LearningPriority
from io_interface import IOInterface
from io_interface.types import InputData, OutputData, SensorData
from self_monitor import SelfMonitor
from self_monitor.types import LogLevel, SystemState
from code_evolution import CodeEvolutionHandler
from code_evolution.types import CodeChange, ChangeType

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('neuromorphic_ai.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class SystemMode(Enum):
    """Operational modes for the AI system."""
    INITIALIZING = "initializing"
    LEARNING = "learning"
    REASONING = "reasoning"
    EVOLVING = "evolving"
    MAINTENANCE = "maintenance"
    SHUTDOWN = "shutdown"

import spacy
import re
from typing import List, Tuple, Dict, Any

class AdvancedNLPProcessor:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            # Fallback if model not installed
            import subprocess
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
    
    def extract_entities_and_relations(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract subject-relation-object triples from text."""
        doc = self.nlp(text)
        triples = []
        
        # Pattern-based extraction
        patterns = [
            (r"(.+?)\s+(is|are|was|were)\s+(a|an)?\s*(.+)", "is_a"),
            (r"(.+?)\s+(has|have)\s+(.+)", "has"),
            (r"(.+?)\s+(can|could|may|might)\s+(.+)", "can"),
            (r"(.+?)\s+(belongs to|part of)\s+(.+)", "part_of")
        ]
        
        for pattern, relation_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                subject = match.group(1).strip()
                obj = match.group(len(match.groups())).strip()
                triples.append((subject, relation_type, obj))
        
    def extractentitiesandrelations(self, text: str):
        doc = self.nlp(text)
        triples = []

        # Use spaCy's built-in noun_chunks to find richer subjects/objects
        noun_chunks = list(doc.noun_chunks)
    
        for sent in doc.sents:
            subject = None
            predicate = None
            obj = None

            for token in sent:
                # Catch both direct and indirect subjects/objects
                if "subj" in token.dep_:
                    subject = token
                if token.dep_ == "ROOT":
                    predicate = token
                if "obj" in token.dep_:
                    obj = token

            # Traverse up for noun chunks if available
            subj_text = subject.text if subject else None
            obj_text = obj.text if obj else None
        
            # Find more descriptive phrases for subject/object if noun_chunks exist
            for chunk in noun_chunks:
                if subject and subject.text in chunk.text:
                    subj_text = chunk.text
                if obj and obj.text in chunk.text:
                    obj_text = chunk.text
        
            if subj_text and predicate and obj_text:
                triples.append({
                    "subject": subj_text,
                    "predicate": predicate.lemma_,
                    "object": obj_text
                })

        # [NEW!] Also use dependency tree for relative clauses, e.g., "who", "which"
        for token in doc:
            # Extract "X who/that/which did Y" patterns (relative clause)
            if token.dep_ == "relcl":  # relative clause verb
                relcl_verb = token
                left = [w for w in token.head.lefts]
                entity = token.head.text
                # Get direct object of relcl, if any
                relcl_obj = None
                for child in token.children:
                    if "obj" in child.dep_:
                        relcl_obj = child.text
                if entity and relcl_verb:
                    triples.append({
                        "subject": entity,
                        "predicate": relcl_verb.lemma_,
                        "object": relcl_obj if relcl_obj else ""
                    })
        return triples


class NeuromorphicNode:
    """Represents a neuromorphic computing node."""


    def __init__(self, node_id: str, capabilities: List[str]):
        self.node_id = node_id
        self.capabilities = capabilities
        self.status = "inactive"
        self.load = 0.0
        self.last_heartbeat = datetime.now()
        self.assigned_tasks: Set[str] = set()
        self.system_metrics = {"reasoning_cycles": 0, "learning_cycles": 0}

    async def perform_reasoning_cycle(self):
        """Temporary stub for reasoning until implemented."""
        # You can later integrate reasoning_engine here
        await asyncio.sleep(0.1)  # simulate reasoning time
        self.system_metrics["reasoning_cycles"] += 1


    def update_heartbeat(self):
        """Update node heartbeat."""
        self.last_heartbeat = datetime.now()
        self.status = "active"
    
    def assign_task(self, task_id: str):
        """Assign a task to this node."""
        self.assigned_tasks.add(task_id)
        self.load = min(1.0, self.load + 0.1)
    
    def complete_task(self, task_id: str):
        """Mark a task as completed."""
        self.assigned_tasks.discard(task_id)
        self.load = max(0.0, self.load - 0.1)


@dataclass
class NeuralTask:
    """Represents a computational task in the neuromorphic system."""
    task_id: str
    task_type: str
    priority: int
    data: Any
    assigned_node: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    status: str = "pending"
    result: Any = None


class NeuromorphicScheduler:
    """Task scheduler for neuromorphic computing nodes."""
    
    def __init__(self):
        self.nodes: Dict[str, NeuromorphicNode] = {}
        self.task_queue: List[NeuralTask] = []
        self.completed_tasks: List[NeuralTask] = []
        self.lock = threading.RLock()
    
    def register_node(self, node_id: str, capabilities: List[str]):
        """Register a neuromorphic computing node."""
        with self.lock:
            self.nodes[node_id] = NeuromorphicNode(node_id, capabilities)
            logger.info(f"Registered neuromorphic node: {node_id}")
    
    def submit_task(self, task: NeuralTask) -> bool:
        """Submit a task for execution."""
        with self.lock:
            self.task_queue.append(task)
            self._schedule_tasks()
            return True
    
    def _schedule_tasks(self):
        """Schedule tasks to available nodes."""
        # Sort tasks by priority
        self.task_queue.sort(key=lambda x: x.priority, reverse=True)
        
        for task in self.task_queue[:]:  # Create a copy to iterate
            if task.status != "pending":
                continue
                
            # Find best node for this task
            best_node = self._find_best_node(task)
            if best_node:
                best_node.assign_task(task.task_id)
                task.assigned_node = best_node.node_id
                task.status = "assigned"
                logger.debug(f"Assigned task {task.task_id} to node {best_node.node_id}")
    
    def _find_best_node(self, task: NeuralTask) -> Optional[NeuromorphicNode]:
        """Find the best node for a task."""
        available_nodes = [node for node in self.nodes.values() 
                          if node.status == "active" and node.load < 0.8]
        
        if not available_nodes:
            return None
            
        # Simple load balancing - assign to least loaded node
        return min(available_nodes, key=lambda x: x.load)
    
    def complete_task(self, task_id: str, result: Any = None):
        """Mark a task as completed."""
        with self.lock:
            for task in self.task_queue:
                if task.task_id == task_id and task.status == "assigned":
                    task.status = "completed"
                    task.completed_at = datetime.now()
                    task.result = result
                    self.completed_tasks.append(task)
                    self.task_queue.remove(task)
                    
                    # Update node
                    if task.assigned_node and task.assigned_node in self.nodes:
                        self.nodes[task.assigned_node].complete_task(task_id)
                    
                    logger.debug(f"Completed task {task_id}")
                    break
    
    def get_node_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all nodes."""
        with self.lock:
            return {
                node_id: {
                    "status": node.status,
                    "load": node.load,
                    "tasks": len(node.assigned_tasks),
                    "last_heartbeat": node.last_heartbeat.isoformat()
                }
                for node_id, node in self.nodes.items()
            }
    
    def get_system_load(self) -> float:
        """Get overall system load."""
        with self.lock:
            if not self.nodes:
                return 0.0
            return sum(node.load for node in self.nodes.values()) / len(self.nodes)

class NeuromorphicSelfMonitor:
    """Monitors internal AI state, performance, and integrity."""
    def __init__(self):
        self.status_log = []

    def log_change(self, message):
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] {message}"
        self.status_log.append(entry)
        print(entry)

    def get_recent(self, n=5):
        return self.status_log[-n:]




class NeuromorphicAICore:
    """
    Main orchestrator class for the industrial-grade neuromorphic AI system.
    
    This class integrates all subsystems and manages the AI's lifecycle,
    learning processes, reasoning, and system monitoring on neuromorphic hardware.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the Neuromorphic AI system.
        
        Args:
            config_path: Path to configuration file (optional)
        """
        self.knowledge_graph = KnowledgeGraph(name="CoreKnowledgeGraph")
        self.self_monitor = NeuromorphicSelfMonitor()
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path) if config_path else {}
        self.mode = SystemMode.INITIALIZING
        self.is_running = False
        self.shutdown_event = asyncio.Event()
        self.system_metrics={
            "learning_cycles": 0,
            "knowledge_growth": 0,
            "errors": 0,
            "reasoning_cycles": 0,
            "evolution_events": 0,
        }
        self.systemmetrics = self.system_metrics
    relation_patterns = [
        "is a", "created", "revolves around", "lives in", "part of",
        "belongs to", "capital of", "won", "invented", "likes", "born in",
        "works with", "is part of", "is known for"
    ]
    relation_regex = '|'.join(re.escape(rel) for rel in relation_patterns)

    async def process_input(self, user_input: str) -> str:
        statement = user_input.strip().rstrip('.')
        m = re.match(rf"^(.+?)\s+({self.relation_regex})\s+(.+)$", statement, re.IGNORECASE)
        if m:
            subject, relation, obj = m.group(1).strip(), m.group(2).strip().replace(' ', '_').lower(), m.group(3).strip()
            try:
                # Make sure both subject and obj exist before adding the relation
                if not self.knowledge_graph.has_concept(subject):
                    self.knowledge_graph.add_concept(subject)
                if not self.knowledge_graph.has_concept(obj):
                    self.knowledge_graph.add_concept(obj)
                self.knowledge_graph.add_relation(subject, relation, obj)
                return f"Learned: {statement}"
            except Exception as e:
                return f"✗ Learning failed (KG update error): {e}"

        # After NLP parsing with spaCy
        doc = nlp(statement)

        # Extract subject-object pairs
        for token in doc:
            if token.dep_ == "nsubj":  # subject
                # Build the full subject phrase including possessives
                subject_parts = []
        
                # Check if there's a possessive modifier (my, your, his, her)
                for child in token.children:
                    if child.dep_ == "poss":
                        subject_parts.append(child.text.lower())
        
                # Add the main noun
                subject_parts.append(token.text.lower())
                subject = "_".join(subject_parts) if len(subject_parts) > 1 else subject_parts[0]
        
                # Find the object
                for child in token.head.children:
                    if child.dep_ in ("attr", "dobj"):  # attribute or direct object
                        obj = child.text.lower()
                        # Store the relation
                        try:
                            if not self.knowledge_graph.has_concept(subject):
                                self.knowledge_graph.add_concept(subject)
                            if not self.knowledge_graph.has_concept(obj):
                                self.knowledge_graph.add_concept(obj)
                            self.knowledge_graph.add_relation(subject, "is", obj)
                            logger.info(f"Learned: {subject} is {obj}")
                            return f"Learned: {subject.replace('_', ' ')} is {obj}"
                        except Exception as e:
                            logger.error(f"Failed to store relation: {e}")


    async def query_knowledge(self, question: str) -> str:
        """Query the knowledge graph."""
        try:
            doc = nlp(question)
        
            # Extract ALL possible subject variations
            subjects_to_try = []
        
            for token in doc:
                if token.pos_ == "NOUN":
                    # Build variations: with and without possessive
                    subject_parts = []
                    has_possessive = False
                
                    # Check for possessive modifier
                    for child in token.children:
                        if child.dep_ == "poss":
                            subject_parts.append(child.text.lower())
                            has_possessive = True
                
                    # Add the noun
                    subject_parts.append(token.text.lower())
                
                    if has_possessive:
                        # Try both "my_name" and just "name"
                        subjects_to_try.append("_".join(subject_parts))
                        subjects_to_try.append(token.text.lower())
                    else:
                        subjects_to_try.append(token.text.lower())
        
            # Try to find any match in the graph
            if hasattr(self.knowledge_graph, 'graph'):
                graph = self.knowledge_graph.graph
            
                for subject in subjects_to_try:
                    if subject in graph:
                        for neighbor in graph.neighbors(subject):
                            edge_data = graph.get_edge_data(subject, neighbor)
                            if edge_data and edge_data.get('relation') == 'is':
                                return str(neighbor)
                            elif neighbor != subject:
                                return str(neighbor)
                                
            return "I don't know yet. Teach me!"
        
        except Exception as e:
            logger.error(f"Query error: {e}")
            return "I don't know yet. Teach me!"





    def _load_config(self, config_path):
        """Load configuration file safely."""
        import json, os
        try:
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            return config
        except Exception as e:
            print(f"[ERROR] Failed to load config: {e}")
            return {}

    def get_system_status(self) -> dict:
        """
        Returns key metrics and status for GUI dashboard.
        """
        return {
            "mode": getattr(self, "mode", None),
            "is_running": getattr(self, "is_running", None),
            "metrics": getattr(self, "system_metrics", {}),
            "uptime": time.time() - getattr(self, "_start_time", time.time()),
            "errors": getattr(self, "system_metrics", {}).get("errors", 0),
            "pending_approvals": len(getattr(self, "pending_approvals", [])),
            "evolution_events": getattr(self, "system_metrics", {}).get("evolution_events", 0),
            "cluster_status": getattr(self, "scheduler", None) and self.scheduler.get_node_status() or {},
        }



    async def start_system(self):
        """Boot up the neuromorphic AI core and all connected subsystems."""
        try:
        
            self.self_monitor.log_change("Starting Neuromorphic AI Core...")
            await asyncio.sleep(0.5)  # simulate startup delay

            # Example: initialize nodes or clusters if your code defines them
            if hasattr(self, 'scheduler'):
                self.self_monitor.log_change("Scheduler found — initializing...")
                await asyncio.sleep(0.2)

        
            self.self_monitor.log_change("System successfully started.")
        except Exception as e:
            if self.self_monitor:
                self.self_monitor.log_change(f"Startup failed: {e}")
            raise


        # Initialize subsystems
        self.knowledge_graph: Optional[KnowledgeGraph] = None
        self.reasoning_engine: Optional[ReasoningEngine] = None
        self.memory_manager: Optional[MemoryManager] = None
        self.symbolic_learner: Optional[SymbolicLearner] = None
        self.learning_controller: Optional[LearningController] = None
        self.io_interface: Optional[IOInterface] = None
        self.self_monitor: Optional[SelfMonitor] = None
        self.code_evolution: Optional[CodeEvolutionHandler] = None
        self.neural_load = 0.0  # current neural processing load placeholder

        # Async task for handling user input
        self.input_handler_task: Optional[asyncio.Task] = None

        # Async task for dashboard updates
        self.dashboard_task: Optional[asyncio.Task] = None


        # Neuromorphic infrastructure
        self.scheduler = NeuromorphicScheduler()
        self.neural_tasks: Dict[str, NeuralTask] = {}
        
        # System state tracking
        self.system_metrics = {
            "neural_load": 0.0,
            "memory_usage": 0.0,
            "learning_rate": 0.0,
            "reasoning_efficiency": 0.0,
            "knowledge_growth": 0.0,
            "code_evolution_rate": 0.0,
            "cluster_health": "unknown",
            "uptime": 0.0,
            "learning_cycles": 0,
            "reasoning_cycles": 0,
            "processed_inputs": 0,
            "security_checks": 0,
            "errors": 0,
            "evolution_events": 0
        }
        self.system_metrics.update({
            "learning_cycles": 0,
            "processed_inputs": 0,
            "knowledge_growth": 0.0
        })

        
        # Async task management
        self.main_loop_task: Optional[asyncio.Task] = None
        self.learning_task: Optional[asyncio.Task] = None
        self.reasoning_task: Optional[asyncio.Task] = None
        self.monitoring_task: Optional[asyncio.Task] = None
        self.evolution_task: Optional[asyncio.Task] = None
        
        # Data queues
        self.input_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
        self.learning_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
        self.reasoning_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
        self.output_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
        
        # Human-in-the-loop approval system
        self.pending_approvals: Dict[str, Dict[str, Any]] = {}
        self.approval_lock = threading.Lock()
        
        # Evolution tracking
        self.evolution_history: List[Dict[str, Any]] = []
        self.last_evolution_check = datetime.now()
        
        # Performance tracking
        self.performance_metrics = {
            "task_completion_times": [],
            "reasoning_latencies": [],
            "learning_efficiencies": [],
            "memory_access_patterns": []
        }
        
        logger.info("NeuromorphicAICore instance created")

    def update_neural_load(self):
        # Example logic, update with real stats later
        import random
        self.neural_load = random.uniform(0.1, 1.0)

    async def shutdown(self):
        """Gracefully shutdown the AI system."""
        self.logger.info("Initiating system shutdown...")
        # Set shutdown flags and stop background threads/tasks
        self.is_running = False
        if hasattr(self, 'shutdown_event'):
            self.shutdown_event.set()
        # Save state if needed (optional)
        if hasattr(self, 'savestate'):
            try:
                await asyncio.get_event_loop().run_in_executor(None, self.savestate)
                self.logger.info("System state saved")
            except Exception as e:
                self.logger.error(f"Error saving state: {e}")
        # Add any cleanup for IO, plugins, etc. here if you have them
        print("Neuromorphic AI system has been shut down gracefully.")


    async def shutdown(self):
        # Set shutdown flags, close threads/resources, log if needed
        self.is_running = False
        if hasattr(self, 'shutdown_event'):
            self.shutdown_event.set()
        # Optional: await cleanup tasks here
        print("Neuromorphic AI system is shutting down gracefully.")

async def _input_loop(self):
    """
    Continuously read user input (console or io_interface), route questions
    to reasoning and statements to learning queue.
    """
    logger.info("Starting input loop...")
    while self.is_running and not self.shutdown_event.is_set():
        try:
            user_input = None
            # Prefer configured IO interface
            if self.io_interface:
                getter = getattr(self.io_interface, "get_next_input", None)
                if callable(getter):
                    if asyncio.iscoroutinefunction(getter):
                        user_input = await getter()
                    else:
                        user_input = await asyncio.to_thread(getter)

            # Fallback to console input (non-blocking via thread)
            if user_input is None:
                user_input = await asyncio.to_thread(input, "\nYou: ")

            # Normalize
            if isinstance(user_input, str):
                text = user_input.strip()
            else:
                text = str(user_input).strip()

            if not text:
                await asyncio.sleep(0.05)
                continue

            # shutdown command
            if text.lower() in ("exit", "quit", "stop"):
                await self.shutdown()
                break

            # Questions -> reasoning path
            is_question = text.endswith("?") or text.lower().startswith((
                "what ", "who ", "where ", "when ", "why ", "how "
            ))
            if is_question:
                # send to reasoning engine (async if possible) and output the answer
                try:
                    if self.reasoning_engine and hasattr(self.reasoning_engine, "query"):
                        if asyncio.iscoroutinefunction(self.reasoning_engine.query):
                            ans_obj = await self.reasoning_engine.query(text)
                        else:
                            ans_obj = await asyncio.to_thread(self.reasoning_engine.query, text)
                        # ans_obj might be a string or an object with .answer
                        answer = getattr(ans_obj, "answer", None) or str(ans_obj)
                    else:
                        # fallback to simple QA helper
                        answer = await self.answer_question(text)
                except Exception as e:
                    logger.exception("Error answering question")
                    answer = f"(error answering: {e})"

                # send answer out
                if self.io_interface and hasattr(self.io_interface, "send_output"):
                    send = getattr(self.io_interface, "send_output")
                    if asyncio.iscoroutinefunction(send):
                        await send(answer)
                    else:
                        await asyncio.to_thread(send, answer)
                else:
                    print("AI (answer):", answer)
                # do not add questions to learning queue
                continue

            # Else treat as training / statement -> learning queue
            await self.learning_queue.put(text)
            self.system_metrics["processed_inputs"] += 1

            # optionally echo
            if self.io_interface and hasattr(self.io_interface, "send_output"):
                send = getattr(self.io_interface, "send_output")
                if asyncio.iscoroutinefunction(send):
                    await send(f"AI: I heard: {text}")
                else:
                    await asyncio.to_thread(send, f"AI: I heard: {text}")
            else:
                print(f"AI: I heard: {text}")

        except asyncio.CancelledError:
            logger.info("Input loop cancelled")
            break
        except Exception as e:
            logger.exception(f"Input loop error: {e}")
            self.system_metrics["errors"] += 1
            await asyncio.sleep(0.1)



    # Displays a live dashboard
    async def _dashboard_loop(self):
        """
        Dashboard background worker.
        By default it will NOT spam the console. The web dashboard (dashboard_server)
        should poll /metrics for live updates. If you want periodic console output,
        set config["console_dashboard"]=True and configure dashboard_update_interval.
        """
        interval = max(1.0, float(self.config.get("dashboard_update_interval", 5.0)))
        console_enabled = bool(self.config.get("console_dashboard", False))

        while self.is_running and not self.shutdown_event.is_set():
            try:
                node_statuses = self.scheduler.get_node_status()
                # update system metrics used by the web dashboard
                self.system_metrics["neural_load"] = self.scheduler.get_system_load()
                # optionally print to console (disabled by default)
                if console_enabled:
                    now = datetime.now().strftime("%H:%M:%S")
                    print(f"[Dashboard {now}] Neural Load: {self.system_metrics['neural_load']:.2f}, "
                          f"Memory Usage: {self.system_metrics.get('memory_usage', 0.0):.2f}, "
                          f"Processed Inputs: {self.system_metrics.get('processed_inputs', 0)}, "
                          f"Learning Cycles: {self.system_metrics.get('learning_cycles', 0)}")
                # update system monitor state (so dashboard_server can query it)
                if self.self_monitor:
                    self.self_monitor.update_system_state("neuromorphic_ai_core", self.system_metrics)
            except Exception as e:
                logger.debug(f"Dashboard loop error (non-fatal): {e}")
            await asyncio.sleep(interval)

       
    # Continuous learning loopself.system_metrics = {self.system_metrics = {
    
async def _learning_loop(self):
    """Process learning queue and update memory/knowledge graph in batches."""
    logger.info("Starting learning loop...")
    while self.is_running and not self.shutdown_event.is_set():
        try:
            # batch processing
            batch_size = self.config.get("learning_batch_size", 10)
            batch = []
            for _ in range(min(batch_size, self.learning_queue.qsize())):
                if not self.learning_queue.empty():
                    batch.append(await self.learning_queue.get())

            if batch:
                logger.info(f"Learning loop received batch of {len(batch)} items")
                # attempt to let learning_controller handle them if such API exists
                if getattr(self, "learning_controller", None) and hasattr(self.learning_controller, "learn_batch"):
                    try:
                        # If learn_batch is async
                        if asyncio.iscoroutinefunction(self.learning_controller.learn_batch):
                            learning_results = await self.learning_controller.learn_batch(contents=batch, priorities=[LearningPriority.NORMAL]*len(batch))
                        else:
                            learning_results = await asyncio.to_thread(self.learning_controller.learn_batch, batch, [LearningPriority.NORMAL]*len(batch))
                    except Exception as e:
                        logger.debug(f"learning_controller.learn_batch failed: {e}")
                        learning_results = []
                else:
                    # fallback: call symbolic learner + add to memory + KG
                    learning_results = []
                    for item in batch:
                        text = str(item)
                        # Store in LONG-TERM memory (was False before, now True)
                        await self.safestore(key=None, data=text, longterm=True, tags=["learning", "from_user"])
                        
                        try:
                            # ✅ USE SYMBOLIC LEARNER FOR NLP PARSING
                            if self.symboliclearner and hasattr(self.symboliclearner, 'parse_to_symbolic'):
                                logger.info(f"🧠 Learning from: {text[:60]}...")
                                
                                # Parse with NLP
                                parsed_structures = self.symboliclearner.parse_to_symbolic(text)
                                
                                if self.knowledgegraph:
                                    # Add entities as concepts
                                    for struct in parsed_structures:
                                        entities = struct.get('entities', [])
                                        for ent in entities:
                                            ent_text = ent.get('text', '')
                                            if ent_text:
                                                try:
                                                    self.knowledgegraph.add_concept(ent_text, source="user")
                                                    logger.debug(f"  ✓ Added concept: {ent_text}")
                                                except Exception as e:
                                                    logger.debug(f"  ✗ Failed to add concept {ent_text}: {e}")
                                        
                                        # Add relations
                                        relations = struct.get('relations', [])
                                        for rel in relations:
                                            subj = rel.get('subject', '')
                                            pred = rel.get('predicate', 'related_to')
                                            obj = rel.get('object', '')
                                            
                                            if subj and obj:
                                                try:
                                                    # Add subject and object as concepts first
                                                    self.knowledgegraph.add_concept(subj, source="user")
                                                    self.knowledgegraph.add_concept(obj, source="user")
                                                    # Then add the relation
                                                    self.knowledgegraph.add_relation(subj, pred, obj, confidence=0.85)
                                                    logger.debug(f"  ✓ Added relation: {subj} --[{pred}]--> {obj}")
                                                except Exception as e:
                                                    logger.debug(f"  ✗ Failed to add relation: {e}")
                                    
                                    # Log success
                                    logger.info(f"✅ Learned! KG now has {len(self.knowledgegraph.concepts)} concepts")
                            
                            # FALLBACK: Simple "X is Y" parsing (if no symbolic learner)
                            elif self.knowledgegraph and hasattr(self.knowledgegraph, 'add_concept'):
                                parts = text.split()
                                if len(parts) >= 3 and parts[1].lower() == "is":
                                    subj = parts[0]
                                    pred = "is_a"
                                    obj = " ".join(parts[2:])
                                    try:
                                        self.knowledgegraph.add_concept(subj, source="user")
                                        self.knowledgegraph.add_concept(obj, source="user")
                                        self.knowledgegraph.add_relation(subj, pred, obj, confidence=0.8)
                                        logger.info(f"✅ Simple learning: {subj} is {obj}")
                                    except Exception as e:
                                        logger.debug(f"Simple KG update failed: {e}")
                        
                        except Exception as e:
                            logger.error(f"❌ Learning failed for '{text[:50]}': {e}")
                        
                        learningresults.append({"success": True, "content": text})

                # Integrate extra knowledge if we have results supporting it
                try:
                    await self._integrate_knowledge(learning_results)
                except Exception as e:
                    logger.debug(f"_integrate_knowledge error: {e}")

                # metrics
                self.system_metrics["learning_cycles"] += 1
                self.system_metrics["processed_inputs"] += len(batch)

            # safe memory usage update (defensive)
            try:
                if self.memory_manager and hasattr(self.memory_manager, "get_statistics"):
                    mm = self.memory_manager.get_statistics()
                    total = mm.get("total_items", 0)
                    max_items = self.config.get("max_memory_items", 100000)
                    self.system_metrics["memory_usage"] = min(1.0, total / max_items) if max_items > 0 else 0.0
                else:
                    self.system_metrics["memory_usage"] = 0.0
            except Exception:
                self.system_metrics["memory_usage"] = 0.0

            # scheduler load
            self.system_metrics["neural_load"] = self.scheduler.get_system_load()

            # small sleep to avoid busy wait
            await asyncio.sleep(0.01)

        except asyncio.CancelledError:
            logger.info("Learning loop cancelled")
            break
        except Exception as e:
            logger.exception(f"Learning loop error: {e}")
            self.system_metrics["errors"] += 1
            await asyncio.sleep(0.2)



    async def _safe_store(self, key: Optional[str], data: Any, *, long_term=False, priority=PriorityLevel.NORMAL, tags: Optional[List[str]] = None):
        """
        Safely store an item in the memory manager using the available API.
        This function attempts a few common method names/signatures and is defensive.
        """
        mm = getattr(self, "memory_manager", None)
        if mm is None:
            logger.debug("No memory_manager available to store data")
            return False

        # Prepare parameters
        tags = tags or []
        try:
            # Preferred async store_long_term / store_working
            if long_term and hasattr(mm, "store_long_term"):
                maybe = mm.store_long_term(key=key or f"item_{int(time.time()*1000)}", data=data, priority=priority, tags=tags)
                if asyncio.iscoroutine(maybe):
                    await maybe
                return True

            if not long_term and hasattr(mm, "store_working"):
                maybe = mm.store_working(key=key or f"item_{int(time.time()*1000)}", data=data, priority=priority, tags=tags)
                if asyncio.iscoroutine(maybe):
                    await maybe
                return True

            # Fallback: generic store(key, data) or store(data)
            if hasattr(mm, "store"):
                # Try multiple signatures defensively
                store_fn = getattr(mm, "store")
                try:
                    maybe = store_fn(key=key or f"item_{int(time.time()*1000)}", data=data)
                    if asyncio.iscoroutine(maybe):
                        await maybe
                    return True
                except TypeError:
                    try:
                        maybe = store_fn(data)
                        if asyncio.iscoroutine(maybe):
                            await maybe
                        return True
                    except Exception:
                        pass

            # Final fallback: attempt attribute 'memory' append (older APIs)
            if hasattr(mm, "memory") and isinstance(getattr(mm, "memory"), list):
                mm.memory.append({"key": key, "data": data, "priority": priority, "tags": tags})
                return True

        except Exception as e:
            logger.error(f"Failed to store memory (safe_store): {e}")

        logger.debug("No supported memory store method found on MemoryManager")
        return False

    
    # Continuous reasoning loop
    async def _reasoning_loop(self):
        while self.is_running and not self.shutdown_event.is_set():
            await self.perform_reasoning_cycle()
            await asyncio.sleep(0.1)

    async def answer_question(self, question: str) -> str:
        if self.reasoning_engine:
            result = await asyncio.to_thread(
                self.reasoning_engine.query, question
            )
            return result.answer if hasattr(result, 'answer') else str(result)
        
        # Fallback to KG search
        if self.knowledge_graph:
            concepts = self.knowledge_graph.search_concepts(question)
            if concepts:
                return f"Found: {concepts[0].name} - {concepts[0].properties}"
    
        return "I don't know yet. Teach me!"


    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            # Set default values
            defaults = {
                "max_concurrent_tasks": 100,
                "learning_batch_size": 10,
                "reasoning_timeout": 30.0,
                "memory_cleanup_interval": 300,
                "evolution_check_interval": 3600,
                "dashboard_update_interval": 1.0,
                "security_level": "high",
                "enable_code_evolution": True,
                "require_human_approval": True,
                "approval_timeout": 300,
                "neuromorphic_nodes": [],
                "knowledge_graph_persistence": "knowledge_graph.pkl",
                "memory_persistence": "memory_manager.pkl",
                "learning_persistence": "learning_controller.pkl"
            }
            
            # Merge defaults with loaded config
            for key, value in defaults.items():
                if key not in config:
                    config[key] = value
            
            return config
        except Exception as e:
            logger.warning(f"Failed to load config from {config_path}: {e}")
            return {
                "max_concurrent_tasks": 100,
                "learning_batch_size": 10,
                "reasoning_timeout": 30.0,
                "memory_cleanup_interval": 300,
                "evolution_check_interval": 3600,
                "dashboard_update_interval": 1.0,
                "security_level": "high",
                "enable_code_evolution": True,
                "require_human_approval": True,
                "approval_timeout": 300,
                "neuromorphic_nodes": []
            }
    
    def initialize_system(self) -> bool:
        """
        Initialize all system components and establish connections.
        
        Returns:
            True if initialization successful, False otherwise
        """
        logger.info("Initializing Neuromorphic AI system...")
        
        try:
            # Initialize knowledge graph
            self.knowledge_graph = KnowledgeGraph(
                name="CoreKnowledgeGraph",
                enable_profiling=self.config.get("enable_profiling", False)
            )
            
            # Initialize reasoning engine
            self.reasoning_engine = ReasoningEngine(
                enable_profiling=self.config.get("enable_profiling", False),
                max_cache_size=self.config.get("reasoning_cache_size", 10000)
            )
            
            # Initialize memory manager
            self.memory_manager = MemoryManager(
                max_working_memory_size=self.config.get("max_working_memory", 10000),
                working_memory_decay_time=self.config.get("working_memory_decay", 300),
                enable_profiling=self.config.get("enable_profiling", False),
                persistence_file=self.config.get("memory_persistence")
            )
            
            # Initialize symbolic learner
            self.symbolic_learner = SymbolicLearner(
                model_name=self.config.get("spacy_model", "en_core_web_sm"),
                enable_profiling=self.config.get("enable_profiling", False)
            )
            
            # Initialize learning controller
            self.learning_controller = LearningController(
                memory_manager=self.memory_manager,
                symbolic_learner=self.symbolic_learner,
                max_learning_queue_size=self.config.get("learning_queue_size", 1000),
                enable_profiling=self.config.get("enable_profiling", False),
                catastrophic_forgetting_threshold=self.config.get("forgetting_threshold", 0.8)
            )
            
            # Initialize I/O interface
            self.io_interface = IOInterface(
                max_queue_size=self.config.get("io_queue_size", 10000),
                enable_profiling=self.config.get("enable_profiling", False),
                config=self.config.get("io_config", {})
            )
            
            # Initialize self monitor
            self.self_monitor = SelfMonitor(
                max_log_entries=self.config.get("max_log_entries", 10000),
                max_alerts=self.config.get("max_alerts", 1000),
                enable_profiling=self.config.get("enable_profiling", False),
                log_file=self.config.get("monitor_log_file", "system_monitor.log")
            )
            
            # Initialize code evolution handler
            self.code_evolution = CodeEvolutionHandler(
                core_code_path=self.config.get("core_code_path", __file__),
                backup_dir=self.config.get("backup_dir", "backups"),
                max_audit_log_size=self.config.get("max_audit_log", 1000),
                enable_profiling=self.config.get("enable_profiling", False)
            )
            
            # Set up neuromorphic nodes
            for node_config in self.config.get("neuromorphic_nodes", []):
                self.scheduler.register_node(
                    node_config["id"],
                    node_config.get("capabilities", [])
                )
            
            # Set up callback handlers
            self._setup_callbacks()
            
            # Verify all components are initialized
            components = [
                ("Knowledge Graph", self.knowledge_graph),
                ("Reasoning Engine", self.reasoning_engine),
                ("Memory Manager", self.memory_manager),
                ("Symbolic Learner", self.symbolic_learner),
                ("Learning Controller", self.learning_controller),
                ("I/O Interface", self.io_interface),
                ("Self Monitor", self.self_monitor),
                ("Code Evolution", self.code_evolution)
            ]
            
            for name, component in components:
                if component is None:
                    raise RuntimeError(f"Failed to initialize {name}")
            
            # Load persisted state if available
            self._load_persisted_state()
            
            self.mode = SystemMode.LEARNING
            logger.info("All system components initialized successfully")
            
            # Start learning and reasoning loops
            self.learning_task = asyncio.create_task(self._learning_loop())
            self.reasoning_task = asyncio.create_task(self._reasoning_loop())
            
            return True
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            if getattr(self, "self_monitor", None):
                self.self_monitor.log_change(
                    f"Unexpected system error: {e}",
                    LogLevel.CRITICAL,
                    "system_manager"
                )
            else:
                logger.error(f"(self_monitor unavailable) Critical error: {e}")

            return False
        if hasattr(self.memory_manager, "load_memory"):
            self.memory_manager.load_memory()
        else:
            logger.warning("MemoryManager has no load_memory method, skipping load.")

    def _setup_callbacks(self) -> None:
        """Set up callback handlers for system components."""
        if self.io_interface:
            self.io_interface.add_input_handler(self._handle_input)
            self.io_interface.add_output_handler(self._handle_output)
        
        if self.self_monitor:
            self.self_monitor.add_alert_handler(self._handle_alert)
    
    def _load_persisted_state(self):
        """Load previously persisted system state."""
        try:
            # Load knowledge graph state
            kg_file = self.config.get("knowledge_graph_persistence")
            if kg_file and os.path.exists(kg_file):
                with open(kg_file, 'r') as f:
                    kg_data = json.load(f)
                    self.knowledge_graph = KnowledgeGraph.from_dict(kg_data)
            else:
                self.Knowledge_graph = Knowledgegraph(name="coreKnowledgegraph")
                logger.info("Loaded knowledge graph state")
            
            # Load memory manager state
            memory_file = self.config.get("memory_persistence")
            if memory_file and os.path.exists(memory_file):
                self.memory_manager.load_persistence()
                logger.info("Loaded memory manager state")
            
            # Load learning controller state
            learning_file = self.config.get("learning_persistence")
            if learning_file and os.path.exists(learning_file):
                # This would require implementing persistence in LearningController
                pass
                
        except Exception as e:
            logger.warning(f"Failed to load persisted state: {e}")
    
    async def _handle_input(self, input_data: InputData) -> None:
        """
        Handle incoming input data.
        
        Args:
            input_data: Input data to process
        """
        try:
            logger.debug(f"Received input: {str(input_data.data)[:100]}...")
            
            # Create neural task for input processing
            task_id = self._generate_task_id("input")
            task = NeuralTask(
                task_id=task_id,
                task_type="input_processing",
                priority=5,
                data=input_data
            )
            
            if self.scheduler.submit_task(task):
                self.neural_tasks[task_id] = task
                await self.input_queue.put(input_data)
                self.system_metrics["processed_inputs"] += 1
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Input received and queued: {type(input_data.data).__name__}",
                    LogLevel.INFO,
                    "io_interface"
                )
        except Exception as e:
            logger.error(f"Error handling input: {e}")
            self.system_metrics["errors"] += 1
        if self.self_monitor:
            self.self_monitor.log_change(
                f"Input handling error: {e}",
                LogLevel.ERROR,
                "io_interface"
            )
            # in the loop after you captured user_input

    async def _handle_output(self, output_data: OutputData) -> None:
        """
        Handle outgoing output data.
        
        Args:
            output_data: Output data to process
        """
        try:
            logger.debug(f"Sending output: {str(output_data.data)[:100]}...")
            
            # Create neural task for output processing
            task_id = self._generate_task_id("output")
            task = NeuralTask(
                task_id=task_id,
                task_type="output_processing",
                priority=3,
                data=output_data
            )
            
            if self.scheduler.submit_task(task):
                self.neural_tasks[task_id] = task
                await self.output_queue.put(output_data)
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Output generated: {type(output_data.data).__name__}",
                    LogLevel.INFO,
                    "io_interface"
                )
        except Exception as e:
            logger.error(f"Error handling output: {e}")
            self.system_metrics["errors"] += 1
        if self.self_monitor:
            self.self_monitor.log_change(
                f"Output handling error: {e}",
                LogLevel.ERROR,
                "io_interface"
            )
    
    async def _handle_alert(self, alert) -> None:
        """
        Handle system alerts.
        
        Args:
            alert: Alert to process
        """
        try:
            logger.warning(f"System alert: {alert.message}")
            
            # Create neural task for alert handling
            task_id = self._generate_task_id("alert")
            task = NeuralTask(
                task_id=task_id,
                task_type="alert_handling",
                priority=8 if alert.level in [LogLevel.CRITICAL, LogLevel.ERROR] else 6,
                data=alert
            )
            
            if self.scheduler.submit_task(task):
                self.neural_tasks[task_id] = task
                
                # Take appropriate action based on alert severity
                if alert.level == LogLevel.CRITICAL:
                    await self._handle_critical_alert(alert)
                elif alert.level == LogLevel.ERROR:
                    await self._handle_error_alert(alert)
                    
        except Exception as e:
            logger.error(f"Error handling alert: {e}")
    
    async def _handle_critical_alert(self, alert) -> None:
        """Handle critical system alerts."""
        logger.critical(f"CRITICAL ALERT: {alert.message}")
        
        # Update system state
        self.self_monitor.update_system_state(
            "system_manager",
            {"status": "critical", "alert": alert.message}
        )
        
        # Log the critical event
    if self.self_monitor:
        self.self_monitor.log_change(
            f"CRITICAL SYSTEM ALERT: {alert.message}",
            LogLevel.CRITICAL,
            alert.component
        )
        
        # Consider system shutdown if critical
        if self.config.get("shutdown_on_critical", False):
            logger.critical("Initiating emergency shutdown due to critical alert")
            await self.shutdown()
    
    async def _handle_error_alert(self, alert) -> None:
        """Handle error-level alerts."""
        logger.error(f"SYSTEM ERROR: {alert.message}")
        
        # Update system state
        self.self_monitor.update_system_state(
            "system_manager",
            {"status": "error", "alert": alert.message}
        )
        
        # Log the error
    if self.self_monitor:
        self.self_monitor.log_change(
            f"SYSTEM ERROR: {alert.message}",
            LogLevel.ERROR,
            alert.component
        )
    
    def _generate_task_id(self, prefix: str = "task") -> str:
        """Generate unique task ID."""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
        return f"{prefix}_{timestamp}_{hashlib.md5(os.urandom(16)).hexdigest()[:8]}"
    
    async def input_handler(self) -> None:
        """Process incoming data streams asynchronously."""
        logger.info("Starting input handler...")
        
        while not self.shutdown_event.is_set():
            try:
                # Process input queue
                while not self.input_queue.empty():
                    input_data = await self.input_queue.get()
                    
                    # Perform security check
                    is_safe = await self._security_check(input_data)
                    
                    if is_safe:
                        # Add to appropriate processing queues
                        if isinstance(input_data, SensorData):
                            await self.learning_queue.put(input_data)
                        else:
                            # Text and other inputs go to reasoning first
                            await self.reasoning_queue.put(input_data)
                        
                        self.self_monitor.update_system_state(
                            "data_processor",
                            {"status": "approved", "queue_size": self.input_queue.qsize()}
                        )
                    else:
                        # Log security violation
                        self.self_monitor.log_change(
                            f"Security violation detected in input: {type(input_data.data).__name__}",
                            LogLevel.WARNING,
                            "security_layer"
                        )
                        self.system_metrics["errors"] += 1
                
                # Small delay to prevent busy waiting
                await asyncio.sleep(0.001)
                
            except asyncio.CancelledError:
                logger.info("Input handler cancelled")
                break
            except Exception as e:
                logger.error(f"Error in input handler: {e}")
                self.system_metrics["errors"] += 1
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Input handler error: {e}",
                    LogLevel.ERROR,
                    "system_manager"
                )
                await asyncio.sleep(0.1)  # Back off on errors
    
    async def _security_check(self, data: Any) -> bool:
        """
        Perform security validation on data.
        
        Args:
            data: Data to check
            
        Returns:
            True if data is safe, False otherwise
        """
        try:
            # In a real implementation, this would integrate with a security layer
            # For now, we'll implement basic safety checks
            
            # Check data type and size
            if isinstance(data, str) and len(data) > 1000000:  # 1MB limit
                logger.warning("Input data exceeds size limit")
                return False
            
            # Check for dangerous patterns (simplified)
            dangerous_patterns = ["exec(", "eval(", "import os", "import sys"]
            data_str = str(data).lower()
            for pattern in dangerous_patterns:
                if pattern in data_str:
                    logger.warning(f"Dangerous pattern detected: {pattern}")
                    return False
            
            self.system_metrics["security_checks"] += 1
            return True
            
        except Exception as e:
            logger.error(f"Security check failed: {e}")
            self.system_metrics["errors"] += 1
            return False
    
async def learning_cycle(self) -> None:
    """Perform active learning from cleared data."""
    logger.info("Starting learning cycle...")

    while not self.shutdown_event.is_set():
        try:
            # Process learning queue in batches
            batch_size = self.config.get("learning_batch_size", 10)
            batch = []

            for _ in range(min(batch_size, self.learning_queue.qsize())):
                if not self.learning_queue.empty():
                    batch.append(await self.learning_queue.get())

            if batch:
                # Create neural task for learning batch
                task_id = self._generate_task_id("learning")
                task = NeuralTask(
                    task_id=task_id,
                    task_type="batch_learning",
                    priority=7,
                    data=batch
                )

                start_time = time.time()

                if self.scheduler.submit_task(task):
                    self.neural_tasks[task_id] = task

                    # Process learning batch
                    results = await self._process_learning_batch(batch)

                    # Complete task
                    self.scheduler.complete_task(task_id, results)

                    # Update metrics
                    processing_time = time.time() - start_time
                    self.performance_metrics["task_completion_times"].append(processing_time)
                    self.system_metrics["learning_cycles"] += 1

                    # Log successful learning
                if self.self_monitor:
                    self.self_monitor.log_change(
                        f"Completed learning batch of {len(batch)} items",
                        LogLevel.INFO,
                        "learning_controller"
                    )

            # Adaptive learning rate adjustment
            await self._adjust_learning_rate()

            # Small delay between cycles to avoid CPU overload
            await asyncio.sleep(0.01)

        except asyncio.CancelledError:
            logger.info("Learning cycle cancelled")
            break
        except Exception as e:
            logger.error(f"Error in learning cycle: {e}")
            self.system_metrics["errors"] += 1
        if self.self_monitor:
            self.self_monitor.log_change(
                f"Learning cycle error: {e}",
                LogLevel.ERROR,
                "learning_controller"
            )
            await asyncio.sleep(0.5)  # Back off on errors

    
    async def _process_learning_batch(self, batch: List[Any]) -> List[LearningResult]:
        """
        Process a batch of learning items.
    
        Args:
            batch: List of items to learn from
    
        Returns:
            List of learning results
        """
        results: List[LearningResult] = []
    
        try:
            # Convert batch items to learning content
            contents: List[str] = []
            for item in batch:
                if isinstance(item, InputData):
                    contents.append(str(item.data))
                elif isinstance(item, SensorData):
                    contents.append(json.dumps(item.data))
                else:
                    contents.append(str(item))
    
            # Check for human approval if required
            if self.config.get("require_human_approval", True):
                approval_needed = await self._check_approval_needed(contents)
                if approval_needed:
                    approval_id = await self._request_human_approval(contents)
                    if not await self._wait_for_approval(approval_id):
                        logger.info("Learning batch rejected by human operator")
                        # build and return a list of failed LearningResult objects
                        try:
                            lr = LearningResult(
                                success=False,
                                content="Batch rejected by human approval",
                                timestamp=datetime.now()
                            )
                            return [lr] * len(contents)
                        except Exception:
                            # defensive fallback
                            class _LR:
                                def __init__(self, success, content):
                                    self.success = success
                                    self.content = content
                                    self.parsed_structures = []
                            return [_LR(False, "Batch rejected by human approval")] * len(contents)

            # Try using the LearningController if present
            learning_results: List[Any] = []
            if self.learning_controller and hasattr(self.learning_controller, "learn_batch"):
                try:
                    maybe = self.learning_controller.learn_batch(
                        contents=contents,
                        priorities=[LearningPriority.NORMAL] * len(contents)
                    )
                    if asyncio.iscoroutine(maybe):
                        learning_results = await maybe
                    else:
                        learning_results = maybe
                except Exception as e:
                    logger.warning(f"learning_controller.learn_batch failed, falling back: {e}")
                    learning_results = []

            # Fallback simple learner: parse sentences via symbolic_learner and create LearningResult-like objects
            if not learning_results:
                for c in contents:
                    parsed_structs = []
                    try:
                        if self.symbolic_learner and hasattr(self.symbolic_learner, "parse"):
                            parsed = self.symbolic_learner.parse(c)
                            parsed_structs = getattr(parsed, "structures", None) or getattr(parsed, "parsed_structures", None) or []
                    except Exception as e:
                        logger.debug(f"Symbolic parse failed for content: {c} -- {e}")
    
                    # Heuristic: pattern "X is a Y" or "X is Y"
                    if not parsed_structs:
                        try:
                            parts = c.replace("?", "").replace(".", "").split()
                            if "is" in parts:
                                idx = parts.index("is")
                                subj = parts[idx - 1] if idx - 1 >= 0 else parts[0]
                                obj = parts[idx + 1] if idx + 1 < len(parts) else None
                                if obj:
                                    class SimpleStruct:
                                        def __init__(self, s, p, o):
                                            self.subject = s
                                            self.predicate = p
                                            self.object = o
                                    parsed_structs = [SimpleStruct(subj, "is_a", obj)]
                        except Exception:
                            parsed_structs = []
    
                    # Build a LearningResult-like object (defensive)
                    try:
                        lr = LearningResult(
                            success=True,
                            content=c,
                            parsed_structures=parsed_structs,
                            timestamp=datetime.now()
                        )
                    except Exception:
                        # fallback lightweight object if LearningResult signature differs
                        class _LR:
                            def __init__(self, success, content, parsed_structures):
                                self.success = success
                                self.content = content
                                self.parsed_structures = parsed_structures
                        lr = _LR(True, c, parsed_structs)
    
                    learning_results.append(lr)
    
            # Ensure learning_results is a list of objects with .success and .parsed_structures
            if not isinstance(learning_results, list):
                learning_results = list(learning_results)
    
            # Add to results (so we return what actually happened)
            results.extend(learning_results)
    
            # Integrate learned knowledge into knowledge graph (defensive)
            try:
                await self._integrate_knowledge(learning_results)
            except Exception as e:
                logger.error(f"Integration error: {e}")
    
        except Exception as e:
            logger.error(f"Error processing learning batch: {e}")
            self.system_metrics["errors"] += 1
            # Defensive construction of error LearningResult list
            try:
                lr = LearningResult(
                    success=False,
                    content=f"Batch processing error: {e}",
                    timestamp=datetime.now()
                )
                results = [lr] * max(1, len(batch))
            except Exception:
                class _LR2:
                    def __init__(self, success, content):
                        self.success = success
                        self.content = content
                        self.parsed_structures = []
                results = [_LR2(False, f"Batch processing error: {e}")] * max(1, len(batch))

        return results

    
    async def _check_approval_needed(self, contents: List[str]) -> bool:
        """
        Check if human approval is needed for learning content.
        
        Args:
            contents: List of content to check
            
        Returns:
            True if approval needed, False otherwise
        """
        # Simple heuristic: approval needed for new concepts or high-impact learning
        for content in contents:
            # Check if content introduces new concepts
            concepts = self._extract_concepts(content)
            new_concepts = [c for c in concepts if c not in self.knowledge_graph._concept_index]
            
            if new_concepts or len(content) > 1000:  # Long content needs approval
                return True
        
        return False
    
    def _extract_concepts(self, content: str) -> List[str]:
        """Extract key concepts from content."""
        # Simplified concept extraction
        words = content.lower().replace(',', ' ').replace('.', ' ').split()
        # Filter common words and return significant terms
        common_words = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 
                       'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 
                       'could', 'should', 'may', 'might', 'must', 'can', 'this', 
                       'that', 'these', 'those', 'and', 'or', 'but', 'in', 'on', 
                       'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 
                       'into', 'through', 'during', 'before', 'after', 'above', 
                       'below', 'between', 'among', 'amongst', 'against', 'beyond', 
                       'despite', 'except', 'fornear', 'past', 'since', 'throughout', 
                       'toward', 'under', 'underneath', 'until', 'unto', 'upon', 
                       'versus', 'via', 'within', 'without'}
        return [word for word in words if word not in common_words and len(word) > 2]
    
    async def _request_human_approval(self, contents: List[str]) -> str:
        """
        Request human approval for learning content.
        
        Args:
            contents: Content requiring approval
            
        Returns:
            Approval ID
        """
        approval_id = self._generate_task_id("approval")
        
        with self.approval_lock:
            self.pending_approvals[approval_id] = {
                "contents": contents,
                "timestamp": datetime.now(),
                "status": "pending",
                "attempts": 0
            }
        
        # Send approval request through I/O interface
        if self.io_interface:
            summary = f"Learning request with {len(contents)} items. "
            summary += f"First item: {contents[0][:100]}..." if contents else "No content"
            
            await self.io_interface.send_text_async(
                f"APPROVAL REQUEST #{approval_id[:16]}: {summary}",
                destination="human_operator"
            )
        
    if self.self_monitor:
        self.self_monitor.log_change(
            f"Human approval requested: {approval_id[:16]}",
            LogLevel.INFO,
            "learning_controller"
        )
        
        return approval_id
    
    async def _wait_for_approval(self, approval_id: str) -> bool:
        """
        Wait for human approval.
        
        Args:
            approval_id: ID of approval request
            
        Returns:
            True if approved, False otherwise
        """
        timeout = self.config.get("approval_timeout", 300)  # 5 minutes default
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            with self.approval_lock:
                if approval_id in self.pending_approvals:
                    status = self.pending_approvals[approval_id]["status"]
                    if status == "approved":
                        del self.pending_approvals[approval_id]
                        return True
                    elif status == "rejected":
                        del self.pending_approvals[approval_id]
                        return False
            
            await asyncio.sleep(1)
        
        # Timeout - remove pending approval
        with self.approval_lock:
            if approval_id in self.pending_approvals:
                approval_data = self.pending_approvals[approval_id]
                approval_data["attempts"] += 1
                
                # Retry if attempts are limited
                max_attempts = self.config.get("approval_max_attempts", 3)
                if approval_data["attempts"] < max_attempts:
                    # Resend approval request
                    if self.io_interface:
                        await self.io_interface.send_text_async(
                            f"APPROVAL REQUEST #{approval_id[:16]} (RETRY {approval_data['attempts']}): Still pending",
                            destination="human_operator"
                        )
                    # Continue waiting
                    await asyncio.sleep(10)
                    return await self._wait_for_approval(approval_id)
                else:
                    # Final timeout
                    del self.pending_approvals[approval_id]
        
        return False
    
    async def handle_approval_response(self, approval_id: str, approved: bool) -> None:
        """
        Handle human approval response.
        
        Args:
            approval_id: ID of approval request
            approved: Whether content was approved
        """
        with self.approval_lock:
            if approval_id in self.pending_approvals:
                self.pending_approvals[approval_id]["status"] = "approved" if approved else "rejected"
                logger.info(f"Approval {approval_id[:16]} {'granted' if approved else 'denied'}")
                
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Approval {approval_id[:16]} {'granted' if approved else 'denied'}",
                    LogLevel.INFO,
                    "learning_controller"
                )
    
    async def _adjust_learning_rate(self) -> None:
        """Adjust learning rate based on system performance."""
        try:
            # Get current system load
            current_load = self.system_metrics["neural_load"]
            
            # Adjust based on load and performance
            if current_load > 0.8:
                # Reduce learning rate under high load
                self.learning_controller.adjust_learning_rate(0.95)
            elif current_load < 0.3:
                # Increase learning rate under low load
                self.learning_controller.adjust_learning_rate(1.05)
            
            # Update system metrics
            self.system_metrics["learning_rate"] = self.learning_controller.get_current_learning_rate()
            
        except Exception as e:
            logger.error(f"Error adjusting learning rate: {e}")
    
    async def _integrate_knowledge(self, learning_results: List[LearningResult]) -> None:
        """
        Integrate learned knowledge into the knowledge graph.
        
        Args:
            learning_results: Results from learning process
        """
        try:
            for result in learning_results:
                if result.success and result.parsed_structures:
                    for structure in result.parsed_structures:
                        # Add concepts to knowledge graph
                        try:
                            self.knowledge_graph.add_concept(
                                structure.subject,
                                {"type": "learned_concept", "source": "learning_cycle"}
                            )
                        except Exception:
                            # Concept might already exist
                            pass
                        
                        try:
                            self.knowledge_graph.add_concept(
                                structure.object,
                                {"type": "learned_concept", "source": "learning_cycle"}
                            )
                        except Exception:
                            # Concept might already exist
                            pass
                        
                        # Add relationships
                        try:
                            self.knowledge_graph.add_relation(
                                structure.subject,
                                structure.predicate,
                                structure.object,
                                {"confidence": 0.8, "source": "learning_cycle"}
                            )
                        except Exception as e:
                            logger.debug(f"Failed to add relation: {e}")
                
                # Store successful learning in memory
                if result.success:
                    await self.memory_manager.store_long_term(
                        key=f"learning_result_{hash(result.content) % 1000000}",
                        data=result.to_dict(),
                        priority=PriorityLevel.NORMAL,
                        tags=["learning", "knowledge_acquisition"]
                    )
                if hasattr(self.memory_manager, "store_long_term"):
                    await self._safe_store(key=f"learning_result_{hash(result.content)%1000000}", data=result.to_dict(), long_term=True, tags=["learning","knowledge_acquisition"])
                else:
                    # fallback to safe_store without long_term flag
                    await self._safe_store(key=f"learning_result_{hash(result.content)%1000000}", data=result.to_dict(), long_term=False, tags=["learning","knowledge_acquisition"])

            # Update knowledge growth metric
            self.system_metrics["knowledge_growth"] = len(self.knowledge_graph._concept_index)
            
        except Exception as e:
            logger.error(f"Error integrating knowledge: {e}")
            self.system_metrics["errors"] += 1
    
    async def perform_reasoning_cycle(self) -> None:
        """Single reasoning step used by _reasoning_loop()."""
        try:
            # If you have a reasoning engine with an async step, call it:
            if self.reasoning_engine and hasattr(self.reasoning_engine, "process_next"):
                # some engines might not be async; handle both
                proc = getattr(self.reasoning_engine, "process_next")
                if asyncio.iscoroutinefunction(proc):
                    await proc()
                else:
                    await asyncio.get_event_loop().run_in_executor(None, proc)

            # Update metrics (use safe calls)
            self.system_metrics["reasoning_cycles"] += 1
            if self.memory_manager:
                # try to use memory statistics if available
                mm_stats = getattr(self.memory_manager, "get_statistics", None)
                if callable(mm_stats):
                    stats = mm_stats()
                    self.system_metrics["memory_usage"] = stats.get("total_items", 0) / max(1, self.config.get("max_memory_items", 100000))
            # scheduler load
            self.system_metrics["neural_load"] = self.scheduler.get_system_load()
        except Exception as e:
            logger.error(f"Reasoning cycle error: {e}")
            self.system_metrics["errors"] += 1


    async def reasoning_cycle(self) -> None:
        """Perform reasoning tasks asynchronously."""
        logger.info("Starting reasoning cycle...")
        
        while not self.shutdown_event.is_set():
            try:
                # Process reasoning queue
                reasoning_items = []
                batch_size = self.config.get("reasoning_batch_size", 5)
                
                for _ in range(min(batch_size, self.reasoning_queue.qsize())):
                    if not self.reasoning_queue.empty():
                        reasoning_items.append(await self.reasoning_queue.get())
                
                if reasoning_items:
                    # Create neural task for reasoning
                    task_id = self._generate_task_id("reasoning")
                    task = NeuralTask(
                        task_id=task_id,
                        task_type="batch_reasoning",
                        priority=6,
                        data=reasoning_items
                    )
                    
                    start_time = time.time()
                    
                    if self.scheduler.submit_task(task):
                        self.neural_tasks[task_id] = task
                        
                        # Process reasoning tasks
                        results = await self._process_reasoning_batch(reasoning_items)
                        
                        # Complete task
                        self.scheduler.complete_task(task_id, results)
                        
                        # Update metrics
                        processing_time = time.time() - start_time
                        self.performance_metrics["reasoning_latencies"].append(processing_time)
                        self.system_metrics["reasoning_cycles"] += 1
                        
                        # Log reasoning completion
                    if self.self_monitor:
                        self.self_monitor.log_change(
                            f"Completed reasoning batch of {len(reasoning_items)} items",
                            LogLevel.INFO,
                            "reasoning_engine"
                        )
                
                # Small delay between cycles
                await asyncio.sleep(0.02)
                
            except asyncio.CancelledError:
                logger.info("Reasoning cycle cancelled")
                break
            except Exception as e:
                logger.error(f"Error in reasoning cycle: {e}")
                self.system_metrics["errors"] += 1
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Reasoning cycle error: {e}",
                    LogLevel.ERROR,
                    "reasoning_engine"
                )
                await asyncio.sleep(0.5)  # Back off on errors
    
    async def _process_reasoning_batch(self, items: List[InputData]) -> List[QueryResult]:
        """
        Process a batch of reasoning tasks.
        
        Args:
            items: List of input data for reasoning
            
        Returns:
            List of reasoning results
        """
        results = []
        
        try:
            for item in items:
                # Convert input to query format
                query_text = str(item.data)
                
                # Perform reasoning
                start_time = time.time()
                result = await self.reasoning_engine.query(query_text)
                reasoning_time = time.time() - start_time
                
                results.append(result)
                
                # Store reasoning result in memory
                await self.memory_manager.store_working(
                    key=f"reasoning_result_{hash(query_text) % 1000000}",
                    data=result.to_dict(),
                    priority=PriorityLevel.HIGH,
                    tags=["reasoning", "inference"]
                )
                
                # If reasoning produced new knowledge, integrate it
                if result.answer and result.explanations:
                    # Extract new knowledge from explanations
                    for explanation in result.explanations:
                        if explanation.rule_id != "fact":  # Skip direct facts
                            # This could trigger learning of new rules or concepts
                            pass
                
                # Send result through output queue
                output_data = OutputData(
                    data=result.to_dict(),
                    destination=item.source or "default",
                    io_type=item.io_type,
                    timestamp=datetime.now(),
                    metadata={"reasoning_time": reasoning_time}
                )
                await self.output_queue.put(output_data)
            
        except Exception as e:
            logger.error(f"Error processing reasoning batch: {e}")
            self.system_metrics["errors"] += 1
            results = [QueryResult(
                query="Error processing batch",
                answer=False,
                explanations=[],
                confidence=0.0,
                from_cache=False
            )] * len(items)
        
        return results
    
    async def evolution_cycle(self) -> None:
        """Monitor and manage system evolution."""
        logger.info("Starting evolution cycle...")
        
        while not self.shutdown_event.is_set():
            try:
                # Check for evolution opportunities periodically
                if datetime.now() - self.last_evolution_check > timedelta(
                    seconds=self.config.get("evolution_check_interval", 3600)
                ):
                    await self._check_for_evolution_opportunities()
                    self.last_evolution_check = datetime.now()
                
                # Process any pending evolution tasks
                await self._process_evolution_tasks()
                
                # Small delay between checks
                await asyncio.sleep(10)
                
            except asyncio.CancelledError:
                logger.info("Evolution cycle cancelled")
                break
            except Exception as e:
                logger.error(f"Error in evolution cycle: {e}")
                self.system_metrics["errors"] += 1
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Evolution cycle error: {e}",
                    LogLevel.ERROR,
                    "code_evolution"
                )
                await asyncio.sleep(30)  # Back off on errors
    
    async def _check_for_evolution_opportunities(self) -> None:
        """Check for opportunities to evolve the system."""
        try:
            # Analyze system performance metrics
            performance_degraded = self._analyze_performance_degradation()
            knowledge_growth_stagnant = self._analyze_knowledge_growth()
            
            if performance_degraded or knowledge_growth_stagnant:
                # Propose evolution
                evolution_proposal = await self._propose_evolution()
                if evolution_proposal:
                    # Request human approval if required
                    if self.config.get("require_human_approval_for_evolution", True):
                        approval_id = await self._request_evolution_approval(evolution_proposal)
                        if await self._wait_for_approval(approval_id):
                            await self._apply_evolution(evolution_proposal)
                    else:
                        await self._apply_evolution(evolution_proposal)
            
        except Exception as e:
            logger.error(f"Error checking evolution opportunities: {e}")
    
    def _analyze_performance_degradation(self) -> bool:
        """Analyze if system performance is degrading."""
        try:
            # Check recent task completion times
            recent_times = self.performance_metrics["task_completion_times"][-100:]
            if len(recent_times) < 10:
                return False
            
            avg_time = sum(recent_times) / len(recent_times)
            baseline_time = sum(recent_times[:20]) / 20 if len(recent_times) > 20 else avg_time
            
            # Performance degradation if average time increased by 20%
            return avg_time > baseline_time * 1.2
        except Exception:
            return False
    
    def _analyze_knowledge_growth(self) -> bool:
        """Analyze if knowledge growth has stagnated."""
        try:
            # Check recent knowledge additions
            recent_growth = self.system_metrics["knowledge_growth"]
            # In a real implementation, this would compare against historical growth rates
            return False  # Simplified for now
        except Exception:
            return False
    
    async def _propose_evolution(self) -> Optional[CodeChange]:
        """Propose system evolution based on analysis."""
        try:
            # This would be a sophisticated analysis in a real system
            # For now, we'll propose a simple optimization
            
            optimization_code = '''
# Optimization: Cache frequently accessed knowledge graph queries
def optimized_kg_query(self, query):
    """Optimized knowledge graph query with caching."""
    cache_key = hashlib.md5(query.encode()).hexdigest()
    if cache_key in self._query_cache:
        return self._query_cache[cache_key]
    
    result = self._original_kg_query(query)
    self._query_cache[cache_key] = result
    return result
'''
            
            # Create code change proposal
            change = self.code_evolution.propose_change(
                optimization_code,
                change_type=ChangeType.ADD,
                target_name="optimized_kg_query"
            )
            
            return change
            
        except Exception as e:
            logger.error(f"Error proposing evolution: {e}")
            return None
    
    async def _request_evolution_approval(self, change: CodeChange) -> str:
        """Request human approval for proposed evolution."""
        approval_id = self._generate_task_id("evolution")
        
        with self.approval_lock:
            self.pending_approvals[approval_id] = {
                "contents": [change.code_content],
                "timestamp": datetime.now(),
                "status": "pending",
                "type": "evolution"
            }
        
        # Send approval request
        if self.io_interface:
            await self.io_interface.send_text_async(
                f"EVOLUTION APPROVAL REQUEST #{approval_id[:16]}: Proposed optimization",
                destination="system_administrator"
            )
        
    if self.self_monitor:
        self.self_monitor.log_change(
            f"Evolution approval requested: {approval_id[:16]}",
            LogLevel.INFO,
            "code_evolution"
        )
        
        return approval_id


    async def _apply_evolution(self, change: CodeChange) -> bool:
        """Apply approved evolution to the system."""
        try:
            # Apply the change
            new_version = self.code_evolution.apply_change(change)
            
            # Log the evolution
            self.evolution_history.append({
                "timestamp": datetime.now().isoformat(),
                "change_id": change.change_id,
                "version": new_version,
                "description": "Applied system optimization"
            })
            
            self.system_metrics["evolution_events"] += 1

            self.self_monitor.log_change(
                f"Applied evolution: {change.change_id[:16]}",
                LogLevel.INFO,
                "code_evolution"
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Error applying evolution: {e}")
            self.system_metrics["errors"] += 1
            return False
    
    async def _process_evolution_tasks(self) -> None:
        """Process pending evolution tasks."""
        # This would handle background evolution tasks
        pass
    
    async def update_dashboard(self) -> None:
        """Display all internal metrics live."""
        logger.info("Starting dashboard updates...")
        
        while not self.shutdown_event.is_set():
            try:
                # Update system metrics
                await self._update_system_metrics()
                
                # Update system state in monitor
                self.self_monitor.update_system_state(
                    "neuromorphic_ai_core",
                    self.system_metrics
                )
                
                # Update component statuses
                await self._update_component_statuses()
                
                # Log periodic status
                self.self_monitor.log_change(
                    f"System status: {self.mode.value}, Load: {self.system_metrics['neural_load']:.2f}",
                    LogLevel.DEBUG,
                    "system_manager"
                )
                
                # Wait for next update
                await asyncio.sleep(self.config.get("dashboard_update_interval", 1.0))
                
            except asyncio.CancelledError:
                logger.info("Dashboard updates cancelled")
                break
            except Exception as e:
                logger.error(f"Error updating dashboard: {e}")
                self.system_metrics["errors"] += 1
                await asyncio.sleep(5)  # Back off on errors
    
    async def _update_component_statuses(self) -> None:
        """Update individual component statuses (defensive: tolerate missing APIs)."""
        try:
            # Knowledge Graph status
            try:
                if self.knowledge_graph and hasattr(self.knowledge_graph, "get_statistics"):
                    kg_stats = self.knowledge_graph.get_statistics()
                    self.self_monitor.update_system_state(
                        "knowledge_graph",
                        {"concepts": kg_stats.get("concepts", 0), "relations": kg_stats.get("relations", 0)}
                    )
                else:
                    # safe fallback
                    self.self_monitor.update_system_state("knowledge_graph", {"concepts": 0, "relations": 0})
            except Exception as e:
                logger.debug(f"KG status update failed: {e}")
                self.self_monitor.update_system_state("knowledge_graph", {"error": str(e)})

            # Reasoning Engine status
            try:
                if self.reasoning_engine:
                    re_stats = {}
                    if hasattr(self.reasoning_engine, "get_rule_count"):
                        re_stats["rules"] = self.reasoning_engine.get_rule_count()
                    if hasattr(self.reasoning_engine, "get_fact_count"):
                        re_stats["facts"] = self.reasoning_engine.get_fact_count()
                    # safe check for caches
                    try:
                        re_stats["cache_size"] = len(getattr(self.reasoning_engine, "_inference_cache", []))
                    except Exception:
                        re_stats["cache_size"] = 0

                    self.self_monitor.update_system_state("reasoning_engine", re_stats)
                else:
                    self.self_monitor.update_system_state("reasoning_engine", {"rules": 0, "facts": 0, "cache_size": 0})
            except Exception as e:
                logger.debug(f"Reasoning status update failed: {e}")
                self.self_monitor.update_system_state("reasoning_engine", {"error": str(e)})

            # Memory Manager status
            try:
                if self.memory_manager and hasattr(self.memory_manager, "get_statistics"):
                    mm_stats = self.memory_manager.get_statistics()
                    # Keep only safe fields
                    safe_mm = {
                        "total_items": mm_stats.get("total_items", 0),
                        "working_items": mm_stats.get("working_items", 0) if isinstance(mm_stats.get("working_items", 0), (int, float)) else 0
                    }
                    self.self_monitor.update_system_state("memory_manager", safe_mm)
                else:
                    self.self_monitor.update_system_state("memory_manager", {"total_items": 0})
            except Exception as e:
                logger.debug(f"Memory manager status update failed: {e}")
                self.self_monitor.update_system_state("memory_manager", {"error": str(e)})

            # Learning Controller status (the one that failed)
            try:
                if self.learning_controller and hasattr(self.learning_controller, "get_statistics"):
                    try:
                        lc_stats = self.learning_controller.get_statistics()
                        # ensure lc_stats is a dict
                        if not isinstance(lc_stats, dict):
                            lc_stats = {"status": str(lc_stats)}
                    except Exception as inner_e:
                        logger.debug(f"learning_controller.get_statistics() raised: {inner_e}")
                        lc_stats = {"status": "unavailable", "error": str(inner_e)}
                    self.self_monitor.update_system_state("learning_controller", lc_stats)
                else:
                    # fallback default to avoid missing _stats issue
                    self.self_monitor.update_system_state("learning_controller", {"status": "not_available"})
            except Exception as e:
                logger.debug(f"Learning controller status update failed: {e}")
                self.self_monitor.update_system_state("learning_controller", {"error": str(e)})

            # I/O Interface status
            try:
                if self.io_interface and hasattr(self.io_interface, "get_statistics"):
                    io_stats = self.io_interface.get_statistics()
                    self.self_monitor.update_system_state("io_interface", io_stats if isinstance(io_stats, dict) else {"status": str(io_stats)})
                else:
                    self.self_monitor.update_system_state("io_interface", {"status": "not_available"})
            except Exception as e:
                logger.debug(f"I/O status update failed: {e}")
                self.self_monitor.update_system_state("io_interface", {"error": str(e)})

            # Code Evolution status
            try:
                if self.code_evolution:
                    ce_stats = {
                        "version": (self.code_evolution.get_current_version()[:16] if hasattr(self.code_evolution, "get_current_version") else "unknown"),
                        "changes": len(getattr(self.code_evolution, "_audit_log", [])),
                        "rules": len(getattr(self.code_evolution, "_rules", []))
                    }
                    self.self_monitor.update_system_state("code_evolution", ce_stats)
                else:
                    self.self_monitor.update_system_state("code_evolution", {"version": "none"})
            except Exception as e:
                logger.debug(f"Code evolution status update failed: {e}")
                self.self_monitor.update_system_state("code_evolution", {"error": str(e)})

            # Neuromorphic cluster status (scheduler)
            try:
                cluster_stats = self.scheduler.get_node_status()
                self.self_monitor.update_system_state("neuromorphic_cluster", cluster_stats)
            except Exception as e:
                logger.debug(f"Cluster status update failed: {e}")
                self.self_monitor.update_system_state("neuromorphic_cluster", {"error": str(e)})

        except Exception as e:
            # Outer catch - log but keep running
            logger.error(f"Error updating component statuses (outer): {e}")


    async def _update_system_metrics(self) -> None:
        """Update internal system metrics."""
        try:
            # Update neural load from scheduler
            self.system_metrics["neural_load"] = self.scheduler.get_system_load()
            
            # Update memory usage
            if self.memory_manager:
                memory_stats = self.memory_manager.get_statistics()
                total_items = memory_stats.get("total_items", 0)
                max_items = self.config.get("max_memory_items", 100000)
                self.system_metrics["memory_usage"] = min(1.0, total_items / max_items) if max_items > 0 else 0.0
            
            # Update uptime
            self.system_metrics["uptime"] = time.time() - getattr(self, '_start_time', time.time())
            
            # Update cluster health from scheduler
            node_statuses = self.scheduler.get_node_status()
            active_nodes = sum(1 for status in node_statuses.values() if status["status"] == "active")
            total_nodes = len(node_statuses)
            self.system_metrics["cluster_health"] = f"{active_nodes}/{total_nodes} nodes active"
            
            # Update reasoning efficiency (simplified)
            if self.performance_metrics["reasoning_latencies"]:
                recent_latencies = self.performance_metrics["reasoning_latencies"][-100:]
                avg_latency = sum(recent_latencies) / len(recent_latencies)
                self.system_metrics["reasoning_efficiency"] = max(0.0, min(1.0, 1.0 / (1.0 + avg_latency)))
            
            # Update code evolution rate
            self.system_metrics["code_evolution_rate"] = len(self.evolution_history)
            
        except Exception as e:
            logger.error(f"Error updating system metrics: {e}")
    
    async def _update_component_statuses(self) -> None:
        """Update individual component statuses."""
        try:
            # Knowledge Graph status
            if self.knowledge_graph:
                kg_stats = self.knowledge_graph.get_statistics()
                self.self_monitor.update_system_state(
                    "knowledge_graph",
                    {"concepts": kg_stats["concepts"], "relations": kg_stats["relations"]}
                )
            
            # Reasoning Engine status
            if self.reasoning_engine:
                re_stats = {
                    "rules": self.reasoning_engine.get_rule_count(),
                    "facts": self.reasoning_engine.get_fact_count(),
                    "cache_size": len(self.reasoning_engine._inference_cache)
                }
                self.self_monitor.update_system_state("reasoning_engine", re_stats)
            
            # Memory Manager status
            if self.memory_manager:
                mm_stats = self.memory_manager.get_statistics()
                self.self_monitor.update_system_state("memory_manager", mm_stats)
            
            # Learning Controller status
            if self.learning_controller:
                lc_stats = self.learning_controller.get_statistics()
                self.self_monitor.update_system_state("learning_controller", lc_stats)
            
            # I/O Interface status
            if self.io_interface:
                io_stats = self.io_interface.get_statistics()
                self.self_monitor.update_system_state("io_interface", io_stats)
            
            # Code Evolution status
            if self.code_evolution:
                ce_stats = {
                    "version": self.code_evolution.get_current_version()[:16],
                    "changes": len(self.code_evolution._audit_log),
                    "rules": len(self.code_evolution._rules)
                }
                self.self_monitor.update_system_state("code_evolution", ce_stats)
            
            # Neuromorphic cluster status
            cluster_stats = self.scheduler.get_node_status()
            self.self_monitor.update_system_state("neuromorphic_cluster", cluster_stats)
                
        except Exception as e:
            logger.error(f"Error updating component statuses: {e}")
    
    def save_state(self, filepath: Optional[str] = None) -> bool:
        """
        Save system state to persistent storage.
        
        Args:
            filepath: Path to save file (uses default if None)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if filepath is None:
                filepath = self.config.get("state_save_path", "ai_state.npz")
            
            # Save knowledge graph
            if self.knowledge_graph:
                kg_data = self.knowledge_graph.to_dict()
                with open(self.config.get("knowledge_graph_persistence", "knowledge_graph.json"), 'w') as f:
                    json.dump(kg_data, f)
            
            # Save memory manager
            if self.memory_manager:
                self.memory_manager._save_persistence()
            
            # Save system state
            state_data = {
                "system_metrics": self.system_metrics,
                "evolution_history": self.evolution_history,
                "pending_approvals": dict(self.pending_approvals),
                "config": self.config,
                "timestamp": datetime.now().isoformat(),
                "version": "1.0.0"
            }
            
            with open(filepath, 'wb') as f:
                import pickle
                pickle.dump(state_data, f)

            self.self_monitor.log_change(
                f"System state saved to {filepath}",
                LogLevel.INFO,
                "system_manager"
            )
            
            logger.info(f"System state saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save state: {e}")
            self.system_metrics["errors"] += 1
        if self.self_monitor:
            self.self_monitor.log_change(
                f"Failed to save state: {e}",
                LogLevel.ERROR,
                "system_manager"
            )
            return False
    
    def load_state(self, filepath: Optional[str] = None) -> bool:
        """
        Load system state from persistent storage.
        
        Args:
            filepath: Path to load file (uses default if None)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if filepath is None:
                filepath = self.config.get("state_load_path", "ai_state.npz")
            
            # Load system state
            with open(filepath, 'rb') as f:
                import pickle
                state_data = pickle.load(f)
            
            # Restore system metrics
            self.system_metrics.update(state_data.get("system_metrics", {}))
            
            # Restore evolution history
            self.evolution_history = state_data.get("evolution_history", [])
            
            # Restore pending approvals
            self.pending_approvals = state_data.get("pending_approvals", {})
            
            # Restore config
            self.config.update(state_data.get("config", {}))
            
            # Load knowledge graph
            kg_file = self.config.get("knowledge_graph_persistence", "knowledge_graph.json")
            if os.path.exists(kg_file):
                with open(kg_file, 'r') as f:
                    kg_data = json.load(f)
                self.knowledge_graph = KnowledgeGraph.from_dict(kg_data)
            
            # Load memory manager
            if self.memory_manager:
                self.memory_manager._load_persistence()
            self.self_monitor.log_change(
                f"System state loaded from {filepath}",
                LogLevel.INFO,
                "system_manager"
            )
            
            logger.info(f"System state loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load state: {e}")
            self.system_metrics["errors"] += 1
        if self.self_monitor:
            self.self_monitor.log_change(
                f"Failed to load state: {e}",
                LogLevel.ERROR,
                "system_manager"
            )
            return False
    
    def deploy_to_hardware(self) -> bool:
        """
        Deploy system to neuromorphic hardware.
        
        Returns:
            True if deployment initiated, False otherwise
        """
        logger.info("Initiating neuromorphic hardware deployment...")
        
        try:
            # This would interface with actual neuromorphic hardware deployment systems
            # For now, we'll simulate the deployment process

            self.self_monitor.log_change(
                "Neuromorphic hardware deployment initiated",
                LogLevel.INFO,
                "system_manager"
            )
            
            # Simulate deployment steps
            deployment_steps = [
                "Validating hardware compatibility",
                "Compiling neural network models",
                "Transferring system configuration",
                "Establishing cluster communication",
                "Verifying deployment integrity"
            ]
            
            for step in deployment_steps:
                logger.info(f"Deployment step: {step}")
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Deployment: {step}",
                    LogLevel.INFO,
                    "system_manager"
                )
                time.sleep(0.5)  # Simulate processing time

            self.self_monitor.log_change(
                "Neuromorphic hardware deployment completed successfully",
                LogLevel.INFO,
                "system_manager"
            )
            
            logger.info("Neuromorphic hardware deployment completed")
            return True
            
        except Exception as e:
            logger.error(f"Neuromorphic hardware deployment failed: {e}")
            self.system_metrics["errors"] += 1
        if self.self_monitor:
            self.self_monitor.log_change(
                f"Hardware deployment failed: {e}",
                LogLevel.CRITICAL,
                "system_manager"
            )
            return False
    
    async def start_system(self) -> None:
        """Start the AI system and all its components."""
        logger.info("Starting Neuromorphic AI system...")

        if not self.initialize_system():
            raise RuntimeError("Failed to initialize system")

        # Set start time for uptime calculation
        self._start_time = time.time()

        # Mark alive before starting loops
        self.is_running = True
        self.mode = SystemMode.LEARNING

        # Create primary async tasks (only once)
        loop = asyncio.get_event_loop()
        self.input_handler_task = loop.create_task(self._input_loop())
        self.dashboard_task = loop.create_task(self._dashboard_loop())
        self.learning_task = loop.create_task(self._learning_loop())
        self.reasoning_task = loop.create_task(self._reasoning_loop())

        # start higher-level cycles (main loop, learning/reasoning cycles that use component-wide functions)
        self.main_loop_task = loop.create_task(self._main_loop())
        self.monitoring_task = loop.create_task(self.update_dashboard())
        self.input_task = loop.create_task(self.input_handler())

        if self.config.get("enable_code_evolution", True):
            self.evolution_task = loop.create_task(self.evolution_cycle())

    if self.self_monitor:
        self.self_monitor.log_change(
            "Neuromorphic AI system started successfully",
            LogLevel.INFO,
            "system_manager"
        )
        logger.info("Neuromorphic AI system started successfully")
        # Start the live dashboard server in a background thread
#            try:
#                # If dashboard_server exposes `socketio`, use it; otherwise fall back to app.run
#               if hasattr(dashboard_server, "socketio"):
#                  some flask-socketio versions require allow_unsafe_werkzeug in dev mode on Python 3.13
#                dashboard_server.socketio.run(
#                    dashboard_server.app,
#                   host=self.config.get("dashboard_host", "127.0.0.1"),
#                  port=self.config.get("dashboard_port", 8080),
#                 allow_unsafe_werkzeug=True
#            )
#                else:
#          # fallback simple Flask runner
#         dashboard_server.app.run(
#          host=self.config.get("dashboard_host", "127.0.0.1"),
#           port=self.config.get("dashboard_port", 8080),
#          threaded=True
#     )
#             except Exception as e:
#                 # log but DO NOT call shutdown(); let the main system keep working
#                 logger.exception(f"Dashboard server failed to start: {e}")
#    
#         dashboard_thread = threading.Thread(target=start_dashboard, daemon=True)
#         dashboard_thread.start()
#      """

    
    async def _main_loop(self) -> None:
        """Main system loop for coordination."""
        logger.info("Entering main system loop...")
        
        while not self.shutdown_event.is_set():
            try:
                # Process output queue
                while not self.output_queue.empty():
                    output_data = await self.output_queue.get()
                    if self.io_interface:
                        # Send output through I/O interface
                        await self.io_interface.send_text_async(
                            str(output_data.data),
                            destination=output_data.destination
                        )
                
                # Periodic maintenance tasks
                await self._perform_maintenance()
                
                # Update node heartbeats
                self._update_node_heartbeats()
                
                # Small delay to prevent busy waiting
                await asyncio.sleep(0.01)
                
            except asyncio.CancelledError:
                logger.info("Main loop cancelled")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                self.system_metrics["errors"] += 1
            if self.self_monitor:
                self.self_monitor.log_change(
                    f"Main loop error: {e}",
                    LogLevel.ERROR,
                    "system_manager"
                )
                await asyncio.sleep(0.1)
    
    async def _perform_maintenance(self) -> None:
        """Perform periodic maintenance tasks."""
        try:
            # Clean up old pending approvals
            with self.approval_lock:
                current_time = datetime.now()
                expired_approvals = [
                    aid for aid, approval in self.pending_approvals.items()
                    if (current_time - approval["timestamp"]).total_seconds() > 3600  # 1 hour
                ]
                for aid in expired_approvals:
                    del self.pending_approvals[aid]
            
            # Memory cleanup (working memory decay)
            if self.memory_manager:
                # The memory manager handles its own decay, but we can log it
                pass
            
            # Performance metrics cleanup
            max_metrics_history = 1000
            for metric_list in self.performance_metrics.values():
                if len(metric_list) > max_metrics_history:
                    metric_list[:] = metric_list[-max_metrics_history:]
            
            # Save state periodically
            if self.config.get("auto_save_enabled", True):
                save_interval = self.config.get("auto_save_interval", 3600)  # 1 hour
                if hasattr(self, '_last_save') and time.time() - self._last_save > save_interval:
                    await asyncio.get_event_loop().run_in_executor(None, self.save_state)
                    self._last_save = time.time()
                    
        except Exception as e:
            logger.error(f"Error during maintenance: {e}")
    
    def _update_node_heartbeats(self) -> None:
        """Update heartbeats for neuromorphic nodes."""
        try:
            for node in self.scheduler.nodes.values():
                # In a real system, this would come from actual node communication
                # For simulation, we'll update periodically
                if (datetime.now() - node.last_heartbeat).total_seconds() < 30:
                    node.update_heartbeat()
        except Exception as e:
            logger.error(f"Error updating node heartbeats: {e}")
    
    async def shutdown(self) -> None:
        """Gracefully shutdown the AI system."""
        logger.info("Initiating system shutdown...")
        
        # Set shutdown event
        self.shutdown_event.set()
        self.is_running = False
        self.mode = SystemMode.SHUTDOWN
        
        # Cancel all async tasks
        tasks = [
            self.main_loop_task, 
            self.learning_task, 
            self.reasoning_task, 
            self.monitoring_task, 
            self.input_task,
            self.evolution_task
        ]
        
        for task in tasks:
            if task and not task.done():
                task.cancel()
        
        # Wait for tasks to complete
        await asyncio.gather(*[t for t in tasks if t], return_exceptions=True)
        
        # Save system state
        # Save system state - robust to executor shutdown
        try:
            await asyncio.to_thread(self.save_state)
        except RuntimeError as e:
            # Event loop executor may be shut down during termination; call sync fallback
            logger.warning(f"Async save failed ({e}), falling back to sync save.")
            try:
                self.save_state()
            except Exception as e2:
                logger.error(f"Sync fallback save_state failed: {e2}")

        
        # Shutdown components
        if self.self_monitor:
            self.self_monitor.log_change(
                "System shutdown initiated",
                LogLevel.INFO,
                "system_manager"
            )
        
        logger.info("System shutdown completed")
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get current system status.
        
        Returns:
            Dictionary with system status information
        """
        return {
            "mode": self.mode.value,
            "is_running": self.is_running,
            "metrics": self.system_metrics,
            "uptime": time.time() - getattr(self, '_start_time', time.time()),
            "errors": self.system_metrics["errors"],
            "pending_approvals": len(self.pending_approvals),
            "evolution_events": self.system_metrics["evolution_events"],
            "cluster_status": self.scheduler.get_node_status()
        }

async def main():
    """Main execution function for Neuromorphic AI Core."""
    ai_system = None
    dashboard_thread = None
    
    try:
        # Initialize the AI system
        logger.info("Initializing Neuromorphic AI Core...")
        ai_system = NeuromorphicAICore("neuromorphic_config.json")
        
        # Start the system (calls your startsystem method)
        await ai_system.start_system()
        logger.info("System started successfully")
        
        # Set system to running state
        ai_system.is_running = True
        ai_system.shutdown_event.clear()
        import dashboard_server
        import dashboard_server
          
        # Set up signal handlers for graceful shutdown
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating shutdown...")
            ai_system.shutdown_event.set()
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        # Start background tasks (learning loop, reasoning loop, etc.)
        background_tasks = []
        try:
            if hasattr(ai_system, 'learning_loop'):
                learning_task = asyncio.create_task(ai_system.learning_loop())
                background_tasks.append(learning_task)
                logger.info("Learning loop started")
            
            if hasattr(ai_system, 'reasoning_loop'):
                reasoning_task = asyncio.create_task(ai_system.reasoning_loop())
                background_tasks.append(reasoning_task)
                logger.info("Reasoning loop started")
                
            if hasattr(ai_system, 'maintenance_loop'):
                maintenance_task = asyncio.create_task(ai_system.maintenance_loop())
                background_tasks.append(maintenance_task)
                logger.info("Maintenance loop started")
        except Exception as e:
            logger.error(f"Error starting background tasks: {e}")
        
        # Main interaction loop
        print("\n" + "="*60)
        print("✅ Neuromorphic AI system running")
        print("="*60)
        print("Type your message and press Enter (or type 'exit'/'quit' to stop)\n")
        
        while ai_system.is_running and not ai_system.shutdown_event.is_set():
            try:
                # Get user input asynchronously
                user_input = await asyncio.to_thread(input, "You: ")
                
                # Check for exit commands
                if user_input.strip().lower() in ("exit", "quit", "stop", "shutdown"):
                    logger.info("User requested shutdown")
                    print("\n🔄 Shutting down gracefully...")
                    break
                
                # Skip empty input
                if not user_input.strip():
                    continue
                
                # Process the input through the AI system
                try:
                    # Try multiple processing methods based on your architecture
                    if hasattr(ai_system, 'process_input'):
                        response = await ai_system.process_input(user_input.strip())
                    elif hasattr(ai_system, 'io_interface') and ai_system.io_interface:
                        # Queue input through IO interface
                        input_data = InputData(data=user_input.strip())
                        await ai_system.input_queue.put(input_data)
                        
                        # Wait briefly for processing and response
                        try:
                            output_data = await asyncio.wait_for(
                                ai_system.output_queue.get(),
                                timeout=5.0
                            )
                            response = str(output_data.data)
                        except asyncio.TimeoutError:
                            response = "⏳ Processing... (response queued)"
                    else:
                        # Fallback: simple acknowledgment and learning queue
                        await ai_system.learning_queue.put(user_input.strip())
                        response = f"✓ Input queued for learning: '{user_input.strip()[:50]}...'"
                    
                    # Display the response
                    print(f"AI: {response}\n")
                    
                    # Update metrics
                    ai_system.system_metrics['processed_inputs'] += 1
                    
                except Exception as proc_err:
                    logger.error(f"Error processing input: {proc_err}")
                    print(f"⚠️  Processing error: {proc_err}\n")
                    ai_system.system_metrics['errors'] += 1
                    
            except EOFError:
                logger.info("Input stream closed (EOF)")
                print("\n📭 Input stream closed")
                break
            except KeyboardInterrupt:
                logger.info("Keyboard interrupt received")
                print("\n⚠️  Interrupted by user")
                break
            except Exception as input_err:
                logger.error(f"Error in input loop: {input_err}")
                await asyncio.sleep(0.1)
    
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt during initialization")
        print("\n⚠️  Startup interrupted")
    
    except Exception as e:
        logger.error(f"Unexpected error in main: {e}", exc_info=True)
        
        # Try to log to self-monitor
        try:
            if ai_system and hasattr(ai_system, 'self_monitor') and ai_system.self_monitor:
                ai_system.self_monitor.log_change(
                    f"Critical system error in main: {e}",
                    LogLevel.CRITICAL,
                    "system_manager"
                )
        except Exception as log_err:
            logger.error(f"Failed to log to self_monitor: {log_err}")
    
    finally:
        # Graceful shutdown sequence
        print("\n" + "="*60)
        print("🔄 Initiating shutdown sequence...")
        print("="*60)
        
        try:
            # Cancel all background tasks
            if 'background_tasks' in locals():
                for task in background_tasks:
                    if task and not task.done():
                        task.cancel()
                        logger.info(f"Cancelled task: {task.get_name()}")
                
                # Wait for tasks to complete cancellation
                if background_tasks:
                    await asyncio.gather(*background_tasks, return_exceptions=True)
                    logger.info("All background tasks cancelled")
            
            # Shutdown the AI system if it exists and is running
            if ai_system:
                if getattr(ai_system, 'is_running', False):
                    try:
                        await ai_system.shutdown()
                        logger.info("AI system shutdown completed")
                    except Exception as shutdown_err:
                        logger.error(f"Error during system shutdown: {shutdown_err}")
                
                # Save system state before exit
                try:
                    if hasattr(ai_system, 'save_state'):
                        await asyncio.get_event_loop().run_in_executor(
                            None,
                            ai_system.save_state
                        )
                        logger.info("System state saved")
                except Exception as save_err:
                    logger.error(f"Error saving state: {save_err}")
        
        except Exception as final_err:
            logger.error(f"Error in final cleanup: {final_err}")
        
        finally:
            print("✅ Neuromorphic AI system terminated")
            logger.info("Neuromorphic AI system terminated")
print("AICore methods:", dir(NeuromorphicAICore))


class GPTOSSIntegration:
    def __init__(self, model_path: str = "gpt-oss-120b"):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load the GPT-OSS model."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                low_cpu_mem_usage=True
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            logger.warning(f"Failed to load GPT-OSS model: {e}")
            self.tokenizer = None
            self.model = None
    
    def generate_response(self, prompt: str, max_length: int = 200) -> str:
        """Generate response using GPT-OSS."""
        if not self.model or not self.tokenizer:
            return "GPT-OSS model not available"
        
        try:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_length=max_length,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return response[len(prompt):].strip()
        except Exception as e:
            logger.error(f"GPT-OSS generation error: {e}")
            return "Error generating response"
    
    def extract_knowledge(self, text: str) -> List[str]:
        """Extract knowledge points from text."""
        prompt = f"Extract key facts and knowledge points from this text:\n\n{text}\n\nKey points:"
        response = self.generate_response(prompt, max_length=300)
        return [point.strip() for point in response.split('\n') if point.strip()]


# GUI class...

def on_user_submit(self):
    prompt = self.input_box.text()
    # call the async method in background, so GUI doesn't freeze
    self.query_and_display(prompt)
    self.learn_and_display(prompt)


async def query_and_display(self, prompt):
    answer = await self.ai_system.query_knowledge(prompt)
    self.output_box.setText(answer)  # show result in the GUI


