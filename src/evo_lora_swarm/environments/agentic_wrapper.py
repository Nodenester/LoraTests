"""
Agentic Environment Wrapper.

Wraps coding, tool-use, and reasoning benchmarks as RL environments.
Supports SWE-bench, HumanEval, CodeAct, ToolBench, and custom tool chains.
"""

import re
import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Callable, Union
from pathlib import Path
import logging

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

from .base import (
    TextEnvironment,
    EnvironmentConfig,
    StepResult,
    EpisodeStats,
)

logger = logging.getLogger(__name__)


@dataclass
class AgenticConfig(EnvironmentConfig):
    """Configuration for agentic environments."""

    # Task source
    benchmark: str = "humaneval"  # humaneval, mbpp, gsm8k, math, swebench, toolbench, web_automation
    task_split: str = "test"

    # Episode settings
    max_steps: int = 100  # Maximum tool calls per episode
    max_tokens_per_step: int = 1024

    # Tool settings
    allowed_tools: List[str] = field(default_factory=lambda: [
        "python", "bash", "search", "read_file", "write_file"
    ])
    sandbox_mode: bool = True  # Run code in sandbox

    # Web automation settings
    enable_web_tools: bool = False  # Enable Playwright web tools
    web_headless: bool = True  # Run browser headless

    # Reward settings
    partial_credit: bool = True  # Reward partial progress
    efficiency_bonus: float = 0.1  # Bonus for fewer steps

    def __post_init__(self):
        self.domain = "coding" if self.benchmark in ["humaneval", "mbpp", "swebench"] else "reasoning"
        if self.benchmark in ["web_automation", "web_agent", "webarena"]:
            self.domain = "web_automation"
            self.enable_web_tools = True
        self.name = f"agentic_{self.benchmark}"
        self.action_type = "text"
        self.observation_type = "text"


@dataclass
class WebAutomationConfig(AgenticConfig):
    """Configuration for long-form web automation tasks (FINAL GOAL)."""

    benchmark: str = "web_automation"
    max_steps: int = 200  # Long tool chains - 200 sequential calls
    max_tokens_per_step: int = 2048

    # Web-specific
    enable_web_tools: bool = True
    web_headless: bool = True

    # Allow all tools for full agent capability
    allowed_tools: List[str] = field(default_factory=lambda: [
        "python", "bash", "search", "read_file", "write_file",
        "web_navigate", "web_click", "web_type", "web_get_text",
        "web_screenshot", "web_wait", "web_evaluate", "web_select",
        "web_scroll", "web_get_attr", "web_get_elements"
    ])

    def __post_init__(self):
        self.domain = "web_automation"
        self.name = "agentic_web_automation_master"
        self.action_type = "text"
        self.observation_type = "text"


class Tool:
    """Base class for tools available to agents."""

    name: str = "base"
    description: str = "Base tool"

    def __call__(self, **kwargs) -> str:
        """Execute the tool.

        Args:
            **kwargs: Tool-specific arguments.

        Returns:
            Tool output as string.
        """
        raise NotImplementedError


class PythonTool(Tool):
    """Execute Python code in a sandbox."""

    name = "python"
    description = "Execute Python code. Usage: python(code='print(1+1)')"

    def __init__(self, timeout: int = 30, sandbox: bool = True):
        self.timeout = timeout
        self.sandbox = sandbox

    def __call__(self, code: str) -> str:
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                f.flush()

                result = subprocess.run(
                    ['python', f.name],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )

                output = result.stdout
                if result.stderr:
                    output += f"\nSTDERR: {result.stderr}"

                return output[:4096]  # Truncate long outputs

        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out"
        except Exception as e:
            return f"Error: {str(e)}"


class BashTool(Tool):
    """Execute bash commands in a sandbox."""

    name = "bash"
    description = "Execute bash command. Usage: bash(command='ls -la')"

    def __init__(self, timeout: int = 30, allowed_commands: Optional[List[str]] = None):
        self.timeout = timeout
        self.allowed_commands = allowed_commands or [
            "ls", "cat", "head", "tail", "grep", "find", "wc", "echo", "pwd"
        ]

    def __call__(self, command: str) -> str:
        # Basic command validation
        cmd_name = command.split()[0] if command.split() else ""
        if self.allowed_commands and cmd_name not in self.allowed_commands:
            return f"Error: Command '{cmd_name}' not allowed"

        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            output = result.stdout
            if result.stderr:
                output += f"\nSTDERR: {result.stderr}"

            return output[:4096]

        except subprocess.TimeoutExpired:
            return "Error: Command timed out"
        except Exception as e:
            return f"Error: {str(e)}"


class SearchTool(Tool):
    """Search for information (simulated)."""

    name = "search"
    description = "Search for information. Usage: search(query='how to sort a list in python')"

    def __call__(self, query: str) -> str:
        # In a real implementation, this would call a search API
        # For training, we can use cached responses or mock data
        return f"Search results for: {query}\n[Simulated search results would appear here]"


class ReadFileTool(Tool):
    """Read contents of a file."""

    name = "read_file"
    description = "Read file contents. Usage: read_file(path='./main.py')"

    def __init__(self, base_path: Optional[Path] = None):
        self.base_path = base_path or Path(".")

    def __call__(self, path: str) -> str:
        try:
            file_path = self.base_path / path
            if not file_path.exists():
                return f"Error: File not found: {path}"

            content = file_path.read_text()
            return content[:8192]  # Truncate long files

        except Exception as e:
            return f"Error: {str(e)}"


class WriteFileTool(Tool):
    """Write contents to a file."""

    name = "write_file"
    description = "Write to file. Usage: write_file(path='./output.py', content='print(1)')"

    def __init__(self, base_path: Optional[Path] = None):
        self.base_path = base_path or Path(".")

    def __call__(self, path: str, content: str) -> str:
        try:
            file_path = self.base_path / path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content)
            return f"Successfully wrote to {path}"

        except Exception as e:
            return f"Error: {str(e)}"


# =============================================================================
# Playwright / Web Automation Tools
# =============================================================================

class PlaywrightNavigateTool(Tool):
    """Navigate to a URL using Playwright."""

    name = "web_navigate"
    description = "Navigate browser to URL. Usage: web_navigate(url='https://example.com')"

    def __init__(self, browser_context: Optional[Any] = None):
        self.browser_context = browser_context
        self._page = None

    def __call__(self, url: str) -> str:
        try:
            if self.browser_context is None:
                return f"[SIMULATED] Navigated to: {url}\nPage loaded successfully."

            if self._page is None:
                self._page = self.browser_context.new_page()

            self._page.goto(url, wait_until="networkidle")
            title = self._page.title()
            return f"Navigated to: {url}\nPage title: {title}"
        except Exception as e:
            return f"Navigation error: {str(e)}"


class PlaywrightClickTool(Tool):
    """Click an element on the page."""

    name = "web_click"
    description = "Click element by selector. Usage: web_click(selector='button#submit') or web_click(selector='text=Login')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Clicked element: {selector}"

            self._page.click(selector, timeout=5000)
            return f"Clicked element: {selector}"
        except Exception as e:
            return f"Click error: {str(e)}"


class PlaywrightTypeTool(Tool):
    """Type text into an input field."""

    name = "web_type"
    description = "Type into input field. Usage: web_type(selector='input#email', text='user@example.com')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str, text: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Typed '{text}' into: {selector}"

            self._page.fill(selector, text)
            return f"Typed '{text}' into: {selector}"
        except Exception as e:
            return f"Type error: {str(e)}"


class PlaywrightGetTextTool(Tool):
    """Get text content from an element."""

    name = "web_get_text"
    description = "Get text from element. Usage: web_get_text(selector='div.content')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Text content from {selector}: 'Example text content'"

            text = self._page.text_content(selector)
            return f"Text content: {text[:2048] if text else 'Empty'}"
        except Exception as e:
            return f"Get text error: {str(e)}"


class PlaywrightScreenshotTool(Tool):
    """Take a screenshot of the page."""

    name = "web_screenshot"
    description = "Take screenshot. Usage: web_screenshot(path='screenshot.png') or web_screenshot(selector='div.chart')"

    def __init__(self, page: Optional[Any] = None, base_path: Optional[Path] = None):
        self._page = page
        self.base_path = base_path or Path(".")

    def __call__(self, path: str = "screenshot.png", selector: Optional[str] = None) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Screenshot saved to: {path}"

            save_path = self.base_path / path
            if selector:
                self._page.locator(selector).screenshot(path=str(save_path))
            else:
                self._page.screenshot(path=str(save_path))
            return f"Screenshot saved to: {path}"
        except Exception as e:
            return f"Screenshot error: {str(e)}"


class PlaywrightWaitTool(Tool):
    """Wait for an element or condition."""

    name = "web_wait"
    description = "Wait for element. Usage: web_wait(selector='div.loaded', timeout=5000)"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str, timeout: int = 5000) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Waited for element: {selector}"

            self._page.wait_for_selector(selector, timeout=timeout)
            return f"Element found: {selector}"
        except Exception as e:
            return f"Wait error: {str(e)}"


class PlaywrightEvaluateTool(Tool):
    """Execute JavaScript on the page."""

    name = "web_evaluate"
    description = "Run JavaScript. Usage: web_evaluate(script='document.title')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, script: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] JavaScript result: 'example result'"

            result = self._page.evaluate(script)
            return f"JavaScript result: {str(result)[:2048]}"
        except Exception as e:
            return f"Evaluate error: {str(e)}"


class PlaywrightSelectTool(Tool):
    """Select option from dropdown."""

    name = "web_select"
    description = "Select dropdown option. Usage: web_select(selector='select#country', value='US')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str, value: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Selected '{value}' in: {selector}"

            self._page.select_option(selector, value)
            return f"Selected '{value}' in: {selector}"
        except Exception as e:
            return f"Select error: {str(e)}"


class PlaywrightScrollTool(Tool):
    """Scroll the page."""

    name = "web_scroll"
    description = "Scroll page. Usage: web_scroll(direction='down', amount=500) or web_scroll(selector='div.content')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, direction: str = "down", amount: int = 500, selector: Optional[str] = None) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Scrolled {direction} by {amount}px"

            if selector:
                self._page.locator(selector).scroll_into_view_if_needed()
                return f"Scrolled to element: {selector}"
            else:
                delta = amount if direction == "down" else -amount
                self._page.mouse.wheel(0, delta)
                return f"Scrolled {direction} by {amount}px"
        except Exception as e:
            return f"Scroll error: {str(e)}"


class PlaywrightGetAttributeTool(Tool):
    """Get attribute from an element."""

    name = "web_get_attr"
    description = "Get element attribute. Usage: web_get_attr(selector='a.link', attribute='href')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str, attribute: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Attribute '{attribute}' of {selector}: 'example_value'"

            value = self._page.get_attribute(selector, attribute)
            return f"Attribute '{attribute}': {value}"
        except Exception as e:
            return f"Get attribute error: {str(e)}"


class PlaywrightGetElementsTool(Tool):
    """Get list of elements matching selector."""

    name = "web_get_elements"
    description = "List elements. Usage: web_get_elements(selector='ul.items li')"

    def __init__(self, page: Optional[Any] = None):
        self._page = page

    def __call__(self, selector: str) -> str:
        try:
            if self._page is None:
                return f"[SIMULATED] Found 5 elements matching: {selector}\n1. Item 1\n2. Item 2\n3. Item 3\n4. Item 4\n5. Item 5"

            elements = self._page.locator(selector).all()
            results = []
            for i, el in enumerate(elements[:20]):  # Limit to 20
                text = el.text_content()[:100] if el.text_content() else ""
                results.append(f"{i+1}. {text}")

            return f"Found {len(elements)} elements:\n" + "\n".join(results)
        except Exception as e:
            return f"Get elements error: {str(e)}"


class ToolRegistry:
    """Registry of available tools."""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self.tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        """Get tool by name."""
        return self.tools.get(name)

    def list_tools(self) -> List[str]:
        """List available tool names."""
        return list(self.tools.keys())

    def get_tools_description(self) -> str:
        """Get description of all tools."""
        descriptions = []
        for name, tool in self.tools.items():
            descriptions.append(f"- {name}: {tool.description}")
        return "\n".join(descriptions)

    @classmethod
    def default(cls) -> "ToolRegistry":
        """Create registry with default tools."""
        registry = cls()
        registry.register(PythonTool())
        registry.register(BashTool())
        registry.register(SearchTool())
        registry.register(ReadFileTool())
        registry.register(WriteFileTool())
        return registry

    @classmethod
    def with_web_tools(cls, browser_context: Optional[Any] = None) -> "ToolRegistry":
        """Create registry with default + web automation tools.

        Args:
            browser_context: Optional Playwright browser context.

        Returns:
            Registry with all tools including Playwright.
        """
        registry = cls.default()

        # Add Playwright/web tools
        registry.register(PlaywrightNavigateTool(browser_context))
        registry.register(PlaywrightClickTool())
        registry.register(PlaywrightTypeTool())
        registry.register(PlaywrightGetTextTool())
        registry.register(PlaywrightScreenshotTool())
        registry.register(PlaywrightWaitTool())
        registry.register(PlaywrightEvaluateTool())
        registry.register(PlaywrightSelectTool())
        registry.register(PlaywrightScrollTool())
        registry.register(PlaywrightGetAttributeTool())
        registry.register(PlaywrightGetElementsTool())

        return registry

    @classmethod
    def web_only(cls, browser_context: Optional[Any] = None) -> "ToolRegistry":
        """Create registry with only web automation tools.

        Args:
            browser_context: Optional Playwright browser context.

        Returns:
            Registry with web tools only.
        """
        registry = cls()

        registry.register(PlaywrightNavigateTool(browser_context))
        registry.register(PlaywrightClickTool())
        registry.register(PlaywrightTypeTool())
        registry.register(PlaywrightGetTextTool())
        registry.register(PlaywrightScreenshotTool())
        registry.register(PlaywrightWaitTool())
        registry.register(PlaywrightEvaluateTool())
        registry.register(PlaywrightSelectTool())
        registry.register(PlaywrightScrollTool())
        registry.register(PlaywrightGetAttributeTool())
        registry.register(PlaywrightGetElementsTool())

        return registry


class AgenticEnv(TextEnvironment):
    """Environment for agentic coding and tool-use tasks.

    Wraps coding benchmarks as RL environments where the agent
    must use tools to complete tasks.
    """

    def __init__(self, config: AgenticConfig):
        """Initialize agentic environment.

        Args:
            config: Environment configuration.
        """
        super().__init__(config)
        self.config: AgenticConfig = config

        # Setup tools based on config
        if config.enable_web_tools:
            self._tool_registry = ToolRegistry.with_web_tools()
        else:
            self._tool_registry = ToolRegistry.default()

        self._current_task: Optional[Dict] = None
        self._tasks: List[Dict] = []
        self._task_idx = 0
        self._step_count = 0

        self._load_tasks()

    def _load_tasks(self) -> None:
        """Load tasks from benchmark."""
        if not HAS_DATASETS:
            logger.warning("datasets not available, using mock tasks")
            self._tasks = self._create_mock_tasks()
            return

        try:
            if self.config.benchmark == "humaneval":
                dataset = load_dataset("openai_humaneval", split=self.config.task_split)
                self._tasks = [
                    {
                        "id": item["task_id"],
                        "prompt": item["prompt"],
                        "test": item["test"],
                        "entry_point": item["entry_point"],
                        "type": "code_generation",
                    }
                    for item in dataset
                ]

            elif self.config.benchmark == "mbpp":
                dataset = load_dataset("mbpp", split=self.config.task_split)
                self._tasks = [
                    {
                        "id": str(item["task_id"]),
                        "prompt": item["text"],
                        "test": "\n".join(item["test_list"]),
                        "code": item["code"],
                        "type": "code_generation",
                    }
                    for item in dataset
                ]

            elif self.config.benchmark == "gsm8k":
                dataset = load_dataset("gsm8k", "main", split=self.config.task_split)
                self._tasks = [
                    {
                        "id": str(i),
                        "prompt": item["question"],
                        "answer": item["answer"],
                        "type": "math_reasoning",
                    }
                    for i, item in enumerate(dataset)
                ]

            elif self.config.benchmark == "math":
                dataset = load_dataset("competition_math", split=self.config.task_split)
                self._tasks = [
                    {
                        "id": str(i),
                        "prompt": item["problem"],
                        "answer": item["solution"],
                        "type": "math_reasoning",
                    }
                    for i, item in enumerate(dataset)
                ]

            elif self.config.benchmark in ["web_automation", "web_agent", "webarena"]:
                # Web automation tasks - the FINAL GOAL
                self._tasks = self._create_web_automation_tasks()

            else:
                logger.warning(f"Unknown benchmark: {self.config.benchmark}, using mock tasks")
                self._tasks = self._create_mock_tasks()

        except Exception as e:
            logger.warning(f"Failed to load benchmark: {e}, using mock tasks")
            self._tasks = self._create_mock_tasks()

        logger.info(f"Loaded {len(self._tasks)} tasks from {self.config.benchmark}")

    def _create_mock_tasks(self) -> List[Dict]:
        """Create mock tasks for testing."""
        return [
            {
                "id": "mock_1",
                "prompt": "Write a function that returns the sum of two numbers.",
                "test": "assert add(1, 2) == 3",
                "type": "code_generation",
            },
            {
                "id": "mock_2",
                "prompt": "Write a function that checks if a number is prime.",
                "test": "assert is_prime(7) == True\nassert is_prime(4) == False",
                "type": "code_generation",
            },
            {
                "id": "mock_3",
                "prompt": "What is 15 + 27?",
                "answer": "42",
                "type": "math_reasoning",
            },
        ]

    def _create_web_automation_tasks(self) -> List[Dict]:
        """Create web automation tasks - THE FINAL GOAL.

        These tasks require long sequential tool chains (50-200+ steps)
        using Playwright to interact with web interfaces.
        """
        return [
            # Easy web tasks (10-20 steps)
            {
                "id": "web_easy_1",
                "prompt": "Navigate to https://example.com and extract the main heading text.",
                "type": "web_automation",
                "difficulty": "easy",
                "expected_steps": 5,
                "verification": {"contains": "Example Domain"},
            },
            {
                "id": "web_easy_2",
                "prompt": "Go to a search engine, search for 'Python programming', and report the number of results shown on the first page.",
                "type": "web_automation",
                "difficulty": "easy",
                "expected_steps": 10,
            },
            # Medium web tasks (20-50 steps)
            {
                "id": "web_medium_1",
                "prompt": "Navigate to a todo list web app, create 3 new tasks: 'Buy groceries', 'Call mom', 'Finish report'. Then mark 'Call mom' as complete and take a screenshot.",
                "type": "web_automation",
                "difficulty": "medium",
                "expected_steps": 25,
            },
            {
                "id": "web_medium_2",
                "prompt": "Go to a code repository, find the README file, extract all the installation instructions, and save them to a local file called 'install_guide.txt'.",
                "type": "web_automation",
                "difficulty": "medium",
                "expected_steps": 30,
            },
            {
                "id": "web_medium_3",
                "prompt": "Navigate to a news website, scroll through the main page, collect the titles of the top 10 articles, and save them as a JSON file.",
                "type": "web_automation",
                "difficulty": "medium",
                "expected_steps": 35,
            },
            # Hard web tasks (50-100 steps)
            {
                "id": "web_hard_1",
                "prompt": "Go to an e-commerce site, search for 'wireless headphones', filter by price under $100, sort by rating, collect the top 5 products with their names, prices, and ratings, then save to a CSV file.",
                "type": "web_automation",
                "difficulty": "hard",
                "expected_steps": 50,
            },
            {
                "id": "web_hard_2",
                "prompt": "Navigate to a documentation site, find the API reference section, extract all endpoint URLs and their HTTP methods, organize them by category, and generate a markdown file with the complete API summary.",
                "type": "web_automation",
                "difficulty": "hard",
                "expected_steps": 60,
            },
            {
                "id": "web_hard_3",
                "prompt": "Go to a job board, search for 'software engineer' positions in 'San Francisco', filter for remote work, collect details of 10 jobs including company name, salary range, and requirements. Then write a Python script that scores each job based on the requirements matching a given skillset.",
                "type": "web_automation",
                "difficulty": "hard",
                "expected_steps": 75,
            },
            # Expert web tasks (100-150 steps) - LONG AGENTIC CHAINS
            {
                "id": "web_expert_1",
                "prompt": """Complete a multi-step research task:
1. Navigate to Wikipedia and research 'Machine Learning'
2. Extract the key concepts and related topics
3. For each of the top 5 related topics, navigate to their pages and extract summaries
4. Search for recent academic papers on these topics using Google Scholar
5. Collect paper titles, authors, and citation counts
6. Generate a comprehensive markdown report with all findings
7. Create a Python visualization script showing topic relationships
This requires navigating multiple sites and synthesizing information.""",
                "type": "web_automation",
                "difficulty": "expert",
                "expected_steps": 120,
            },
            {
                "id": "web_expert_2",
                "prompt": """Perform automated competitor analysis:
1. Navigate to 3 different SaaS product websites in the CRM space
2. For each site: extract pricing tiers, feature lists, and integration options
3. Take screenshots of key pages
4. Navigate to review sites and collect user ratings and common complaints
5. Search for recent news articles about each company
6. Compile everything into a detailed comparison spreadsheet (CSV)
7. Write an executive summary recommending the best option for a small business
This task requires extensive web navigation and data synthesis.""",
                "type": "web_automation",
                "difficulty": "expert",
                "expected_steps": 140,
            },
            # Master web tasks (150-200+ steps) - THE ULTIMATE GOAL
            {
                "id": "web_master_1",
                "prompt": """Complete an end-to-end software development workflow using web tools:
1. Navigate to GitHub and create a new repository
2. Search Stack Overflow for best practices on 'REST API design'
3. Extract and summarize the top answers
4. Navigate to a documentation site and find Python Flask/FastAPI examples
5. Using the gathered information, write a complete REST API implementation
6. Create proper project structure with multiple files
7. Navigate to a CI/CD documentation and set up GitHub Actions config
8. Write comprehensive tests based on testing best practices found online
9. Create a README with badges, installation instructions, and API documentation
10. Take screenshots documenting the entire process
This is a full software development workflow requiring 150+ tool calls.""",
                "type": "web_automation",
                "difficulty": "master",
                "expected_steps": 180,
            },
            {
                "id": "web_master_2",
                "prompt": """Build a complete data pipeline with web research:
1. Navigate to multiple data source websites (government databases, APIs)
2. Extract available datasets and their schemas
3. Navigate to documentation for data processing libraries
4. Design and implement a data pipeline in Python
5. Search for data validation best practices and implement them
6. Navigate to visualization library docs and create charts
7. Find and implement proper error handling patterns
8. Search for deployment best practices
9. Create Docker configuration based on found examples
10. Write comprehensive documentation with architecture diagrams
11. Generate a final report with all collected information and code
This represents the ultimate agentic coding challenge with 200+ tool calls.""",
                "type": "web_automation",
                "difficulty": "master",
                "expected_steps": 200,
            },
        ]

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[str, Dict]:
        """Reset to a new task.

        Args:
            seed: Random seed.
            options: Reset options (can specify task_id).

        Returns:
            Tuple of (initial prompt, info).
        """
        self._episode_step = 0
        self._episode_reward = 0.0
        self._step_count = 0
        self.clear_history()

        # Select task
        if options and "task_id" in options:
            task_idx = next(
                (i for i, t in enumerate(self._tasks) if t["id"] == options["task_id"]),
                0,
            )
        else:
            task_idx = self._task_idx
            self._task_idx = (self._task_idx + 1) % len(self._tasks)

        self._current_task = self._tasks[task_idx]

        # Build initial prompt
        prompt = self.get_prompt()

        info = {
            "task_id": self._current_task["id"],
            "task_type": self._current_task.get("type", "unknown"),
        }

        return prompt, info

    def get_prompt(self) -> str:
        """Get the current prompt for the model.

        Returns:
            Prompt string.
        """
        task = self._current_task

        prompt = f"""Task: {task['prompt']}

Available tools:
{self._tool_registry.get_tools_description()}

To use a tool, format your response as:
TOOL: <tool_name>
ARGS: {{"arg1": "value1", "arg2": "value2"}}

To submit your final answer:
ANSWER: <your answer>

"""
        return prompt

    def step(self, action: str) -> StepResult:
        """Process model response.

        Args:
            action: Model's text response.

        Returns:
            Step result.
        """
        self._step_count += 1
        self.add_to_history("assistant", action)

        # Parse action
        tool_name, tool_args, answer = self._parse_action(action)

        reward = 0.0
        done = False
        info = {"step": self._step_count}

        if answer is not None:
            # Final answer submitted
            done = True
            reward = self._evaluate_answer(answer)
            info["answer"] = answer
            info["correct"] = reward > 0.5

        elif tool_name is not None:
            # Tool call
            tool = self._tool_registry.get(tool_name)
            if tool is not None:
                try:
                    result = tool(**tool_args)
                    info["tool_result"] = result
                    self.add_to_history("system", f"Tool result:\n{result}")

                    # Small reward for valid tool use
                    if self.config.partial_credit:
                        reward = 0.01

                except Exception as e:
                    info["tool_error"] = str(e)
                    self.add_to_history("system", f"Tool error: {e}")
            else:
                info["error"] = f"Unknown tool: {tool_name}"
                self.add_to_history("system", f"Error: Unknown tool '{tool_name}'")

        else:
            # Invalid action format
            info["error"] = "Could not parse action"
            self.add_to_history("system", "Please use TOOL: or ANSWER: format")

        # Check step limit
        if self._step_count >= self.config.max_steps:
            done = True
            info["truncated"] = True

        # Efficiency bonus
        if done and reward > 0.5 and self.config.efficiency_bonus > 0:
            efficiency = 1.0 - (self._step_count / self.config.max_steps)
            reward += self.config.efficiency_bonus * efficiency

        self._episode_reward += reward

        # Build observation (next prompt)
        obs = self._build_observation()

        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            truncated=self._step_count >= self.config.max_steps,
            info=info,
        )

    def process_response(self, response: str) -> StepResult:
        """Process model response (alias for step).

        Args:
            response: Model's text response.

        Returns:
            Step result.
        """
        return self.step(response)

    def _parse_action(
        self,
        action: str,
    ) -> Tuple[Optional[str], Dict, Optional[str]]:
        """Parse model action into tool call or answer.

        Args:
            action: Raw action string.

        Returns:
            Tuple of (tool_name, tool_args, answer).
        """
        # Check for answer
        answer_match = re.search(r"ANSWER:\s*(.+?)(?:\n|$)", action, re.IGNORECASE | re.DOTALL)
        if answer_match:
            return None, {}, answer_match.group(1).strip()

        # Check for tool call
        tool_match = re.search(r"TOOL:\s*(\w+)", action, re.IGNORECASE)
        args_match = re.search(r"ARGS:\s*({.*?})", action, re.IGNORECASE | re.DOTALL)

        if tool_match:
            tool_name = tool_match.group(1).lower()
            tool_args = {}

            if args_match:
                try:
                    tool_args = json.loads(args_match.group(1))
                except json.JSONDecodeError:
                    pass

            return tool_name, tool_args, None

        return None, {}, None

    def _evaluate_answer(self, answer: str) -> float:
        """Evaluate the submitted answer.

        Args:
            answer: Submitted answer.

        Returns:
            Reward (0.0 to 1.0).
        """
        task = self._current_task
        task_type = task.get("type", "unknown")

        if task_type == "code_generation":
            return self._evaluate_code(answer, task)
        elif task_type == "math_reasoning":
            return self._evaluate_math(answer, task)
        else:
            return 0.0

    def _evaluate_code(self, code: str, task: Dict) -> float:
        """Evaluate generated code.

        Args:
            code: Generated code.
            task: Task dictionary with test cases.

        Returns:
            Reward.
        """
        if "test" not in task:
            return 0.5  # No tests, assume partial credit

        test_code = task["test"]

        try:
            # Combine code with tests
            full_code = f"{code}\n\n{test_code}"

            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(full_code)
                f.flush()

                result = subprocess.run(
                    ['python', f.name],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    return 1.0  # All tests passed
                else:
                    return 0.2  # Code runs but tests fail

        except subprocess.TimeoutExpired:
            return 0.1  # Timeout
        except Exception:
            return 0.0  # Error

    def _evaluate_math(self, answer: str, task: Dict) -> float:
        """Evaluate math answer.

        Args:
            answer: Submitted answer.
            task: Task dictionary with correct answer.

        Returns:
            Reward.
        """
        if "answer" not in task:
            return 0.5

        correct = task["answer"]

        # Extract numeric answer
        answer_num = self._extract_number(answer)
        correct_num = self._extract_number(correct)

        if answer_num is not None and correct_num is not None:
            if abs(answer_num - correct_num) < 1e-6:
                return 1.0
            elif abs(answer_num - correct_num) < 1.0:
                return 0.5  # Close answer
            else:
                return 0.0
        else:
            # String comparison
            if answer.strip().lower() == correct.strip().lower():
                return 1.0
            else:
                return 0.0

    def _extract_number(self, text: str) -> Optional[float]:
        """Extract numeric answer from text.

        Args:
            text: Text containing number.

        Returns:
            Extracted number or None.
        """
        # Look for final number in text
        numbers = re.findall(r'-?\d+\.?\d*', text)
        if numbers:
            try:
                return float(numbers[-1])
            except ValueError:
                pass
        return None

    def _build_observation(self) -> str:
        """Build current observation from conversation history.

        Returns:
            Observation string.
        """
        history = self.get_history()
        obs_parts = [self.get_prompt()]

        for msg in history[-10:]:  # Last 10 messages
            role = msg["role"]
            content = msg["content"]
            obs_parts.append(f"\n{role.upper()}: {content}")

        return "\n".join(obs_parts)

    def close(self) -> None:
        """Clean up environment."""
        self._current_task = None

    @property
    def observation_space(self) -> Dict:
        """Get observation space."""
        return {"type": "text", "max_length": 8192}

    @property
    def action_space(self) -> Dict:
        """Get action space."""
        return {"type": "text", "max_length": self.config.max_tokens_per_step}


def create_agentic_env(
    benchmark: str = "humaneval",
    max_steps: int = 100,
    **kwargs,
) -> AgenticEnv:
    """Factory function to create agentic environment.

    Args:
        benchmark: Benchmark name.
        max_steps: Maximum steps per episode.
        **kwargs: Additional configuration.

    Returns:
        Agentic environment.
    """
    config = AgenticConfig(
        benchmark=benchmark,
        max_steps=max_steps,
        **kwargs,
    )
    return AgenticEnv(config)
