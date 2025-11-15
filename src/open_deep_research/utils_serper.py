"""Utility functions and helpers for the Deep Research agent - Extended with Search and Visit tools."""

import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Annotated, List, Literal, Optional, Union

import aiohttp
import http.client
import requests
import tiktoken
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool

from .configuration import Configuration
from .state import Summary

##########################
# Web Search Tool (Serper-based)
##########################

SERPER_SEARCH_DESCRIPTION = (
    "A web search engine optimized for comprehensive, accurate results using Google Serper API. "
    "Useful for when you need to answer questions about current events or find specific information. "
    "Supports batched searches with multiple queries."
)

@tool(description=SERPER_SEARCH_DESCRIPTION)
async def serper_search_structured_output(
    queries: List[str],
    config: RunnableConfig = None
) -> str:
    """Fetch search results from Google using Serper API.

    Args:
        queries: List of search queries to execute
        config: Runtime configuration for API keys and settings

    Returns:
        Formatted string containing search results with titles, URLs, snippets, and sources
    """
    # Step 1: Execute search queries asynchronously
    search_results = await serper_search_async(queries, config=config)

    # Step 2: Deduplicate results by URL to avoid processing the same content multiple times
    unique_results = {}
    for response in search_results:
        for result in response['results']:
            url = result['url']
            if url not in unique_results:
                unique_results[url] = {**result, "query": response['query']}

    # Step 3: Format the results
    if not unique_results:
        return "No valid search results found. Please try different search queries."

    formatted_output = "Search results:\n\n"
    for idx, (url, result) in enumerate(unique_results.items(), start=1):
        formatted_output += f"\n\n--- SOURCE {idx}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n"
        if result.get('date'):
            formatted_output += f"Date published: {result['date']}\n"
        if result.get('source'):
            formatted_output += f"Source: {result['source']}\n"
        formatted_output += f"\nSnippet:\n{result.get('snippet', '')}\n"
        formatted_output += "\n" + "-" * 80 + "\n"

    return formatted_output.strip()


@tool(description=SERPER_SEARCH_DESCRIPTION)
async def serper_search_url_output(
    queries: List[str],
    config: RunnableConfig = None
) -> List[str]:
    """Fetch search results from Google using Serper API and return only URLs.

    Args:
        queries: List of search queries to execute
        config: Runtime configuration for API keys and settings

    Returns:
        List of unique URLs from search results
    """
    # Step 1: Execute search queries asynchronously
    search_results = await serper_search_async(queries, config=config)

    # Step 2: Deduplicate results by URL
    unique_urls = []
    seen_urls = set()
    for response in search_results:
        for result in response['results']:
            url = result['url']
            if url not in seen_urls:
                unique_urls.append(url)
                seen_urls.add(url)

    return unique_urls


async def serper_search_async(
    search_queries: List[str],
    config: RunnableConfig = None
) -> List[dict]:
    """Execute multiple Google search queries asynchronously using Serper API.

    Args:
        search_queries: List of search query strings to execute
        config: Runtime configuration for API key access

    Returns:
        List of search result dictionaries from Serper API
    """
    serper_api_key = get_serper_api_key(config)

    # Create search tasks for parallel execution
    search_tasks = [
        serper_single_search(query, serper_api_key)
        for query in search_queries
    ]

    # Execute all search queries in parallel and return results
    search_results = await asyncio.gather(*search_tasks)
    return search_results


async def serper_single_search(query: str, api_key: str) -> dict:
    """Execute a single Google search using Serper API.

    Args:
        query: Search query string
        api_key: Serper API key

    Returns:
        Dictionary containing query and list of search results
    """
    def contains_chinese_basic(text: str) -> bool:
        """Check if text contains Chinese characters."""
        return any('\u4E00' <= char <= '\u9FFF' for char in text)

    # Prepare request payload based on query language
    if contains_chinese_basic(query):
        payload = {
            "q": query,
            "location": "China",
            "gl": "cn",
            "hl": "zh-cn"
        }
    else:
        payload = {
            "q": query,
            "location": "United States",
            "gl": "us",
            "hl": "en"
        }

    headers = {
        'X-API-KEY': api_key,
        'Content-Type': 'application/json'
    }

    # Retry logic for API calls
    max_retries = 5
    for attempt in range(max_retries):
        try:
            # Use aiohttp for async HTTP requests
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://google.serper.dev/search",
                    json=payload,
                    headers=headers,
                    timeout=30
                ) as response:
                    if response.status == 200:
                        results = await response.json()
                        break
                    else:
                        raise Exception(f"Serper API returned status {response.status}")
        except Exception as e:
            logging.warning(f"Serper search attempt {attempt + 1} failed: {e}")
            if attempt == max_retries - 1:
                return f"Google search timeout for query '{query}'. Please try again later."
            await asyncio.sleep(0.5)

    # Parse and structure results
    try:
        if "organic" not in results:
            logging.warning(f"No results found for query: '{query}'")
            return {"query": query, "results": []}

        structured_results = []
        for page in results.get("organic", []):
            result_item = {
                "title": page.get("title", ""),
                "url": page.get("link", ""),
                "snippet": page.get("snippet", "").replace("Your browser can't play this video.", ""),
                "date": page.get("date", ""),
                "source": page.get("source", "")
            }
            structured_results.append(result_item)

        return {"query": query, "results": structured_results}

    except Exception as e:
        logging.error(f"Error parsing Serper results: {e}")
        return {"query": query, "results": []}


##########################
# Web Visit Tool (Jina-based)
##########################

JINA_VISIT_DESCRIPTION = (
    "Visit and extract relevant information from webpage(s). "
    "Retrieves webpage content and summarizes it based on a specific goal. "
    "Supports visiting multiple URLs in a single call."
)

@tool(description=JINA_VISIT_DESCRIPTION)
async def jina_visit(
    urls: Union[str, List[str]],
    goal: str,
    config: RunnableConfig = None
) -> str:
    """Visit webpage(s) and extract relevant information based on a goal.

    Args:
        urls: Single URL string or list of URLs to visit
        goal: The goal/purpose for visiting the webpage(s)
        config: Runtime configuration for API keys and model settings

    Returns:
        Formatted string containing extracted evidence and summary from the webpage(s)
    """
    # Normalize input to list
    url_list = [urls] if isinstance(urls, str) else urls

    # Step 1: Execute webpage visits asynchronously
    visit_results = await jina_visit_async(url_list, goal, config=config)

    # Step 2: Format the results
    if not visit_results:
        return "No valid webpage content found. Please check the URLs."

    formatted_output = ""
    for result in visit_results:
        formatted_output += result + "\n=======\n"

    return formatted_output.strip()


async def jina_visit_async(
    urls: List[str],
    goal: str,
    config: RunnableConfig = None
) -> List[str]:
    """Execute multiple webpage visits asynchronously using Jina API.

    Args:
        urls: List of URLs to visit
        goal: The goal/purpose for visiting the webpages
        config: Runtime configuration for API key and model access

    Returns:
        List of formatted webpage summaries
    """
    jina_api_key = get_jina_api_key(config)

    # Create visit tasks for parallel execution
    visit_tasks = [
        jina_single_visit(url, goal, jina_api_key, config)
        for url in urls
    ]

    # Execute all visits in parallel with timeout protection
    start_time = time.time()
    visit_results = []

    for url, task in zip(urls, visit_tasks):
        # Check global timeout (15 minutes)
        if time.time() - start_time > 900:
            visit_results.append(create_error_response(url, goal, "Timeout"))
        else:
            try:
                result = await task
                visit_results.append(result)
            except Exception as e:
                logging.error(f"Error visiting {url}: {e}")
                visit_results.append(create_error_response(url, goal, str(e)))

    return visit_results


async def jina_single_visit(
    url: str,
    goal: str,
    jina_api_key: str,
    config: RunnableConfig
) -> str:
    """Visit a single webpage using Jina API and extract relevant information.

    Args:
        url: URL to visit
        goal: The goal/purpose for visiting the webpage
        jina_api_key: Jina API key
        config: Runtime configuration for model access

    Returns:
        Formatted webpage summary with evidence and summary sections
    """
    # Step 1: Fetch webpage content using Jina
    webpage_content = await fetch_webpage_jina(url, jina_api_key)

    if not webpage_content or webpage_content.startswith("[visit] Failed"):
        return create_error_response(url, goal, "Failed to fetch webpage")

    # Step 2: Truncate content to token limit
    webpage_content = truncate_to_tokens(webpage_content, max_tokens=95000)

    # Step 3: Extract relevant information using LLM
    configurable = Configuration.from_runnable_config(config)
    extraction_result = await extract_webpage_info(
        webpage_content,
        goal,
        configurable,
        config
    )

    # Step 4: Format the output
    if extraction_result and "evidence" in extraction_result and "summary" in extraction_result:
        useful_information = (
            f"The useful information in {url} for user goal '{goal}' as follows:\n\n"
            f"Evidence in page:\n{extraction_result['evidence']}\n\n"
            f"Summary:\n{extraction_result['summary']}\n"
        )
    else:
        useful_information = create_error_response(url, goal, "Extraction failed")

    return useful_information


async def fetch_webpage_jina(url: str, api_key: str, max_retries: int = 3) -> str:
    """Fetch webpage content using Jina Reader API.

    Args:
        url: URL to fetch
        api_key: Jina API key
        max_retries: Maximum number of retry attempts

    Returns:
        Webpage content as string or error message
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    timeout = 50

    for attempt in range(max_retries):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"https://r.jina.ai/{url}",
                    headers=headers,
                    timeout=timeout
                ) as response:
                    if response.status == 200:
                        content = await response.text()
                        if content and not content.startswith("[visit]"):
                            return content
                    else:
                        logging.warning(f"Jina API returned status {response.status} for url {url}")
        except Exception as e:
            logging.warning(f"Jina fetch url {url}, attempt {attempt + 1} failed: {e}")
            await asyncio.sleep(0.5)

    return "[visit] Failed to read page."


async def extract_webpage_info(
    webpage_content: str,
    goal: str,
    configurable: Configuration,
    config: RunnableConfig,
    max_retries: int = 3
) -> Optional[dict]:
    """Extract relevant information from webpage content using LLM.

    Args:
        webpage_content: Raw webpage content
        goal: The goal/purpose for extraction
        configurable: Configuration object
        config: Runtime configuration
        max_retries: Maximum number of retry attempts

    Returns:
        Dictionary with 'evidence' and 'summary' keys, or None if failed
    """
    # Create extraction prompt
    extraction_prompt = WEBPAGE_EXTRACTOR_PROMPT.format(
        webpage_content=webpage_content,
        goal=goal
    )

    # Initialize model for extraction
    model_api_key = get_api_key_for_model(configurable.summarization_model, config)

    # Use the summarization model for extraction
    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=model_api_key,
            base_url=os.environ.get("API_BASE", "https://api.openai.com/v1")
        )

        model_name = configurable.summarization_model.replace("openai:", "")

        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": extraction_prompt}],
                    temperature=0.7
                )

                content = response.choices[0].message.content
                if content:
                    # Try to parse JSON
                    content = content.replace("```json", "").replace("```", "").strip()
                    # Extract JSON from string
                    left = content.find('{')
                    right = content.rfind('}')
                    if left != -1 and right != -1 and left <= right:
                        content = content[left:right+1]

                    result = json.loads(content)
                    return result

            except Exception as e:
                logging.warning(f"Extraction attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    return None
                await asyncio.sleep(0.5)

    except Exception as e:
        logging.error(f"Failed to initialize extraction model: {e}")
        return None

    return None


def truncate_to_tokens(text: str, max_tokens: int = 95000) -> str:
    """Truncate text to a maximum number of tokens.

    Args:
        text: Text to truncate
        max_tokens: Maximum number of tokens

    Returns:
        Truncated text
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)

    if len(tokens) <= max_tokens:
        return text

    truncated_tokens = tokens[:max_tokens]
    return encoding.decode(truncated_tokens)


def create_error_response(url: str, goal: str, error_msg: str) -> str:
    """Create a formatted error response for webpage visit failures.

    Args:
        url: URL that failed
        goal: The goal/purpose for the visit
        error_msg: Error message

    Returns:
        Formatted error response string
    """
    return (
        f"The useful information in {url} for user goal '{goal}' as follows:\n\n"
        f"Evidence in page:\n"
        f"The provided webpage content could not be accessed. Error: {error_msg}\n\n"
        f"Summary:\n"
        f"The webpage content could not be processed, and therefore, no information is available.\n"
    )


##########################
# Prompts
##########################

WEBPAGE_EXTRACTOR_PROMPT = """You are an expert at extracting relevant information from web pages.

You will be given:
1. The content of a webpage
2. A specific goal describing what information to extract

Your task is to:
1. Locate the specific sections/data directly related to the goal within the webpage content
2. Extract the most relevant information - never miss any important information
3. Output the full original context as far as possible (can be more than three paragraphs)
4. Organize the information into a concise summary with logical flow

Webpage Content:
{webpage_content}

Goal:
{goal}

Please respond in JSON format with the following structure:
{{
    "rational": "Explain which sections of the webpage are most relevant to the goal",
    "evidence": "Extract the most relevant information from the content. Include full original context. This should be comprehensive and detailed.",
    "summary": "Organize the evidence into a concise paragraph with logical flow, prioritizing clarity and judging the contribution of the information to the goal"
}}

Make sure your response is valid JSON."""


##########################
# API Key Helpers
##########################

def get_serper_api_key(config: RunnableConfig) -> str:
    """Get Serper API key from environment or config.

    Args:
        config: Runtime configuration

    Returns:
        Serper API key
    """
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")

    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if api_keys:
            return api_keys.get("SERPER_API_KEY", "")

    return os.environ.get("SERPER_API_KEY", "")


def get_jina_api_key(config: RunnableConfig) -> str:
    """Get Jina API key from environment or config.

    Args:
        config: Runtime configuration

    Returns:
        Jina API key
    """
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")

    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if api_keys:
            return api_keys.get("JINA_API_KEY", "")

    return os.environ.get("JINA_API_KEY", "")


def get_api_key_for_model(model_name: str, config: RunnableConfig) -> str:
    """Get API key for a specific model from environment or config.

    Args:
        model_name: Model name string
        config: Runtime configuration

    Returns:
        API key for the specified model
    """
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    model_name = model_name.lower()

    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return ""
        if model_name.startswith("openai:"):
            return api_keys.get("OPENAI_API_KEY", "")
        elif model_name.startswith("anthropic:"):
            return api_keys.get("ANTHROPIC_API_KEY", "")
        elif model_name.startswith("google"):
            return api_keys.get("GOOGLE_API_KEY", "")
        return ""
    else:
        if model_name.startswith("openai:"):
            return os.getenv("OPENAI_API_KEY", "")
        elif model_name.startswith("anthropic:"):
            return os.getenv("ANTHROPIC_API_KEY", "")
        elif model_name.startswith("google"):
            return os.getenv("GOOGLE_API_KEY", "")
        return ""
