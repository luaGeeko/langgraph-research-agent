from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchRun
from langchain_core.tools import tool

""" This module builds the Researcher Agent equipped with all required tools - Arxviz and DuckDuckGO """

# the tools that will be needed by our researcher agent
arxiv_tool = ArxivQueryRun()
duckgo_tool = DuckDuckGoSearchRun()

@tool
def search_for_academic_papers(query: str) -> str:
    """ this tool uses ArXviz for finding the user asked academic papers and accordingly a input should be provided in the qquery

    Args:
        query (str): query provided 

    Returns:
        str: results from the tool
    """
    try:
        return arxiv_tool.run(query)
    except Exception as err:
        return f"error searching ArXiv: {str(err)}"
    
@tool
def search_the_web(query: str) -> str:
    """ this tool allows the agent to search the web for further information when needed

    Args:
        query (str): query provided

    Returns:
        str: results from the tool
    """
    try:
        return duckgo_tool.run(query)
    except Exception as err:
        return f"error searching the web for the query: {str(err)}"
        

# all tools used by our Researcher agent
agent_tools = [search_for_academic_papers, search_the_web]