"""Tools for Evaluator Agent."""

import json
import os
from langchain_core.tools import tool


@tool
def read_interview_log(file_path: str = "interview_log.json") -> dict:
    """Read and parse the interview log JSON file.
    
    Args:
        file_path: Path to the interview log file. Defaults to "interview_log.json" in the current directory.
    
    Returns:
        A dictionary containing the interview log data with:
        - user_id: Candidate identifier
        - inputs: CV and JD text
        - analysis_result: Missing skills, strong points, focus areas
        - interview_session: List of interviewer/candidate exchanges
        - status: Current evaluation status
    """
    try:
        # Get the directory of this script
        base_dir = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(base_dir, file_path)
        
        with open(full_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return data
    except FileNotFoundError:
        return {"error": f"File not found: {file_path}"}
    except json.JSONDecodeError as e:
        return {"error": f"Invalid JSON format: {str(e)}"}
    except Exception as e:
        return {"error": f"Error reading file: {str(e)}"}
