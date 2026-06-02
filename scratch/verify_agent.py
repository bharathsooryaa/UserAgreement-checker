import os
import sys

# Add project root to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools import get_llm
from agent.executor import get_tos_agent_executor

def main():
    print("=== TOS Guardian Agent Verification ===")
    
    # 1. Initialize LLM
    print("\n[1] Resolving LLM configuration (Gemini -> LM Studio)...")
    try:
        llm = get_llm()
        print(f"LLM loaded successfully: {llm.__class__.__name__}")
        
        # Test a simple prompt
        print("\n[2] Testing connection to LLM...")
        res = llm.invoke("Hi! Are you ready to act as a TOS Guardian consumer advocate? Respond with a single short sentence.")
        res_text = "".join([chunk.get("text", "") if isinstance(chunk, dict) else str(chunk) for chunk in res.content]) if isinstance(res.content, list) else str(res.content)
        print(f"LLM Response: '{res_text.strip()}'")
        
        # 2. Test Agent Executor instantiation
        print("\n[3] Building Agent Executor...")
        agent = get_tos_agent_executor()
        print("Agent Executor built successfully.")
        
        # Test agent invocation
        print("\n[4] Testing Agent invocation...")
        inputs = {"messages": [{"role": "user", "content": "Briefly introduce yourself in one sentence."}]}
        res = agent.invoke(inputs)
        final_msg = res['messages'][-1].content
        final_text = "".join([chunk.get("text", "") if isinstance(chunk, dict) else str(chunk) for chunk in final_msg]) if isinstance(final_msg, list) else str(final_msg)
        print(f"Agent Final Message: '{final_text.strip()}'")
        
    except Exception as e:
        print(f"\n[!] Verification Failed with error: {e}")
        print("Please check your .env settings (GEMINI_API_KEY) or make sure your local LM Studio endpoint is active.")
        
    print("\n=== Verification Completed ===")

if __name__ == "__main__":
    main()
