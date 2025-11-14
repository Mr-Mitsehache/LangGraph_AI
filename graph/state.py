from typing import List, TypedDict, NotRequired
from langchain_core.messages import BaseMessage

class GraphState(TypedDict, total=False):
    messages: List[BaseMessage]
    route: str
    tool_result: str

     # --- Phase 3 (RAG)
    rag_context: NotRequired[str]

    # --- Phase 4 (Planner)
    plan: NotRequired[List[str]]    # รายการงานย่อยที่ต้องทำ
    current_step: NotRequired[int]  # ตอนนี้ทำ step ไหนอยู่
    step_result: NotRequired[str]   # ผลลัพธ์ของแต่ละ step
    all_results: NotRequired[List[str]]  # เก็บผล step ทั้งหมด
