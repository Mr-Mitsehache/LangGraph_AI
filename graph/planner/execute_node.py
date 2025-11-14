from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from ..nodes import llm_model, call_llm_with_messages

def execute_node(state):
    plan = state["plan"]
    step_i = state["current_step"]

    current_task = plan[step_i]

    messages = [
        SystemMessage(content=(
            "คุณคือตัวประมวลผลขั้นตอน (step executor). "
            "ทำเฉพาะขั้นตอนที่ได้รับเท่านั้น ห้ามทำงานเกินขอบเขต."
        )),
        HumanMessage(content=f"ทำงานขั้นตอนนี้: {current_task}")
    ]

    ai = llm_model.invoke("\n".join(m.content for m in messages))

    return {
        "step_result": ai.content,
        "current_step": step_i + 1,
        "all_results": state["all_results"] + [ai.content],
        "messages": state["messages"],
    }
