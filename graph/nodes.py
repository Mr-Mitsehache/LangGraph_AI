# graph\nodes.py
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI,  GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_community.vectorstores import FAISS


load_dotenv()

# เปลี่ยนชื่อไม่ให้ชนกัน
llm_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY")
)

def router(state):
    last_msg = state["messages"][-1].content.lower()

    # 1) ถ้ามีคำเกี่ยวกับคำนวณ → tool
    if any(x in last_msg for x in ["คำนวณ", "calculate", "sum", "บวก", "ลบ", "หาร", "multiply"]):
        route = "tool"

    # 2) ถ้ามีคำถามเกี่ยวกับข้อมูล / เอกสาร → rag
    elif any(x in last_msg for x in ["ข้อมูล", "อธิบาย", "สรุป", "เอกสาร", "document", "doc", "pdf", "คืออะไร", "เกี่ยวกับ"]):
        route = "rag"

    elif any(word in last_msg for word in ["เขียน", "บทความ", "รายงาน", "สรุป", "อธิบายแบบละเอียด", "แผน"]):
        route = "plan"

    # 3) อย่างอื่น → normal
    else:
        route = "normal"

    print("DEBUG Router says:", route)

    return {"route": route}



def tool_node(state):
    last_msg = state["messages"][-1].content

    allowed = "0123456789+-*/(). "
    safe_expr = "".join(c for c in last_msg if c in allowed)

    print("DEBUG safe_expr:", safe_expr)

    try:
        result = eval(safe_expr)
        output_text = f"ผลลัพธ์: {result}"
    except:
        output_text = "คำนวณไม่ได้ ตรวจสอบรูปแบบอีกครั้ง"

    print("DEBUG tool_result:", output_text)

    return {
        "tool_result": output_text,
        "messages": state["messages"]
    }


def llm_node(state):
    """LLM สำหรับข้อความทั่วไป"""
    messages = list(state["messages"])  # ← FIX สำคัญมากโคตร ๆ

    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [
            SystemMessage(
                content="คุณเป็นผู้ช่วย AI ที่ตอบอย่างฉลาด ชัดเจน และเป็นมิตร"
            )
        ] + messages

    prompt = "\n".join([m.content for m in messages])
    response = llm_model.invoke(prompt)

    return {
        "messages": messages + [AIMessage(content=response.content)]
    }



def llm_final(state):
    messages = list(state["messages"])

    tool_result = state.get("tool_result")

    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [
            SystemMessage(
                content="คุณเป็นผู้ช่วย AI ที่ตอบผู้ใช้อย่างชัดเจนและเป็นมิตร"
            )
        ] + messages

    if tool_result:
        messages = messages + [
            SystemMessage(content=f"ผลลัพธ์จากเครื่องมือ: {tool_result}")
        ]

    prompt = "\n".join([m.content for m in messages])

    response = llm_model.invoke(prompt)

    return {
        "messages": messages + [AIMessage(content=response.content)]
    }

# --- RAG: โหลด VectorStore เป็น retriever ---

def get_retriever():
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
    vectorstore = FAISS.load_local(
        "rag/index",
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})

retriever = get_retriever()

def call_llm_with_messages(messages: list[BaseMessage]) -> AIMessage:
    # รวม content ทั้งหมดเป็น prompt เดียว (แก้บั๊ก Gemini 2.5)
    prompt = "\n".join(m.content for m in messages)
    response = llm_model.invoke(prompt)
    return AIMessage(content=response.content)

def retrieve_node(state):
    """ดึงข้อความที่เกี่ยวข้องจาก VectorStore ตามคำถามล่าสุด"""
    messages = state["messages"]
    last_q = messages[-1].content

    docs = retriever.invoke(last_q)
    context_texts = []
    for d in docs:
        context_texts.append(d.page_content)

    rag_context = "\n\n---\n\n".join(context_texts)

    return {
        "rag_context": rag_context,
        "messages": messages
    }

def rag_llm_node(state):
    messages = list(state["messages"])
    rag_context = state.get("rag_context", "")

    # ใส่ system prompt ถ้ายังไม่มี
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [
            SystemMessage(
                content=(
                    "คุณเป็นผู้ช่วยที่ตอบจาก context ด้านล่างเท่านั้น "
                    "ถ้าไม่มีข้อมูลใน context ให้บอกตามตรงว่าไม่พบข้อมูล"
                )
            )
        ] + messages

    # แปะ context เป็น system message เพิ่ม
    if rag_context:
        messages = messages + [
            SystemMessage(
                content=f"ข้อมูลอ้างอิง:\n{rag_context}"
            )
        ]

    ai_msg = call_llm_with_messages(messages)

    return {
        "messages": messages + [ai_msg]
    }
