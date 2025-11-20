from re import search
from typing import List, TypedDict, Optional
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.utilities import ArxivAPIWrapper
from langgraph.checkpoint.redis import RedisSaver
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END
import json
from langchain_core.documents import Document
import arxiv
import os
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
import uuid


load_dotenv()
TAVILY = os.getenv("TAVILY_API_KEY")

class ResearchState(TypedDict):
    project_id: str  # id luu lai project
    initial_query: str # yeu cau tu user
    current_task: str # task dang thuc thi
    search_query: List[str] # cac tu khoa tim kiem da/se thuc thi
    documents: List[dict] # list cac paper/docs da tim thay (source, url, content_chunk)
    summaries: List[str]
    analysis_results: Optional[dict] # ket qua tu python tools (dataframe, plots)
    draft_report: str # ban nhap bao cao
    error_log: List[str] # ghi lai loi de debug
    source: str # arxiv, tavily_web, wiki
    
llm = ChatOllama(model="mistral:7b", temperature=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = Chroma(
    collection_name="research_papers",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)
retriever = vectorstore.as_retriever()


def tavily_search_node(state: ResearchState) -> ResearchState:
    print("--- TAVILY WEB SEARCH ---")
    tool = TavilySearch(max_results=3)
    queries = state.get('search_query', [])
    project_id = state.get("project_id", "unknown")
    
    docs_to_save = []
    for query in queries:
        print(f"   -> Searching Tavily: {query}")
        try:
            results = tool.invoke(query) 
            
            # Trường hợp 1: Kết quả là chuỗi JSON, cần parse
            if isinstance(results, str):
                try:
                    results = json.loads(results)
                except json.JSONDecodeError:
                    # Nếu không phải JSON, có thể là thông báo lỗi raw text
                    print(f"   ⚠️ Tavily trả về chuỗi (không phải JSON): {results}")
                    continue

            # Trường hợp 2: Kết quả là Dict (có thể là lỗi hoặc kết quả đơn)
            if isinstance(results, dict):
                # Nếu là dict lỗi
                if "error" in results:
                    print(f"   ⚠️ Lỗi từ Tavily API: {results['error']}")
                    continue
                # Nếu là dict chứa list kết quả (tùy version)
                if "results" in results:
                    results = results["results"]
                else:
                    # Gói vào list để xử lý đồng nhất
                    results = [results]
            
            # Đảm bảo results là List trước khi lặp
            if isinstance(results, list):
                for res in results:
                    # Kiểm tra kỹ xem item có phải dict và có key 'content' không
                    if isinstance(res, dict) and 'content' in res and 'url' in res:
                        doc = Document(
                            page_content=res['content'],
                            metadata={"source": "web", "url": res['url'], "title": query, "project_id": project_id}
                        )
                        docs_to_save.append(doc)
                    else:
                        print(f"   ⚠️ Item không đúng định dạng: {res}")
            else:
                print(f"   ⚠️ Kết quả không phải List: {type(results)}")

        except Exception as e:
            print(f"   ❌ Lỗi xử lý query '{query}': {e}")

    # Lưu vào ChromaDB
    if docs_to_save:
        vectorstore.add_documents(docs_to_save)
        print(f"✅ Đã lưu {len(docs_to_save)} kết quả từ Web.")
        
    return {"documents": [d.metadata for d in docs_to_save]}
        


def planner_node(state: ResearchState) -> ResearchState:
    print(f"--- PLANNER & ROUTER: {state['initial_query']} ---")
    
    # 1. Tạo Prompt để LLM trả về JSON có cả "source" và "queries"
    prompt = f"""
    Bạn là chuyên gia nghiên cứu. Hãy phân tích câu hỏi: '{state['initial_query']}'.
    
    Nhiệm vụ 1: Xác định nguồn dữ liệu tốt nhất (chọn 1 trong 2):
    - "arxiv": Nếu là câu hỏi về nghiên cứu khoa học, thuật toán, AI paper.
    
    - "web": Các câu hỏi còn lại (tin tức, sự kiện, review, công ty...).
    
    Nhiệm vụ 2: Tạo 3 từ khóa tìm kiếm tối ưu.
    
    Yêu cầu: Trả về định dạng JSON CHUẨN (không giải thích thêm):
    {{
        "source": "arxiv" hoặc "web" hoặc "wiki",
        "queries": ["keyword 1", "keyword 2", "keyword 3"]
    }}
    """

    
    # 2. Gọi LLM
    response = llm.invoke([HumanMessage(content=prompt)])
    
    # 3. Xử lý kết quả từ LLM để tạo ra biến json_data
    try:
        # Làm sạch chuỗi json (vì LLM hay thêm ```json ở đầu)
        content = response.content.replace("```json", "").replace("```", "").strip()
        start_idx = content.find("{")
        end_idx = content.rfind("}") + 1
        clean_json = content[start_idx:end_idx]
        
        # --- ĐÂY LÀ NƠI json_data ĐƯỢC TẠO RA ---
        json_data = json.loads(clean_json) 
        
        print(f"   -> Nguồn chọn: {json_data.get('source')}")
        print(f"   -> Từ khóa: {json_data.get('queries')}")

    except Exception as e:
        print(f"   ❌ Lỗi parse JSON: {e}. Dùng mặc định là Web Search.")
        # Fallback nếu LLM bị lỗi, json_data vẫn phải được định nghĩa
        json_data = {
            "source": "web",
            "queries": [state['initial_query']]
        }

    # 4. Trả về State mới (Cập nhật từ json_data vào State)
    return {
        "source": json_data.get("source", "web"), # Lấy từ biến cục bộ json_data
        "search_query": json_data.get("queries", []),
        "current_task": "routing"
    }

def route_source(state: ResearchState):
    source = state.get("source", "web")
    
    if source == "arxiv":
        return "arxiv_search"
    else:
        return "web_search"

def search_arxiv_and_save(queries: List[str], project_id: str, max_results=3):
    """
    Tìm kiếm trên Arxiv, tạo Document và lưu thẳng vào ChromaDB.
    Trả về danh sách metadata để cập nhật vào State.
    """
    client = arxiv.Client(
        page_size=5,         # Quan trọng: Chỉ tải 5 bài mỗi lần request để tránh timeout
        delay_seconds=3,     # Chờ 3s giữa các lần gọi để không bị chặn
        num_retries=3        # Thử lại tối đa 3 lần
    )
    docs_to_save = []
    save_metadata = []
    print(f"🔍 Đang tìm kiếm trên Arxiv cho project: {project_id}...")
    for query in queries:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        for result in client.results(search):
            page_content= f"TITLE: {result.title}\n\nABSTRACT: {result.summary}"
            metadata = {
                "source": "arxiv",
                "title": result.title,
                "url": result.entry_id,
                "published_date": str(result.published),
                "project_id": project_id, # Quan trọng để phân biệt các dự án nghiên cứu
                "query_used": query
            }
            doc = Document(page_content=page_content, metadata=metadata)
            docs_to_save.append(doc)
            
            # Lưu metadata rút gọn để hiển thị hoặc debug
            save_metadata.append({
                "title": result.title,
                "url": result.entry_id
            })
    if docs_to_save:
        # Dùng add_documents để tự động embedding và lưu
        vectorstore.add_documents(docs_to_save)
        print(f"✅ Đã lưu {len(docs_to_save)} tài liệu vào ChromaDB.")
    else:
        print("⚠️ Không tìm thấy tài liệu nào.")

    return save_metadata

# Giả định class ResearchState đã được định nghĩa như bạn mô tả
def searcher_node(state: ResearchState) -> ResearchState:
    print("--- SEARCHER NODE ---")
    
    # 1. Lấy thông tin từ State
    project_id = state.get("project_id", "default_project")
    queries = state.get("search_query", [])
    
    # Nếu không có query nào thì bỏ qua
    if not queries:
        return {"error_log": ["No search queries provided in searcher_node"]}

    # 2. Gọi Tool tìm kiếm và lưu DB
    try:
        # Hàm này vừa tìm, vừa embed, vừa lưu vào Chroma
        found_docs_metadata = search_arxiv_and_save(
            queries=queries, 
            project_id=project_id, 
            max_results=3 # Mỗi query lấy 3 bài báo
        )
        
        # 3. Cập nhật State
        # Ta chỉ lưu metadata vào State (Redis), còn nội dung dài nằm trong ChromaDB
        return {
            "current_task": "summarizing", # Chuyển trạng thái tiếp theo
            "documents": found_docs_metadata,
            "error_log": [] 
        }
        
    except Exception as e:
        return {
            "error_log": [f"Error in searcher_node: {str(e)}"]
        }

def summarizer_node(state: ResearchState) -> ResearchState:
    print("\n📝 SUMMARIZER: Đang tổng hợp thông tin từ ChromaDB...")
    
    project_id = state.get("project_id")
    initial_query = state.get("initial_query")
    
    relevant_docs = vectorstore.similarity_search(
        query=initial_query,
        k=5,
        filter={"project_id":project_id}
    )
    if not relevant_docs:
        return {"error_log": ["Không tìm thấy tài liệu trong ChromaDB để tóm tắt"]}
    
    context_text = "\n\n---\n\n".join([
        f"Nguồn: {doc.metadata.get('title')}\nNội dung: {doc.page_content}" 
        for doc in relevant_docs
    ])
    prompt = f"""
    Bạn là trợ lý nghiên cứu. Dựa trên các tài liệu tham khảo dưới đây, hãy viết một bản tóm tắt chi tiết trả lời cho câu hỏi: "{initial_query}".
    
    TÀI LIỆU THAM KHẢO:
    {context_text}
    
    YÊU CẦU:
    - Tổng hợp các ý chính.
    - Trích dẫn nguồn (tên bài báo) nếu có thể.
    - Viết bằng tiếng Việt.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return {
        "current_task": "reporting",
        "summaries": [response.content] # Lưu tóm tắt vào list
    }
    

def reporter_node (state: ResearchState) -> ResearchState:
    print("\n📢 REPORTER: Đang viết báo cáo cuối cùng...")
    summaries = "\n".join(state.get("summaries", []))
    initial_query = state.get("initial_query")
    
    if not summaries:
        return {"draft_report": "Không có dữ liệu để viết báo cáo."}
    prompt = f"""
    Dựa trên các ghi chú nghiên cứu sau đây, hãy viết một Báo Cáo Nghiên Cứu hoàn chỉnh về chủ đề: "{initial_query}".
    
    GHI CHÚ:
    {summaries}
    
    CẤU TRÚC BÁO CÁO (Định dạng Markdown):
    # [Tiêu đề Báo Cáo]
    ## 1. Giới thiệu
    ## 2. Các điểm chính (Key Findings)
    ## 3. Kết luận & Hướng nghiên cứu tiếp theo
    
    Hãy viết giọng văn chuyên nghiệp, học thuật.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return {
        "current_task": "done",
        "draft_report": response.content
    }

def build_graph():
    workflow = StateGraph(ResearchState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("arxiv_search", searcher_node)
    workflow.add_node("web_search", tavily_search_node)
    workflow.add_node("summarizer",summarizer_node)
    workflow.add_node("reporter",reporter_node)
    
    workflow.set_entry_point("planner")
    
    workflow.add_conditional_edges(
    "planner",          # Từ node Planner
    route_source,       # Chạy hàm này để quyết định
    {                   # Map kết quả trả về của hàm với tên Node thực tế
        "arxiv_search": "arxiv_search",
        "web_search": "web_search"
    }
)
    
    workflow.add_edge("arxiv_search", "summarizer")
    workflow.add_edge("web_search", "summarizer")
    workflow.add_edge("summarizer", "reporter")
    workflow.add_edge("reporter", END)
    
    return workflow

if __name__ == "__main__":
    redis_url = "redis://localhost:6379"
    unique_id = f"run_{uuid.uuid4().hex[:6]}"
    # Dùng from_conn_string
    with RedisSaver.from_conn_string(redis_url) as checkpointer:
        
        checkpointer.setup() 

        workflow = build_graph()
        app = workflow.compile(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": "demo_research_03"}} # Đổi ID mới test cho sạch

        input_state = {
            "project_id": unique_id,
            "initial_query": "Thành phố nào là thủ đô của Việt Nam", 
            "search_query": [],
            "documents": [],
            "summaries": [],
            "error_log": []
        }

        print("🚀 Bắt đầu quy trình nghiên cứu...")
        final_state = None
        for event in app.stream(input_state, config=config):
            for node_name, state_update in event.items():
                print(f"--- Đã xong node: {node_name} ---")
                final_state = state_update
                # --- THÊM ĐOẠN NÀY ĐỂ CHECK KẾT QUẢ SEARCHER ---
                if node_name in ["arxiv_search", "web_search"]:
                    docs = state_update.get("documents", [])
                    if docs:
                        print(f"✅ TÌM THẤY {len(docs)} TÀI LIỆU:")
                        for d in docs:
                            print(f"   - [{d['title']}]({d['url']})")
                    else:
                        print("❌ KHÔNG tìm thấy tài liệu nào (Danh sách rỗng).")
        if final_state and "draft_report" in final_state:
            print("\n" + "="*40)
            print("📄 BÁO CÁO NGHIÊN CỨU")
            print("="*40)
            print(final_state["draft_report"])
            
            # Tùy chọn: Lưu ra file .md
            with open("report.md", "w", encoding="utf-8") as f:
                f.write(final_state["draft_report"])
            print("\n✅ Đã lưu báo cáo vào file 'report.md'")
        
