import os
from dotenv import load_dotenv

# 1. 환경 변수 로드 (최상단 배치)
load_dotenv()

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from tavily import TavilyClient


# 2. Tavily 클라이언트 초기화ㅊ
tavily_client = TavilyClient()

# tool 데코레이터: 일반 Python 함수를 LLM용 '도구'로 자동 변환
# 1. 메타데이터 자동 추출: 함수명(이름), Docstring(설명), 타입 힌트(JSON 스키마) 자동 생성
# 2. 브리지 역할: 모델(LLM)이 함수명과 설명을 읽고 "이 도구를 언제, 어떻게 써야 할지" 스스로 판단하게 함
@tool
def search(query: str) -> str:
    """
    인터넷 실시간 검색을 수행하는 도구입니다.
    최신 채용 정보, 시장 트렌드, 뉴스 데이터를 가져올 때 사용하세요.
    """
    print(f"🔍 [시스템] Tavily 검색 실행: {query}")
    # 검색 결과를 LLM이 이해하기 쉬운 문자열 형태로 정제하여 리턴
    response = tavily_client.search(query=query, max_results=5)
    results = response.get("results", [])
    
    if not results:
        return "검색 결과가 없습니다."

    return results
    
    # return "\n\n".join([
    #     f"제목: {r['title']}\n내용: {r['content']}\nURL: {r['url']}" 
    #     for r in results
    # ])

# 3. 최신 모델 설정
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 4. v1.0 통합 에이전트 생성
# 별도의 AgentExecutor 없이 이 자체가 실행 가능한 'Runnable' 객체입니다.
agent = create_agent(
    model=llm,
    tools=[search],
    system_prompt="""너는 전문 커리어 컨설턴트이자 리서치 전문가야. 
    사용자의 요청에 따라 검색 도구를 사용해 가장 정확하고 상세한 정보를 리스트업해줘."""
)

def main():
    print("🤖 [v1.0 표준] 에이전트 서비스 가동 중...")
    
    # 5. 실행 방식 (메시지 리스트 기반의 상태 전달)
    query = "LinkedIn에서 Langchain을 사용하여 현재 채용중인 한국 서울 지역의 AI 엔지니어 채용 공고 3개를 검색하고 세부 정보를 나열하세요."
    
    result = agent.invoke({
        "messages": [("human", query)]
    })

    # 최종 결과 추출 (마지막 AI 메시지 내용)
    print("\n" + "="*50)
    print("✅ 최종 분석 결과:")
    print(result["messages"][-1].content)
    print("="*50)

if __name__ == "__main__":
    main()