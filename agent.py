from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tavily import TavilyClient

load_dotenv()

# Structured OutputParser

# 중첩 Parser
from pydantic import BaseModel, Field

class JobURL(BaseModel):
    """
    [데이터 단위] 검색된 채용 공고의 원본 접근 주소.
    LLM은 이 객체를 생성할 때 사용자가 즉시 클릭하여 상세 정보를 확인할 수 있는 
    유효한 URL만 포함해야 합니다.
    """
    url: str = Field(description="채용 공고 상세 페이지의 전체 URL (예: https://www.linkedin.com/jobs/...)")

class AgentResponse(BaseModel):
    """
    [최종 응답] 커리어 컨설턴트 에이전트의 종합 분석 보고서 구조.
    사용자의 검색 요청에 대한 전문적인 요약 답변과 근거 자료(링크)를 구조화하여 제공합니다.
    """
    answer: str = Field(
        description="""
        검색된 채용 정보를 기반으로 작성된 전문적인 답변. 
        각 공고의 핵심 요건(기술 스택, 경력, 지역 등)과 에이전트의 추천 의견을 포함한 
        상세 텍스트를 마크다운 형식으로 작성하세요.
        """
    )
    links: list[JobURL] = Field(
        default_factory=list,
        description="답변 본문에서 언급된 채용 공고들의 원본 URL 리스트. 근거가 없는 링크는 포함하지 않습니다."
    )

# Tavily 객체 생성
tavily_client = TavilyClient()

# tool 데코레이터: 일반 Python 함수를 LLM용 '도구'로 자동 변환
# 1. 메타데이터 자동 추출: 함수명(이름), Docstring(설명), 타입 힌트(JSON 스키마) 자동 생성
# 2. 브리지 역할: 모델(LLM)이 함수명과 설명을 읽고 "이 도구를 언제, 어떻게 써야 할지" 스스로 판단하게 함
@tool
def search_web(query: str) -> str:
  """
    실시간 웹 검색을 통해 최신 정보를 수집합니다. 
    내부 데이터베이스에 없는 최신 뉴스, 주가, 채용 정보, 시장 트렌드 파악이 필요할 때 반드시 이 도구를 호출하세요.

    Args:
        query (str): 검색 엔진에 전달할 핵심 키워드 중심의 검색어. (예: "2026년 AI 엔지니어 연봉 현황")

    Returns:
        str: 검색된 결과의 핵심 요약 내용. 결과가 없을 경우 '검색 결과 없음'을 반환합니다.

    Raises:
        RuntimeError: API 호출 한도 초과 또는 네트워크 오류 발생 시 발생합니다.
    """
  print("query", query) # LLM이 스스로 넘김

  # 검색 호출
  response = tavily_client.search(query=query, max_results=3)

  results = response.get("results", [])

  # dict형태로 반환해도 LLM이 이해하고 최종답변 만들어내지만, 토큰 비용 절감 및 효율성 츨면에서 처리
  return "\n\n".join([
      f"제목: {r['title']}\n내용: {r['content']}\nURL: {r['url']}" 
      for r in results
  ])


# Agent 구성요소: LLM(두뇌), 도구 목록, system_prompt(목표)
llm = ChatOpenAI(model="gpt-4o", temperature=0)
tools = [search_web]
system_prompt = """
너는 전문 커리어 컨설턴트이자 리서치 전문가야. 
사용자의 요청에 따라 검색 도구를 사용해 가장 정확하고 상세한 정보를 리스트업해줘.
"""

# v1.0 통합 에이전트 생성
# 별도의 AgentExecutor 없이 이 자체가 실행 가능한 'Runnable' 객체입니다.
agent = create_agent(
  model=llm,
  tools=tools,
  system_prompt=system_prompt,
  response_format=AgentResponse
)
  

def main():
  print("🤖 [v1.0 표준] 에이전트 서비스 가동 중...")

  user_prompt = "LinkedIn에서 Langchain을 사용하여 현재(2026.03.12) 채용중인 한국 서울 지역의 AI 엔지니어 채용 공고 3개를 검색하고 세부 정보를 나열하세요."

  """
  - 실행하는 시점의 messages리스트: [SystemMessage, HumanMessage]
  - step별로 stack에 쌓임(객체 형태)
  1. [System, Human, AIMessage(Tool Calls)] ->
  2. [System, Human, AI(Tool Calls), ToolMessage] ->
  3. [System, Human, AI(Tool Calls), Tool, AIMessage(Final Content)]
  """
  result = agent.invoke(input={
    "messages": [("human", user_prompt)]
  })

  print("\n" + "="*50)
  print("✅ 최종 분석 결과:")
  print(result)
  # final_content = result["messages"][-1].content
  # print(final_content)

  response = result["structured_response"]

  answer = response.answer
  links = response.links

  print("🔥 answer \n", answer)

  print("="*50)

  for i, link in enumerate(links):
    print(f"{i}번째로 이동 -> {link}")
 
  print("="*50)


if __name__ == "__main__":
    main()