from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
# from langchain_ollama import ChatOllama


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def test():
    data = """
    후츠릿(Footsleet)에 대한 상세 정보와 대중의 객관적인 평가는 다음과 같습니다.

1. 후츠릿(Footsleet) 상세 소개
후츠릿은 "감성을 코딩하는 개발자"라는 슬로건으로 활동하는 프론트엔드 개발자이자 IT 유튜버입니다. 약 6년 차 이상의 실무 경력을 보유하고 있으며, 기술적인 내용뿐만 아니라 개발자의 마인드셋과 라이프스타일을 다루는 콘텐츠로 잘 알려져 있습니다.

전문 분야: 프론트엔드 개발(React 등), AI 워크플로우 자동화(n8n, Make), 디스코드 봇 개발 등 실무와 밀접한 기술을 주로 다룹니다.

활동 플랫폼: 유튜브 채널 운영, 인프런(Inflearn) 등 온라인 강의 플랫폼에서 강사로 활동 중입니다. 최근에는 AI를 활용한 유튜브 쇼츠 자동화, 의료 AI 캠프 등 심화된 교육 콘텐츠로 영역을 확장하고 있습니다.

콘텐츠 특징: 단순히 코드를 따라 치는 강의보다는 "왜 이 기술이 필요한지", "실무에서 어떻게 쓰이는지"에 초점을 맞춥니다. 특히 비전공자나 초보자도 이해할 수 있도록 복잡한 자동화 로직을 쉽게 풀어서 설명하는 데 강점이 있습니다.

2. 대중의 평가 (객관적 분석)
대중과 수강생들의 평가는 전반적으로 매우 긍정적이며, 특히 **"실용성"**과 "친절한 설명" 부문에서 높은 점수를 받고 있습니다.

긍정적 평가
높은 강의 만족도: 인프런에 게시된 'AI 유튜브 쇼츠 자동화' 강의는 평점 5.0 만점을 기록하고 있습니다(2026년 기준). 수강생들은 "개념 원리와 실습의 밸런스가 좋다", "비전공자도 전체 흐름을 이해하기 쉽다"는 평을 주로 남겼습니다.

진정성 있는 소통: 라이브 방송이나 '개발자의 실체'를 보여주는 브이로그 등을 통해 꾸며진 모습보다는 솔직하고 인간적인 면모를 보여주어 구독자들과 깊은 유대감을 형성하고 있습니다. "옆집 형/오빠 같은 친근함"이 매력 포인트로 꼽힙니다.
​

실무 적합성: 단순 이론이 아니라, 실제 수익 창출이나 업무 효율화로 이어지는 '액션 가능한(Actionable)' 지식을 전달한다는 점에서 실용주의적 성향의 시청자들에게 지지를 받고 있습니다.

아쉬운 점 / 개선 요구 (소수 의견)
콘텐츠 업로드 주기: 유튜브 채널의 영상 업로드 주기가 불규칙하거나 길어질 때가 있어, 더 많은 영상을 원하는 구독자들의 '채찍질(애정 섞인 독촉)'이 종종 댓글에서 확인됩니다.
​

심화 과정에 대한 니즈: 입문 강의가 워낙 이해하기 쉽다 보니, 중급 이상의 사용자들이 더 복잡하고 고도화된(예: 복잡한 API 연동, 대규모 데이터 처리) 자동화 시나리오를 다뤄달라는 요청이 있기도 합니다.
    """

    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    3. 한글로 작성할 것
    """

    # 규격화된 프롬프트 객체 (코드의 안정성을 위해 텍스트가 아닌 프롬프트 객체 사용)
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],   # 프롤프트에서 사용될 변수명 리스트 세팅
        template=summary_template
    )


    # llm = ChatOllama(temperature=0, model="gemma3:270m")  # Google의 Gemma 3 모델 중 가장 가벼운 270M 파라미터 버전
    llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
    
    # 첫번째 컴포넌트의 출력을 두번째 컴포넌트의 입력으로 연결하여 실행
    chain = summary_prompt_template | llm   # 체이닝

    # 실제 LLM 요청하여 답변 받기
    response = chain.invoke(input={"information": data})
    print(response.content)


def main():
    print("Hello from learn-langchainv1!")
    # test()
    


if __name__ == "__main__":
    main()
