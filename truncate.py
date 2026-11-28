

def truncate_observation(
    observation: str,
    max_chars: int = 300
):
    """
    도구 실행 결과의 길이를 제한한다.

    observation: 도구에서 반환된 결과
    max_chars: 최대 허용 문자 수
    """

    # 이미 제한 길이 이내라면 그대로 반환
    if len(observation) <= max_chars:
        return observation

    # 최대 길이까지만 남기고 생략 표시 추가
    return observation[:max_chars] + "...(생략)"
