
def truncate_observation(
    observation: str,
    max_chars: int = 300
):
    """
    도구 실행 결과의 길이를 제한한다.
    중복 문서를 제거하고 최대 문자 수만큼 남긴다.
    """

    # 1. 중복 줄 제거
    lines = observation.splitlines()
    unique_lines = list(dict.fromkeys(lines))
    cleaned = "\n".join(unique_lines)

    # 2. 길이 제한
    if len(cleaned) <= max_chars:
        return cleaned

    return cleaned[:max_chars] + "...(생략)"


def estimate_context_tokens(observations: list):
    """
    Observation의 대략적인 토큰 수를 추정한다.
    한국어/영어 혼합 텍스트의 간이 추정치다.
    """
    total_chars = sum(len(str(obs)) for obs in observations)
    return (total_chars + 2) // 3
